//! Understanding vague commands: the decision model turns whatever was said ("my ears hurt",
//! "vaihda tää ja laita vähän kovempaa") into one or more validated [`VoiceIntent`]s, helped by
//! the player state and the last command.
//!
//! Order: exact commands ("skip", "volume 40") run instantly without the model, everything else
//! goes to the model, and the two-tier classifier takes over while the model is unavailable.

use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use serde_json::{Value, json};
use tracing::{debug, warn};

use super::intent::{
    MAX_REMINDER_SECONDS, MAX_SEEK_SECONDS, Tier1, VoiceIntent, VoiceIntentClassifier,
    classify_tier1,
};
use super::{clean_voice_text, has_trigger, triggers};
use crate::music::SeekTarget;
use crate::services::decide::DecisionClient;
use crate::transport::{MusicState, Playback};
use crate::util::{collapse_whitespace, lock};

/// Constant instructions, so the server can keep them in its prompt cache.
const PROMPT: &str = include_str!("router_prompt.txt");

/// Most actions carried out for one utterance.
const MAX_ACTIONS: usize = 4;
/// Longest transcript (characters) shown to the model.
const MAX_INPUT_CHARS: usize = 400;
/// Longest song title (characters) in the state line.
const MAX_TITLE_CHARS: usize = 80;
/// How long the model is left alone after a failure, so commands do not wait for it again.
const RETRY_AFTER: Duration = Duration::from_secs(30);

/// What the bot knows when a command arrives.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CommandContext {
    pub volume: u8,
    /// `None` when no music bot publishes its state.
    pub music: Option<MusicState>,
    /// The last command carried out, as [`action_label`] words it.
    pub last_action: Option<String>,
}

impl CommandContext {
    /// `volume 40, playing "Toto - Africa", last volume_change -10`.
    #[must_use]
    pub fn state_line(&self) -> String {
        let mut parts = vec![format!("volume {}", self.volume)];
        if let Some(music) = &self.music {
            match music.repeat {
                crate::music::RepeatMode::Off => {}
                mode => parts.push(format!("repeat {}", mode.as_str())),
            }
            let playback = match music.playback {
                Playback::Playing => "playing",
                Playback::Paused => "paused",
                Playback::Idle => "idle",
            };
            parts.push(match &music.current {
                Some(song) if music.playback != Playback::Idle => {
                    format!("{playback} \"{}\"", plain(song, MAX_TITLE_CHARS))
                }
                _ => playback.to_string(),
            });
        }
        if let Some(last) = &self.last_action {
            parts.push(format!("last {}", plain(last, MAX_TITLE_CHARS)));
        }
        parts.join(", ")
    }
}

/// One line without the characters that structure the model's input.
fn plain(text: &str, max_chars: usize) -> String {
    let text: String = text
        .chars()
        .map(|c| if matches!(c, '|' | '"') { ' ' } else { c })
        .collect();
    collapse_whitespace(&text).chars().take(max_chars).collect()
}

/// Every action carries exactly the arguments it needs, so an incomplete answer is impossible.
static SCHEMA: LazyLock<Value> = LazyLock::new(|| {
    let action = |names: &[&str], arguments: Value| {
        let mut properties = json!({"do": {"enum": names}});
        let mut required = vec!["do".to_string()];
        if let (Some(all), Some(extra)) = (properties.as_object_mut(), arguments.as_object()) {
            for (key, value) in extra {
                all.insert(key.clone(), value.clone());
                required.push(key.clone());
            }
        }
        json!({"type": "object", "properties": properties, "required": required,
               "additionalProperties": false})
    };
    let int = |min: i64, max: i64| json!({"type": "integer", "minimum": min, "maximum": max});
    let text = json!({"type": "string", "maxLength": 120});
    let seek = i64::try_from(MAX_SEEK_SECONDS).unwrap_or(i64::MAX);
    let remind = i64::try_from(MAX_REMINDER_SECONDS).unwrap_or(i64::MAX);
    json!({
        "type": "object",
        "properties": {"actions": {"type": "array", "minItems": 1, "maxItems": MAX_ACTIONS,
            "items": {"anyOf": [
                action(&["volume_change"], json!({"n": int(-100, 100)})),
                action(&["volume_set"], json!({"n": int(0, 100)})),
                action(&["play", "recommend"], json!({"text": text})),
                action(&["seek_by"], json!({"n": int(-seek, seek)})),
                action(&["seek_to"], json!({"n": int(0, seek)})),
                action(&["remind"], json!({"n": int(1, remind), "text": text})),
                action(&[
                    "more_like", "pause", "resume", "stop", "skip", "now_playing", "queue",
                    "clear_queue", "shuffle", "repeat_one", "repeat_all", "repeat_off",
                    "dislike", "forget", "status", "ping", "chat",
                ], json!({})),
            ]}}},
        "required": ["actions"],
        "additionalProperties": false,
    })
});

fn parse_action(action: &Value, content: &str) -> Option<VoiceIntent> {
    use VoiceIntent as I;
    let n = || action.get("n").and_then(Value::as_i64);
    let text = || {
        collapse_whitespace(
            action
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or_default(),
        )
    };
    Some(match action.get("do").and_then(Value::as_str)? {
        "volume_change" => {
            let delta = i32::try_from(n()?).ok()?;
            (delta != 0 && (-100..=100).contains(&delta)).then_some(I::VolumeDelta(delta))?
        }
        "volume_set" => I::Volume(u8::try_from(n()?).ok().filter(|v| *v <= 100)?),
        "play" => match text() {
            query if query.is_empty() => I::Recommend(query),
            query => I::Play(query),
        },
        "recommend" => I::Recommend(text()),
        "more_like" => I::MoreLike,
        "pause" => I::Pause,
        "resume" => I::Resume,
        "stop" => I::Stop,
        "skip" => I::Skip,
        "seek_by" => {
            let delta = n()?;
            (delta != 0 && delta.unsigned_abs() <= MAX_SEEK_SECONDS)
                .then_some(I::Seek(SeekTarget::Relative(delta)))?
        }
        "seek_to" => {
            let position = u64::try_from(n()?).ok()?;
            (position <= MAX_SEEK_SECONDS).then_some(I::Seek(SeekTarget::Absolute(position)))?
        }
        "now_playing" => I::NowPlaying,
        "queue" => I::Queue,
        "clear_queue" => I::ClearQueue,
        "shuffle" => I::Mode("shuffle".into()),
        "repeat_one" => I::Repeat(1),
        "repeat_all" => I::Mode("repeat".into()),
        "repeat_off" => I::Repeat(0),
        "dislike" => I::Dislike,
        "remind" => {
            let seconds = u64::try_from(n()?).ok()?;
            let message = match text() {
                m if m.is_empty() => "aika on täysi".to_string(),
                m => m,
            };
            (1..=MAX_REMINDER_SECONDS)
                .contains(&seconds)
                .then_some(I::Remind { seconds, message })?
        }
        "forget" => I::Forget,
        "status" => I::Status,
        "ping" => I::Ping,
        "chat" => I::Chat(content.to_string()),
        _ => return None,
    })
}

/// Validate the model's answer. `None` when anything in it is invalid: half-understood commands
/// are not carried out.
#[must_use]
pub fn parse_actions(reply: &str, content: &str) -> Option<Vec<VoiceIntent>> {
    let value: Value = serde_json::from_str(reply.trim()).ok()?;
    let actions = value.get("actions")?.as_array()?;
    if actions.is_empty() || actions.len() > MAX_ACTIONS {
        return None;
    }
    actions.iter().map(|a| parse_action(a, content)).collect()
}

/// How a command is remembered for "a bit more" / "too much" and echoed to text users.
/// `None` for requests that change nothing.
#[must_use]
pub fn action_label(intent: &VoiceIntent) -> Option<String> {
    use VoiceIntent as I;
    Some(match intent {
        I::Volume(level) => format!("volume_set {level}"),
        I::VolumeDelta(delta) => format!("volume_change {delta}"),
        I::Mode(mode) => format!("mode {mode}"),
        I::Recommend(text) => format!("recommend {text}").trim_end().to_string(),
        I::MoreLike => "more_like".into(),
        I::Play(query) => format!("play {query}"),
        I::PlayFile(name) => format!("play {name}"),
        I::Resume => "resume".into(),
        I::Pause => "pause".into(),
        I::Stop => "stop".into(),
        I::Skip => "skip".into(),
        I::Seek(SeekTarget::Relative(delta)) => format!("seek_by {delta}"),
        I::Seek(SeekTarget::Absolute(position)) => format!("seek_to {position}"),
        I::Repeat(0) => "repeat_off".into(),
        I::Repeat(_) => "repeat_one".into(),
        I::ClearQueue => "clear_queue".into(),
        I::Dislike => "dislike".into(),
        I::Remind { seconds, message } => format!("remind {seconds} {message}"),
        I::Forget => "forget".into(),
        I::ShutUp
        | I::VolumeAck
        | I::ModeHelp
        | I::RemindHelp
        | I::NowPlaying
        | I::Queue
        | I::Status
        | I::Ping
        | I::Chat(_) => return None,
    })
}

/// A command that leaves nothing to interpret, or `None`. Trigger words inside longer sentences
/// ("when does the next train leave") are deliberately not enough here.
#[must_use]
pub fn exact_command(content: &str, shutup_keywords: &[String]) -> Option<VoiceIntent> {
    use VoiceIntent as I;
    let c = clean_voice_text(content);
    let Tier1::Matched(intent) = classify_tier1(&c, shutup_keywords) else {
        return None;
    };
    let words: Vec<&str> = c.split(' ').collect();
    let starts_with = |list: &[&str]| {
        list.iter()
            .any(|t| c.strip_prefix(t).is_some_and(|r| r.starts_with(' ')))
    };
    let exact = match &intent {
        I::ShutUp | I::VolumeDelta(_) => true,
        I::Volume(_) => {
            words.len() == 2
                && triggers::VOLUME.contains(&words[0])
                && words[1].bytes().all(|b| b.is_ascii_digit())
        }
        I::Mode(_) => words.len() == 2,
        // "remind me in 5 minutes to stretch", unless a second request may follow.
        I::Remind { .. } => {
            starts_with(triggers::REMIND) && !has_trigger(&c, &["and", "then", "ja", "sitten"])
        }
        I::Seek(_) => {
            triggers::SEEK.contains(&c.as_str())
                || (starts_with(triggers::SEEK) && c.bytes().any(|b| b.is_ascii_digit()))
        }
        _ => [
            triggers::FORGET,
            triggers::PLAY_MUSIC,
            triggers::STOP,
            triggers::PAUSE,
            triggers::RESUME,
            triggers::SKIP,
            triggers::REPEAT,
            triggers::STATUS,
            triggers::PING,
            triggers::MORE_LIKE,
            triggers::SURPRISE,
            triggers::NOW_PLAYING,
            &["play", "soita"],
        ]
        .iter()
        .any(|list| list.contains(&c.as_str())),
    };
    exact.then_some(intent)
}

/// Exact commands, then the decision model, then `fallback`.
pub struct DecisionRouter {
    client: Arc<dyn DecisionClient>,
    fallback: Arc<dyn VoiceIntentClassifier>,
    shutup_keywords: Vec<String>,
    /// Set after a failure: the model is not asked again before this.
    retry_at: Mutex<Option<Instant>>,
}

impl DecisionRouter {
    #[must_use]
    pub fn new(
        client: Arc<dyn DecisionClient>,
        fallback: Arc<dyn VoiceIntentClassifier>,
        shutup_keywords: Vec<String>,
    ) -> Self {
        Self {
            client,
            fallback,
            shutup_keywords,
            retry_at: Mutex::new(None),
        }
    }

    async fn ask(&self, content: &str, context: &CommandContext) -> Option<Vec<VoiceIntent>> {
        if lock(&self.retry_at).is_some_and(|at| Instant::now() < at) {
            debug!("decision model is resting after a failure");
            return None;
        }
        let input = format!(
            "{} | {}",
            context.state_line(),
            plain(content, MAX_INPUT_CHARS)
        );
        let started = Instant::now();
        match self.client.decide(PROMPT, &input, &SCHEMA).await {
            Ok(reply) => {
                *lock(&self.retry_at) = None;
                let intents = parse_actions(&reply, content);
                let elapsed_ms = started.elapsed().as_millis();
                debug!(%input, %reply, elapsed_ms, ?intents, "decision model answered");
                if intents.is_none() {
                    warn!(%reply, "invalid decision; using the built-in classifier");
                }
                intents
            }
            Err(err) => {
                *lock(&self.retry_at) = Some(Instant::now() + RETRY_AFTER);
                warn!(%err, "decision model unavailable; using the built-in classifier");
                None
            }
        }
    }
}

#[async_trait]
impl VoiceIntentClassifier for DecisionRouter {
    async fn classify(&self, content: &str, context: &CommandContext) -> Vec<VoiceIntent> {
        if let Some(intent) = exact_command(content, &self.shutup_keywords) {
            return vec![intent];
        }
        match self.ask(content, context).await {
            Some(intents) => intents,
            None => self.fallback.classify(content, context).await,
        }
    }

    async fn understand(
        &self,
        content: &str,
        context: &CommandContext,
    ) -> Option<Vec<VoiceIntent>> {
        self.ask(content, context)
            .await
            .filter(|intents| !intents.iter().any(|i| matches!(i, VoiceIntent::Chat(_))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::music::RepeatMode;
    use VoiceIntent as I;

    fn exact(c: &str) -> Option<VoiceIntent> {
        exact_command(c, &["shut up".into(), "hiljaa".into()])
    }

    #[test]
    fn only_complete_commands_skip_the_model() {
        assert_eq!(exact("Skip!"), Some(I::Skip));
        assert_eq!(exact("seuraava"), Some(I::Skip));
        assert_eq!(exact("volume 40"), Some(I::Volume(40)));
        assert_eq!(exact("äänenvoimakkuus 15"), Some(I::Volume(15)));
        assert_eq!(exact("kovemmalle"), Some(I::VolumeDelta(5)));
        assert_eq!(exact("mode random"), Some(I::Mode("random".into())));
        assert_eq!(exact("play"), Some(I::Resume));
        assert_eq!(exact("ole hiljaa nyt"), Some(I::ShutUp));
        assert_eq!(exact("rewind"), Some(I::Seek(SeekTarget::Relative(-15))));
        assert_eq!(
            exact("seek to 1:30"),
            Some(I::Seek(SeekTarget::Absolute(90)))
        );
        assert!(matches!(
            exact("muistuta minua 5 minuutin kuluttua saunasta"),
            Some(I::Remind { seconds: 300, .. })
        ));
        // A trigger word somewhere in the sentence proves nothing.
        for vague in [
            "when does the next train leave",
            "who invented the stop sign",
            "laita vähän pienemmälle",
            "play something my grandma would like",
            "volume up to 11 like in the movie",
            "remind me in 5 minutes to stretch and stop the music",
            "älä lopeta",
            "a bit quieter",
            "",
        ] {
            assert_eq!(exact(vague), None, "{vague}");
        }
    }

    #[test]
    fn parses_and_validates_actions() {
        let p = |actions: &str| parse_actions(&format!("{{\"actions\":[{actions}]}}"), "said");
        assert_eq!(
            p(r#"{"do":"skip"},{"do":"volume_change","n":10}"#),
            Some(vec![I::Skip, I::VolumeDelta(10)])
        );
        assert_eq!(
            p(r#"{"do":"remind","n":900,"text":"pizza"}"#),
            Some(vec![I::Remind {
                seconds: 900,
                message: "pizza".into()
            }])
        );
        assert_eq!(p(r#"{"do":"chat"}"#), Some(vec![I::Chat("said".into())]));
        assert_eq!(
            p(r#"{"do":"play","text":" "}"#),
            Some(vec![I::Recommend(String::new())])
        );
        assert_eq!(p(r#"{"do":"repeat_off"}"#), Some(vec![I::Repeat(0)]));
        for invalid in [
            "",
            r#"{"do":"dance"}"#,
            r#"{"do":"volume_set","n":150}"#,
            r#"{"do":"volume_set"}"#,
            r#"{"do":"volume_change","n":0}"#,
            r#"{"do":"seek_to","n":-5}"#,
            r#"{"do":"remind","n":0,"text":"x"}"#,
            r#"{"do":"skip"},{"do":"volume_set","n":-1}"#,
            r#"{"do":"skip"},{"do":"skip"},{"do":"skip"},{"do":"skip"},{"do":"skip"}"#,
        ] {
            assert_eq!(p(invalid), None, "{invalid}");
        }
        assert_eq!(parse_actions("not json", "x"), None);
    }

    /// The prompt, the schema and the parser must agree on the action names.
    #[test]
    fn every_schema_action_is_documented_and_parsed() {
        let variants = SCHEMA["properties"]["actions"]["items"]["anyOf"]
            .as_array()
            .expect("variants");
        let mut seen = 0;
        for variant in variants {
            for name in variant["properties"]["do"]["enum"]
                .as_array()
                .expect("names")
            {
                let name = name.as_str().expect("name");
                let action = json!({"do": name, "n": 1, "text": "x"});
                assert!(parse_action(&action, "x").is_some(), "{name} is not parsed");
                assert!(has_trigger(PROMPT, &[name]), "{name} is not in the prompt");
                seen += 1;
            }
        }
        assert_eq!(seen, 24);
    }

    #[test]
    fn state_line_describes_the_player() {
        let mut context = CommandContext {
            volume: 40,
            ..CommandContext::default()
        };
        assert_eq!(context.state_line(), "volume 40");
        context.music = Some(MusicState {
            volume: 40,
            playback: Playback::Playing,
            repeat: RepeatMode::One,
            current: Some("Toto - \"Africa\" | live".into()),
            upcoming: Vec::new(),
        });
        context.last_action = action_label(&I::VolumeDelta(-10));
        assert_eq!(
            context.state_line(),
            "volume 40, repeat one, playing \"Toto - Africa live\", last volume_change -10"
        );
    }
}
