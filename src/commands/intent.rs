//! Voice intents and the 2-tier classifier.
//!
//! Tier 1 is deterministic bilingual (EN/FI) trigger matching (instant; `shut up` is only ever
//! handled here). Tier 2 asks the LLM for a structured JSON intent (`think: false`,
//! `temperature: 0`) for short utterances Tier 1 could not place, recovering STT typos
//! (`"volumj 15"`) and natural phrasing (`"a bit quieter"`, `"remind me in half an hour …"`).
//! Tier 2 output is accepted only if it parses into the strict enum, clears the confidence
//! threshold and its arguments validate; otherwise the utterance becomes free-form chat.

use std::sync::Arc;

use async_trait::async_trait;
use serde_json::{Value, json};
use tracing::{debug, warn};

use super::router::CommandContext;
use super::{
    PlayRoute, VOLUME_STEP, first_number, has_trigger, parse_voice_reminder, parse_voice_seek,
    route_play_query, strip_triggers, text_after_trigger, triggers,
};
use crate::config::{ThinkSetting, VoiceIntentConfig};
use crate::music::SeekTarget;
use crate::services::llm::{ChatMessage, ChatRequest, LlmClient};
use crate::services::think::strip_thinking;

/// Longest accepted reminder delay (one week).
pub const MAX_REMINDER_SECONDS: u64 = 7 * 24 * 3600;

/// Longest accepted seek offset/position (24 hours).
pub const MAX_SEEK_SECONDS: u64 = 24 * 3600;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VoiceIntent {
    /// Stop talking right now (deterministic only).
    ShutUp,
    Forget,
    /// Absolute music volume 0..=100.
    Volume(u8),
    /// Relative change, clamped against the last volume at execution.
    VolumeDelta(i32),
    /// "volume" without a level: acknowledge only.
    VolumeAck,
    /// A playback mode word (validated when executed).
    Mode(String),
    ModeHelp,
    /// Ask the DJ; empty = open / random request.
    Recommend(String),
    MoreLike,
    /// Queue a concrete query verbatim.
    Play(String),
    Resume,
    Pause,
    Stop,
    Skip,
    /// Seek inside the currently playing song.
    Seek(SeekTarget),
    PlayFile(String),
    Repeat(i64),
    /// Say which song is playing.
    NowPlaying,
    /// Say what comes next.
    Queue,
    ClearQueue,
    /// Never play the current song again, and skip it.
    Dislike,
    Remind {
        seconds: u64,
        message: String,
    },
    RemindHelp,
    Status,
    Ping,
    /// Free-form question for the LLM.
    Chat(String),
}

/// Tier 1 result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Tier1 {
    Matched(VoiceIntent),
    /// A trigger matched but its argument did not parse: Tier 2 may recover it, else this.
    Partial(VoiceIntent),
    NoMatch,
}

fn play_intent(route: PlayRoute) -> VoiceIntent {
    match route {
        PlayRoute::Recommend(desc) => VoiceIntent::Recommend(desc),
        PlayRoute::Direct(query) => VoiceIntent::Play(query),
    }
}

const MODES: &[&str] = &[
    "oneshot", "one shot", "one-shot", "autoplay", "repeat", "loop", "random", "shuffle",
];

/// Whether `content` asks the bot to stop talking. "hiljaa" also means "quietly", so next to a
/// word for music it is about the volume instead ("laita musiikki hiljaa").
#[must_use]
pub fn is_shut_up(content: &str, shutup_keywords: &[String]) -> bool {
    const MUSIC: &[&str] = &[
        "musiikki",
        "musiikkia",
        "musiikin",
        "biisi",
        "biisiä",
        "soita",
    ];
    let about_music = has_trigger(content, MUSIC);
    shutup_keywords
        .iter()
        .any(|k| super::contains_phrase(content, k) && !(about_music && k == "hiljaa"))
}

/// Deterministic classification of a cleaned, wake-word-stripped utterance.
#[must_use]
pub fn classify_tier1(content: &str, shutup_keywords: &[String]) -> Tier1 {
    use Tier1::{Matched, NoMatch, Partial};
    use VoiceIntent as I;
    let c = content.trim();
    if c.is_empty() {
        return NoMatch;
    }
    if is_shut_up(c, shutup_keywords) {
        return Matched(I::ShutUp);
    }
    if has_trigger(c, triggers::FORGET) {
        return Matched(I::Forget);
    }
    if triggers::NOW_PLAYING.contains(&c) {
        return Matched(I::NowPlaying);
    }
    if has_trigger(c, triggers::VOLUME) {
        return match first_number(c) {
            Some(v) => Matched(I::Volume(u8::try_from(v.clamp(0, 100)).unwrap_or(100))),
            None => Partial(I::VolumeAck),
        };
    }
    if triggers::LOUDER.contains(&c) {
        return Matched(I::VolumeDelta(VOLUME_STEP));
    }
    if triggers::QUIETER.contains(&c) {
        return Matched(I::VolumeDelta(-VOLUME_STEP));
    }
    if has_trigger(c, triggers::MODE) {
        return Matched(
            MODES
                .iter()
                .find(|m| super::contains_phrase(c, m))
                .map_or(I::ModeHelp, |m| I::Mode((*m).to_string())),
        );
    }
    if has_trigger(c, triggers::RECOMMEND) {
        let desc = strip_triggers(c, triggers::RECOMMEND);
        return Matched(play_intent(route_play_query(&desc)).into_recommendation());
    }
    if has_trigger(c, triggers::MORE_LIKE) {
        return Matched(I::MoreLike);
    }
    if has_trigger(c, triggers::SURPRISE) {
        return Matched(I::Recommend(String::new()));
    }
    if has_trigger(c, triggers::PLAY_SPECIFIC) {
        if let Some(query) = text_after_trigger(c, triggers::PLAY_SPECIFIC) {
            return Matched(play_intent(route_play_query(&query)));
        }
        if triggers::PLAY_SPECIFIC.contains(&c) {
            return Matched(I::Resume);
        }
    }
    if has_trigger(c, triggers::PLAY_MUSIC) {
        return Matched(I::Recommend(String::new()));
    }
    if has_trigger(c, triggers::RESUME) {
        return Matched(I::Resume);
    }
    if has_trigger(c, triggers::PAUSE) {
        return Matched(I::Pause);
    }
    if has_trigger(c, triggers::STOP) {
        return Matched(I::Stop);
    }
    if let Some(target) = parse_voice_seek(c) {
        return Matched(I::Seek(target));
    }
    if has_trigger(c, triggers::SKIP) {
        return Matched(I::Skip);
    }
    if let Some(name) = text_after_trigger(c, triggers::PLAY_FILE) {
        return Matched(I::PlayFile(name));
    }
    if has_trigger(c, triggers::REPEAT) {
        const REPEAT_OFF: &[&str] = &[
            "off", "stop", "disable", "cancel", "remove", "no", "dont", "do not", "never", "pois",
            "älä", "ala", "ei", "lopeta", "poista",
        ];
        let count = if has_trigger(c, REPEAT_OFF) {
            0
        } else {
            first_number(c).unwrap_or(1)
        };
        return Matched(I::Repeat(count));
    }
    if has_trigger(c, triggers::REMIND) {
        return match parse_voice_reminder(c) {
            Some(r) => Matched(I::Remind {
                seconds: r.seconds,
                message: r.message,
            }),
            None => Partial(I::RemindHelp),
        };
    }
    if has_trigger(c, triggers::STATUS) {
        return Matched(I::Status);
    }
    if has_trigger(c, triggers::PING) {
        return Matched(I::Ping);
    }
    NoMatch
}

impl VoiceIntent {
    /// A direct play request reached via "recommend" is still a DJ request.
    fn into_recommendation(self) -> Self {
        match self {
            Self::Play(q) => Self::Recommend(q),
            other => other,
        }
    }
}

const TIER2_SYSTEM: &str = "You map a short, possibly misheard (speech-to-text) English or Finnish \
voice command for a music/assistant bot to ONE intent. Reply with a single raw JSON object only \
(no markdown, no explanation).\n\
Intents:\n\
- \"volume\": absolute 0-100 in integer \"volume\"\n\
- \"volume_delta\": relative change in integer \"delta\" (+5 louder / -5 quieter, +-15 for 'much'/'paljon')\n\
- \"remind\": integer \"seconds\" until the reminder and string \"message\"\n\
- \"seek\": seek inside current song; either integer \"delta_seconds\" (+N forward / -N backward) OR integer \"position_seconds\" (absolute timestamp)\n\
- \"play\": concrete song/artist in string \"query\"\n\
- \"recommend\": mood/genre in string \"query\" (empty for anything)\n\
- \"stop\", \"pause\", \"resume\", \"skip\", \"forget\", \"status\", \"ping\"\n\
- \"none\": normal question, greeting, joke, or chat (NOT a command)\n\
Always include \"confidence\" (number 0.0 to 1.0).\n\
Examples:\n\
\"volumj 15\" -> {\"intent\":\"volume\",\"volume\":15,\"confidence\":0.95}\n\
\"a bit quieter\" -> {\"intent\":\"volume_delta\",\"delta\":-5,\"confidence\":0.95}\n\
\"vähän hiljemmalle\" -> {\"intent\":\"volume_delta\",\"delta\":-5,\"confidence\":0.95}\n\
\"louder please\" -> {\"intent\":\"volume_delta\",\"delta\":5,\"confidence\":0.95}\n\
\"paljon kovemmalle\" -> {\"intent\":\"volume_delta\",\"delta\":15,\"confidence\":0.95}\n\
\"remind me in half an hour to stretch\" -> {\"intent\":\"remind\",\"seconds\":1800,\"message\":\"stretch\",\"confidence\":0.95}\n\
\"muistuta puolen tunnin päästä venyttelystä\" -> {\"intent\":\"remind\",\"seconds\":1800,\"message\":\"venyttelystä\",\"confidence\":0.95}\n\
\"muistuta vartin päästä saunasta\" -> {\"intent\":\"remind\",\"seconds\":900,\"message\":\"saunasta\",\"confidence\":0.95}\n\
\"skip ahead a bit\" -> {\"intent\":\"seek\",\"delta_seconds\":15,\"confidence\":0.9}\n\
\"go back twenty seconds\" -> {\"intent\":\"seek\",\"delta_seconds\":-20,\"confidence\":0.9}\n\
\"jump to one minute thirty\" -> {\"intent\":\"seek\",\"position_seconds\":90,\"confidence\":0.9}\n\
\"kelaa vähän taaksepäin\" -> {\"intent\":\"seek\",\"delta_seconds\":-15,\"confidence\":0.9}\n\
\"put on some jazz\" -> {\"intent\":\"recommend\",\"query\":\"jazz\",\"confidence\":0.95}\n\
\"vaihda biisiä\" -> {\"intent\":\"skip\",\"confidence\":0.95}\n\
\"what is the capital of France\" -> {\"intent\":\"none\",\"confidence\":1.0}";

fn tier2_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "intent": {"type": "string", "enum": [
                "volume", "volume_delta", "remind", "seek", "play", "recommend", "stop", "pause",
                "resume", "skip", "forget", "status", "ping", "none"
            ]},
            "volume": {"type": "integer"},
            "delta": {"type": "integer"},
            "seconds": {"type": "integer"},
            "delta_seconds": {"type": "integer"},
            "position_seconds": {"type": "integer"},
            "message": {"type": "string"},
            "query": {"type": "string"},
            "confidence": {"type": "number"}
        },
        "required": ["intent", "confidence"]
    })
}

/// Validate a Tier 2 JSON reply into an intent (`None` = reject / not a command).
#[must_use]
pub fn parse_tier2_reply(reply: &str, min_confidence: f32) -> Option<VoiceIntent> {
    let text = strip_thinking(reply);
    let start = text.find('{')?;
    let end = text.rfind('}')?;
    let value: Value = serde_json::from_str(text.get(start..=end)?).ok()?;
    let confidence = value.get("confidence").and_then(Value::as_f64)?;
    if !(0.0..=1.0).contains(&confidence) || confidence < f64::from(min_confidence) {
        return None;
    }
    let int = |key: &str| value.get(key).and_then(Value::as_i64);
    let string = |key: &str| {
        value
            .get(key)
            .and_then(Value::as_str)
            .map(|s| s.trim().to_string())
            .unwrap_or_default()
    };
    use VoiceIntent as I;
    match value.get("intent").and_then(Value::as_str)? {
        "volume" => {
            let v = int("volume")?;
            (0..=100)
                .contains(&v)
                .then(|| I::Volume(u8::try_from(v).unwrap_or(100)))
        }
        "volume_delta" => {
            let d = i32::try_from(int("delta")?).ok()?;
            (d != 0 && (-100..=100).contains(&d)).then_some(I::VolumeDelta(d))
        }
        "remind" => {
            let seconds = u64::try_from(int("seconds")?).ok()?;
            let message = string("message");
            ((1..=MAX_REMINDER_SECONDS).contains(&seconds) && !message.is_empty())
                .then_some(I::Remind { seconds, message })
        }
        "seek" => {
            if let Some(pos) = int("position_seconds").and_then(|v| u64::try_from(v).ok()) {
                return (pos <= MAX_SEEK_SECONDS).then_some(I::Seek(SeekTarget::Absolute(pos)));
            }
            let delta = int("delta_seconds")?;
            let max = i64::try_from(MAX_SEEK_SECONDS).unwrap_or(i64::MAX);
            (delta != 0 && (-max..=max).contains(&delta))
                .then_some(I::Seek(SeekTarget::Relative(delta)))
        }
        "play" => {
            let query = string("query");
            (!query.is_empty()).then(|| play_intent(route_play_query(&query)))
        }
        "recommend" => Some(I::Recommend(string("query"))),
        "stop" => Some(I::Stop),
        "pause" => Some(I::Pause),
        "resume" => Some(I::Resume),
        "skip" => Some(I::Skip),
        "forget" => Some(I::Forget),
        "status" => Some(I::Status),
        "ping" => Some(I::Ping),
        _ => None,
    }
}

/// Routes an utterance to the intents it asks for, in order (never empty).
#[async_trait]
pub trait VoiceIntentClassifier: Send + Sync {
    async fn classify(&self, content: &str, context: &CommandContext) -> Vec<VoiceIntent>;

    /// Interpret loosely worded arguments (`?volume a bit lower`); `None` when the classifier
    /// cannot, or when the words are not a command.
    async fn understand(
        &self,
        _content: &str,
        _context: &CommandContext,
    ) -> Option<Vec<VoiceIntent>> {
        None
    }
}

/// Tier 1 + gated Tier 2.
pub struct TwoTierClassifier {
    llm: Option<Arc<dyn LlmClient>>,
    config: VoiceIntentConfig,
    shutup_keywords: Vec<String>,
}

impl TwoTierClassifier {
    #[must_use]
    pub fn new(
        llm: Option<Arc<dyn LlmClient>>,
        config: VoiceIntentConfig,
        shutup_keywords: Vec<String>,
    ) -> Self {
        Self {
            llm,
            config,
            shutup_keywords,
        }
    }

    async fn tier2(&self, content: &str) -> Option<VoiceIntent> {
        let llm = self.llm.as_ref().filter(|_| self.config.llm_enabled)?;
        let words = content.split_whitespace().count();
        if words == 0 || words > self.config.llm_max_words {
            return None;
        }
        let mut request = ChatRequest::new(vec![
            ChatMessage::system(TIER2_SYSTEM),
            ChatMessage::user(content),
        ]);
        request.temperature = Some(0.0);
        request.max_tokens = Some(120);
        request.think = Some(ThinkSetting::Disabled);
        request.format = Some(tier2_schema());
        match llm.chat(request).await {
            Ok(reply) => {
                let intent = parse_tier2_reply(&reply, self.config.llm_min_confidence);
                debug!(content, reply = %reply, ?intent, "tier 2 voice intent");
                intent
            }
            Err(err) => {
                warn!(%err, "tier 2 voice intent unavailable");
                None
            }
        }
    }
}

#[async_trait]
impl VoiceIntentClassifier for TwoTierClassifier {
    async fn classify(&self, content: &str, _context: &CommandContext) -> Vec<VoiceIntent> {
        let content = super::clean_voice_text(content);
        let content = content.as_str();
        let intent = match classify_tier1(content, &self.shutup_keywords) {
            Tier1::Matched(intent) => intent,
            Tier1::Partial(fallback) => self.tier2(content).await.unwrap_or(fallback),
            Tier1::NoMatch => self
                .tier2(content)
                .await
                .unwrap_or_else(|| VoiceIntent::Chat(content.to_string())),
        };
        vec![intent]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use VoiceIntent as I;

    fn t1(c: &str) -> Tier1 {
        classify_tier1(c, &["shut up".into(), "hiljaa".into()])
    }

    #[test]
    fn tier1_bilingual_triggers() {
        assert_eq!(t1("shut up please"), Tier1::Matched(I::ShutUp));
        assert_eq!(t1("ole hiljaa"), Tier1::Matched(I::ShutUp));
        assert_ne!(t1("laita musiikki vähän hiljaa"), Tier1::Matched(I::ShutUp));
        assert_eq!(t1("volume 35"), Tier1::Matched(I::Volume(35)));
        assert_eq!(t1("äänenvoimakkuus 150"), Tier1::Matched(I::Volume(100)));
        assert_eq!(t1("volume"), Tier1::Partial(I::VolumeAck));
        assert_eq!(t1("kovemmalle"), Tier1::Matched(I::VolumeDelta(5)));
        assert_eq!(t1("mode random"), Tier1::Matched(I::Mode("random".into())));
        assert_eq!(t1("tila"), Tier1::Matched(I::ModeHelp));
        assert_eq!(
            t1("suosittele jotain rentoa"),
            Tier1::Matched(I::Recommend("jotain rentoa".into()))
        );
        assert_eq!(
            t1("recommend toto africa"),
            Tier1::Matched(I::Recommend("toto africa".into()))
        );
        assert_eq!(t1("more like this"), Tier1::Matched(I::MoreLike));
        assert_eq!(
            t1("yllätä minut"),
            Tier1::Matched(I::Recommend(String::new()))
        );
        assert_eq!(
            t1("soita hotel california"),
            Tier1::Matched(I::Play("hotel california".into()))
        );
        assert_eq!(
            t1("play something chill"),
            Tier1::Matched(I::Recommend("something chill".into()))
        );
        assert_eq!(
            t1("soita musiikkia"),
            Tier1::Matched(I::Recommend(String::new()))
        );
        assert_eq!(t1("play"), Tier1::Matched(I::Resume));
        assert_eq!(t1("jatka"), Tier1::Matched(I::Resume));
        assert_eq!(t1("pysäytä"), Tier1::Matched(I::Stop));
        assert_eq!(t1("seuraava"), Tier1::Matched(I::Skip));
        assert_eq!(
            t1("fast forward 30 seconds"),
            Tier1::Matched(I::Seek(SeekTarget::Relative(30)))
        );
        assert_eq!(
            t1("kelaa 10 sekuntia taaksepäin"),
            Tier1::Matched(I::Seek(SeekTarget::Relative(-10)))
        );
        assert_eq!(
            t1("seek to 1 30"),
            Tier1::Matched(I::Seek(SeekTarget::Absolute(90)))
        );
        assert_eq!(
            t1("rewind"),
            Tier1::Matched(I::Seek(SeekTarget::Relative(-15)))
        );
        assert_eq!(
            t1("file intro"),
            Tier1::Matched(I::PlayFile("intro".into()))
        );
        assert_eq!(t1("toista 0"), Tier1::Matched(I::Repeat(0)));
        assert_eq!(t1("repeat"), Tier1::Matched(I::Repeat(1)));
        assert_eq!(t1("dont repeat"), Tier1::Matched(I::Repeat(0)));
        assert_eq!(t1("älä toista"), Tier1::Matched(I::Repeat(0)));
        assert_eq!(t1("remove repeat"), Tier1::Matched(I::Repeat(0)));
        assert_eq!(t1("poista toisto"), Tier1::Matched(I::Repeat(0)));
        assert_eq!(t1("repeat off"), Tier1::Matched(I::Repeat(0)));
        assert_eq!(
            t1("remind me in 5 minutes to stretch"),
            Tier1::Matched(I::Remind {
                seconds: 300,
                message: "stretch".into()
            })
        );
        assert_eq!(
            t1("remind me in half an hour to stretch"),
            Tier1::Partial(I::RemindHelp)
        );
        assert_eq!(t1("tilanne"), Tier1::Matched(I::Status));
        assert_eq!(t1("oletko siellä"), Tier1::Matched(I::Ping));
        assert_eq!(t1("what is the weather"), Tier1::NoMatch);
        assert_eq!(t1("a bit quieter"), Tier1::NoMatch);
    }

    #[test]
    fn tier2_replies_are_validated() {
        let p = |r: &str| parse_tier2_reply(r, 0.75);
        assert_eq!(
            p(r#"{"intent":"volume","volume":15,"confidence":0.9}"#),
            Some(I::Volume(15))
        );
        assert_eq!(
            p(r#"{"intent":"volume","volume":150,"confidence":0.9}"#),
            None
        );
        assert_eq!(
            p(r#"{"intent":"volume","volume":15,"confidence":0.5}"#),
            None
        );
        assert_eq!(
            p(r#"```json {"intent":"volume_delta","delta":-5,"confidence":0.8} ```"#),
            Some(I::VolumeDelta(-5))
        );
        assert_eq!(
            p(r#"{"intent":"volume_delta","delta":0,"confidence":0.8}"#),
            None
        );
        assert_eq!(
            p(r#"{"intent":"remind","seconds":1800,"message":"stretch","confidence":0.95}"#),
            Some(I::Remind {
                seconds: 1800,
                message: "stretch".into()
            })
        );
        assert_eq!(
            p(r#"{"intent":"remind","seconds":1800,"message":" ","confidence":0.95}"#),
            None
        );
        assert_eq!(
            p(r#"{"intent":"remind","seconds":99999999,"message":"x","confidence":0.95}"#),
            None
        );
        assert_eq!(
            p(r#"{"intent":"seek","delta_seconds":-20,"confidence":0.9}"#),
            Some(I::Seek(SeekTarget::Relative(-20)))
        );
        assert_eq!(
            p(r#"{"intent":"seek","position_seconds":90,"confidence":0.9}"#),
            Some(I::Seek(SeekTarget::Absolute(90)))
        );
        assert_eq!(
            p(r#"{"intent":"seek","delta_seconds":0,"confidence":0.9}"#),
            None
        );
        assert_eq!(
            p(r#"{"intent":"play","query":"jazz","confidence":0.9}"#),
            Some(I::Recommend("jazz".into()))
        );
        assert_eq!(p(r#"{"intent":"shut_up","confidence":1.0}"#), None);
        assert_eq!(p(r#"{"intent":"none","confidence":1.0}"#), None);
        assert_eq!(p("not json"), None);
    }
}
