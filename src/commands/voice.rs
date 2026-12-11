//! Voice command routing: wake word stripping, the deterministic `shut up` fast path, intent
//! classification and execution (spoken replies are Finnish, like the original butler).

use std::sync::Arc;

use tracing::{info, warn};

use super::intent::VoiceIntent;
use super::{clean_voice_text, format_duration_fi, has_trigger, triggers};
use crate::bot::Butler;
use crate::bot::scheduler::schedule_reminder;
use crate::music::MusicCommand;
use crate::music::RepeatMode;
use crate::services::search::contains_phrase;

/// Strip a leading activation keyword; returns `(rest, keyword_found)`.
#[must_use]
pub fn strip_activation(clean_text: &str, keywords: &[String]) -> (String, bool) {
    for kw in keywords {
        let kw = clean_voice_text(kw);
        if kw.is_empty() {
            continue;
        }
        if let Some(rest) = clean_text.strip_prefix(kw.as_str())
            && (rest.is_empty() || rest.starts_with(' '))
        {
            return (rest.trim().to_string(), true);
        }
    }
    (clean_text.trim().to_string(), false)
}

/// Whether `content` asks the bot to stop talking.
#[must_use]
pub fn is_shut_up(content: &str, shutup_keywords: &[String]) -> bool {
    shutup_keywords.iter().any(|k| contains_phrase(content, k))
}

/// Handle one transcript; `true` when it was addressed to the bot.
///
/// With a wake word detector the utterance already passed the wake word (a leading keyword is
/// merely stripped); in fallback mode the transcript must start with an activation keyword.
pub async fn handle(butler: &Arc<Butler>, user: &str, text: &str) -> bool {
    let clean = clean_voice_text(text);
    let (content, had_keyword) = strip_activation(&clean, &butler.keywords);
    let wake_mode = butler.detector.is_some();
    if (!wake_mode && !had_keyword) || content.is_empty() {
        return false;
    }
    if is_shut_up(&content, &butler.config.shutup_keywords) {
        info!(user, "shut up");
        butler.speech.interrupt();
        return true;
    }
    if !wake_mode {
        // In wake word mode the acknowledgement already played at detection.
        butler.speech.ack();
    }
    let intent = butler.classifier.classify(&content).await;
    info!(user, ?intent, "voice command");
    execute(butler, user, &content, intent).await;
    true
}

async fn execute(butler: &Arc<Butler>, user: &str, content: &str, intent: VoiceIntent) {
    let speech = &butler.speech;
    match intent {
        VoiceIntent::ShutUp => speech.interrupt(),
        VoiceIntent::Forget => {
            speech.confirm("MEMORY", None);
            butler.brain.reset_memory();
            speech.say("Muisti tyhjennetty.");
        }
        VoiceIntent::Volume(level) => {
            speech.confirm("VOLUME", Some(level));
            butler.set_volume(level).await;
        }
        VoiceIntent::VolumeDelta(delta) => {
            butler.refresh_volume().await;
            let level = butler.state.volume_after(delta);
            speech.confirm("VOLUME", Some(level));
            butler.set_volume(level).await;
        }
        VoiceIntent::VolumeAck => speech.confirm("VOLUME", None),
        VoiceIntent::Mode(mode) => {
            speech.confirm("MODE", None);
            match MusicCommand::mode(&mode) {
                Some(cmd) => butler.music(cmd).await,
                None => speech.say(&format!("Tila {mode} ei ole tuettu.")),
            }
        }
        VoiceIntent::ModeHelp => {
            speech.confirm("MODE", None);
            speech.say("Saatavilla olevat tilat ovat: one-shot, repeat ja random.");
        }
        VoiceIntent::Recommend(desc) => {
            speech.confirm("MUSIC", None);
            recommend_and_play(butler, &desc).await;
        }
        VoiceIntent::MoreLike => {
            speech.confirm("MUSIC", None);
            let desc = butler
                .recommender
                .history()
                .last_played()
                .map(|last| format!("more like {last}"))
                .unwrap_or_default();
            recommend_and_play(butler, &desc).await;
        }
        VoiceIntent::Play(query) => {
            speech.confirm("MUSIC", None);
            play_direct(butler, &query).await;
        }
        VoiceIntent::Resume => {
            speech.confirm("RESUME", None);
            butler.music(MusicCommand::Resume).await;
        }
        VoiceIntent::Pause => {
            speech.confirm("STOP", None);
            butler.music(MusicCommand::Pause).await;
        }
        VoiceIntent::Stop => {
            speech.confirm("STOP", None);
            butler.music(MusicCommand::Stop).await;
        }
        VoiceIntent::Skip => {
            speech.confirm("SKIP", None);
            butler.music(MusicCommand::Skip).await;
        }
        VoiceIntent::Seek(target) => {
            speech.confirm("SEEK", None);
            butler.music(MusicCommand::Seek(target)).await;
        }
        VoiceIntent::PlayFile(name) => {
            speech.confirm("FILE", None);
            butler.music(MusicCommand::Local(name)).await;
        }
        VoiceIntent::Repeat(count) => {
            speech.confirm("REPEAT", None);
            butler
                .music(MusicCommand::Repeat(RepeatMode::from_count(count)))
                .await;
        }
        VoiceIntent::Remind { seconds, message } => {
            speech.confirm("REMIND", None);
            schedule_reminder(butler, seconds, message);
            speech.say(&format!(
                "Muistutan sinua {} kuluttua.",
                format_duration_fi(seconds)
            ));
        }
        VoiceIntent::RemindHelp => {
            speech.confirm("REMIND", None);
            speech.say("Kokeile sanoa: muistuta minua 10 minuutin kuluttua asiasta X.");
        }
        VoiceIntent::Status => {
            speech.confirm("STATUS", None);
            let status = butler.status().await;
            let get = |key: &str| {
                status
                    .iter()
                    .find(|(k, _)| *k == key)
                    .map(|(_, v)| v.clone())
                    .unwrap_or_default()
            };
            speech.say(&format!(
                "Olen yhdistettynä, päälläoloaika {}. LLM on {}. Kuuntelu on {}.",
                get("Uptime"),
                get("LLM"),
                get("Listening")
            ));
        }
        VoiceIntent::Ping => {
            speech.confirm("PING", None);
            speech.say("Pong! Olen täällä.");
        }
        VoiceIntent::Chat(text) => {
            let text = if text.is_empty() {
                content.to_string()
            } else {
                text
            };
            let category = if has_trigger(&text, triggers::SEARCH) {
                "SEARCH"
            } else {
                "THINK"
            };
            speech.confirm(category, None);
            speech.say_stream(
                &butler.brain,
                format!("User {user} says: {text}"),
                butler.state.dynamic_prompt(),
                None,
            );
        }
    }
}

/// Ask the DJ for one track, announce it and queue it.
pub async fn recommend_and_play(butler: &Arc<Butler>, description: &str) {
    let rec = butler.recommend(description, 1).await;
    match rec.tracks.first() {
        Some(track) => {
            info!(track, vibe = %rec.vibe, "recommended");
            butler.speech.say(&format!("Jonossa: {track}"));
            butler.music(MusicCommand::play(track)).await;
        }
        None => warn!(description, "no recommendation found"),
    }
}

/// Queue a concrete query verbatim; its verified canonical form is used for history and a
/// confirmation when it differs.
pub async fn play_direct(butler: &Arc<Butler>, query: &str) {
    let canonical = butler.recommender.resolve_track(query).await;
    butler
        .recommender
        .history()
        .add(canonical.as_deref().unwrap_or(query))
        .await;
    butler.music(MusicCommand::play(query)).await;
    if let Some(canonical) = canonical
        && !canonical.eq_ignore_ascii_case(query)
    {
        butler.speech.say(&format!("Jonossa: {canonical}"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_activation_keywords() {
        let kws = vec![
            "hey jarvis".to_string(),
            "obama".to_string(),
            "opa".to_string(),
        ];
        assert_eq!(
            strip_activation("obama play jazz", &kws),
            ("play jazz".into(), true)
        );
        assert_eq!(
            strip_activation("hey jarvis stop", &kws),
            ("stop".into(), true)
        );
        assert_eq!(
            strip_activation("opas play", &kws),
            ("opas play".into(), false)
        );
        assert_eq!(
            strip_activation("play jazz", &kws),
            ("play jazz".into(), false)
        );
        assert!(is_shut_up("ole hiljaa nyt", &["hiljaa".into()]));
    }
}
