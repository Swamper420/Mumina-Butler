//! Voice command routing: wake word stripping, the deterministic `shut up` fast path, intent
//! classification and execution (spoken replies are Finnish, like the original butler).

use std::sync::Arc;

use tracing::{info, warn};

use super::intent::{VoiceIntent, is_shut_up};
use super::router::action_label;
use super::{clean_voice_text, format_duration_fi, has_trigger, triggers};
use crate::bot::Butler;
use crate::bot::scheduler::schedule_reminder;
use crate::music::MusicCommand;
use crate::music::RepeatMode;
use crate::music::track::normalize_track;
use crate::services::search::contains_phrase;
use crate::transport::Playback;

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
    let context = butler.command_context().await;
    let intents = butler.classifier.classify(&content, &context).await;
    info!(user, ?intents, "voice command");
    run(butler, user, &content, intents).await;
    true
}

/// Carry out `intents` in order, remembering the last one that changed something.
pub async fn run(butler: &Arc<Butler>, user: &str, content: &str, intents: Vec<VoiceIntent>) {
    for intent in intents {
        if let Some(label) = action_label(&intent) {
            butler.state.set_last_action(label);
        }
        execute(butler, user, content, intent).await;
    }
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
            let desc = current_song(butler)
                .await
                .map(|song| format!("more like {song}"))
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
        VoiceIntent::NowPlaying => match butler.transport.music_state().await {
            Some(music) => match music.current.filter(|_| music.playback != Playback::Idle) {
                Some(song) => speech.say(&format!("Nyt soi {song}.")),
                None => speech.say("Nyt ei soi mikään."),
            },
            None => butler.music(MusicCommand::NowPlaying).await,
        },
        VoiceIntent::Queue => match butler.transport.music_state().await {
            Some(music) if music.upcoming.is_empty() => speech.say("Jonossa ei ole muuta."),
            Some(music) => speech.say(&format!("Seuraavaksi: {}.", music.upcoming.join(", "))),
            None => butler.music(MusicCommand::Queue).await,
        },
        VoiceIntent::ClearQueue => {
            butler.music(MusicCommand::Clear).await;
            speech.say("Jono tyhjennetty.");
        }
        VoiceIntent::Dislike => {
            speech.confirm("SKIP", None);
            match dislike_current(butler).await {
                Some(song) => speech.say(&format!("Selvä, en soita enää kappaletta {song}.")),
                None => speech.say("Mikään ei soi juuri nyt."),
            }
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

/// The song playing now, worded as in the play history when it came from there; the last queued
/// song when the music bot does not tell.
async fn current_song(butler: &Butler) -> Option<String> {
    let history = butler.recommender.history();
    let playing = butler
        .transport
        .music_state()
        .await
        .filter(|music| music.playback != Playback::Idle)
        .and_then(|music| music.current);
    let Some(playing) = playing else {
        return history.last_played();
    };
    let key = normalize_track(&playing);
    let known = history.recent(10).into_iter().find(|track| {
        let track = normalize_track(track);
        !track.is_empty() && contains_phrase(&key, &track)
    });
    Some(known.unwrap_or(playing))
}

/// Never play the current song again and skip it; returns the song.
pub async fn dislike_current(butler: &Butler) -> Option<String> {
    let song = current_song(butler).await?;
    if !butler.recommender.history().dislike(&song).await {
        return None;
    }
    butler.music(MusicCommand::Skip).await;
    Some(song)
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
