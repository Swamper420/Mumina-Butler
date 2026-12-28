//! `?` chat commands. Every reply is plain text.

use std::path::PathBuf;
use std::sync::Arc;

use rand::Rng;
use rand::distributions::Alphanumeric;
use tracing::{info, warn};

use super::intent::VoiceIntent;
use super::router::action_label;
use super::voice::{self, dislike_current, play_direct};
use super::{
    format_duration_en, is_vague_music_request, parse_recommend_args, parse_seek_arg,
    parse_text_reminder,
};
use crate::audio::{SAMPLE_RATE, encode_wav};
use crate::bot::Butler;
use crate::bot::scheduler::schedule_reminder;
use crate::error::{ButlerError, Result};
use crate::music::{MusicCommand, RepeatMode};
use crate::services::search::format_search_context;
use crate::transport::User;
use crate::util::{clean_spoken_text, collapse_whitespace};

/// Longest text accepted by `?say` / `?saysave`.
pub const MAX_SAY_CHARS: usize = 1000;

pub const HELP_TEXT: &str = "Available commands:\n\
?help, ?status, ?ping, ?listen, ?search <query>\n\
Speech: ?say <text>, ?saysave <text>, ?voice [name]\n\
Brain: ?prompt [text|reset], ?memory, ?forget, ?undo, ?remind [in] <n> <seconds|minutes|hours> [about] <message>\n\
Music: ?play <query|url>, ?recommend [vibe] [2-5], ?surprise, ?history, ?dislike, ?stop, ?pause, ?resume, ?skip, ?seek <1:30|+15|-10>, ?clear, ?queue, ?now, ?volume <0-100>, ?repeat <times>, ?mode <one-shot|repeat|random>\n\
Or just say what you want, in English or Finnish: ? a bit quieter, ? vaihda biisi ja laita kovempaa\n\
Use ?status to check system health.";

/// Route one chat message.
pub async fn handle(butler: &Arc<Butler>, sender: &User, body: &str) {
    if butler.is_ignored(&sender.name) {
        return;
    }
    let text = body.trim();
    if !text.starts_with('?') {
        return;
    }
    let (cmd, arg) = match text.split_once(char::is_whitespace) {
        Some((c, a)) => (c.to_lowercase(), a.trim()),
        None => (text.to_lowercase(), ""),
    };
    info!(user = %sender.name, cmd = %cmd, "text command");
    let reply = |t: String| async move { butler.send_chat(&t).await };
    match cmd.as_str() {
        "?help" => reply(HELP_TEXT.into()).await,
        "?status" => {
            let lines: Vec<String> = butler.status().await.iter().map(|(k, v)| format!("{k}: {v}")).collect();
            reply(format!("System status:\n{}", lines.join("\n"))).await;
        }
        "?ping" => reply("Pong!".into()).await,
        "?listen" => {
            let on = butler.state.toggle_listening();
            reply(format!("Listening: {}", if on { "ON" } else { "OFF" })).await;
        }
        "?forget" => {
            butler.brain.reset_memory();
            reply("Memory wiped.".into()).await;
        }
        "?memory" => {
            let on = butler.brain.toggle_memory();
            reply(format!("Context memory: {}", if on { "ENABLED" } else { "DISABLED" })).await;
        }
        "?undo" => {
            let msg = if butler.brain.undo_memory() { "Last interaction forgotten." } else { "No memory to undo." };
            reply(msg.into()).await;
        }
        "?prompt" => prompt(butler, arg).await,
        "?voice" => voice(butler, arg).await,
        "?say" => {
            if arg.chars().count() > MAX_SAY_CHARS {
                reply(format!("Error: text-to-speech is limited to {MAX_SAY_CHARS} characters.")).await;
            } else if !arg.is_empty() {
                butler.speech.say(arg);
            }
        }
        "?saysave" => saysave(butler, arg).await,
        "?remind" => match parse_text_reminder(arg) {
            Some(r) => {
                let when = format_duration_en(r.seconds);
                schedule_reminder(butler, r.seconds, r.message.clone());
                reply(format!("Reminder scheduled: I will remind you in {when} about {}.", r.message)).await;
            }
            None if loose(butler, &sender.name, text).await => {}
            None => reply("Usage: ?remind [in] <amount> <second|minute|hour>s [about] <message>\nExample: ?remind in 10 minutes about standup".into()).await,
        },
        "?search" => search(butler, &sender.name, arg).await,
        "?play" => play(butler, arg).await,
        "?recommend" => {
            let (desc, count) = parse_recommend_args(arg);
            recommend(butler, &desc, count).await;
        }
        "?surprise" => recommend(butler, "", 1).await,
        "?history" => {
            let history = butler.recommender.history().recent(10);
            if history.is_empty() {
                reply("No recently played tracks yet.".into()).await;
            } else {
                reply(format!("Recently played:\n{}", numbered(&history))).await;
            }
        }
        "?dislike" => match dislike_current(butler).await {
            Some(song) => reply(format!("Noted, I'll avoid {song} from now on. Skipping...")).await,
            None => reply("Nothing to dislike right now.".into()).await,
        },
        "?now" => butler.music(MusicCommand::NowPlaying).await,
        "?queue" => butler.music(MusicCommand::Queue).await,
        "?skip" => butler.music(MusicCommand::Skip).await,
        "?seek" => match parse_seek_arg(arg) {
            Some(target) => butler.music(MusicCommand::Seek(target)).await,
            None if loose(butler, &sender.name, text).await => {}
            None => reply("Usage: ?seek <1:30 | +15 | -10>".into()).await,
        },
        "?clear" => butler.music(MusicCommand::Clear).await,
        "?stop" => butler.music(MusicCommand::Stop).await,
        "?pause" => butler.music(MusicCommand::Pause).await,
        "?resume" => butler.music(MusicCommand::Resume).await,
        "?volume" => match arg.parse::<i64>() {
            Ok(level) => butler.set_volume(u8::try_from(level.clamp(0, 100)).unwrap_or(100)).await,
            Err(_) if loose(butler, &sender.name, text).await => {}
            Err(_) => reply("Usage: ?volume <0-100>".into()).await,
        },
        "?repeat" => match arg.parse::<i64>() {
            Ok(count) => butler.music(MusicCommand::Repeat(RepeatMode::from_count(count))).await,
            Err(_) if loose(butler, &sender.name, text).await => {}
            Err(_) => reply("Usage: ?repeat <times> (0 turns repeat off)".into()).await,
        },
        "?mode" => match MusicCommand::mode(arg) {
            Some(command) => butler.music(command).await,
            None if loose(butler, &sender.name, text).await => {}
            None => reply("Usage: ?mode <one-shot|repeat|random>".into()).await,
        },
        _ => free_text(butler, &sender.name, text).await,
    }
}

/// `? make it quieter` / `?skpi`: anything that is not a known command is understood like speech.
async fn free_text(butler: &Arc<Butler>, user: &str, text: &str) {
    let words = text.trim_start_matches('?').trim();
    if !words.chars().any(char::is_alphanumeric) {
        return; // "??", "?!"
    }
    let context = butler.command_context().await;
    let intents = butler.classifier.classify(words, &context).await;
    let only_chat = intents.iter().all(|i| matches!(i, VoiceIntent::Chat(_)));
    if only_chat && !text.contains(char::is_whitespace) {
        butler
            .send_chat("Unknown command. Try ?help, or say what you want: ? a bit quieter")
            .await;
        return;
    }
    run_and_echo(butler, user, words, intents).await;
}

/// Loosely worded arguments of a known command (`?volume a bit lower`); `false` when they make
/// no sense either.
async fn loose(butler: &Arc<Butler>, user: &str, text: &str) -> bool {
    let words = text.trim_start_matches('?');
    if !words.contains(char::is_whitespace) {
        return false;
    }
    let context = butler.command_context().await;
    match butler.classifier.understand(words, &context).await {
        Some(intents) => {
            run_and_echo(butler, user, words, intents).await;
            true
        }
        None => false,
    }
}

/// Carry out `intents`, telling the text user how the words were understood.
async fn run_and_echo(butler: &Arc<Butler>, user: &str, words: &str, intents: Vec<VoiceIntent>) {
    info!(user, ?intents, "free text command");
    let labels: Vec<String> = intents.iter().filter_map(action_label).collect();
    if !labels.is_empty() {
        butler
            .send_chat(&format!("OK: {}", labels.join(", ")))
            .await;
    }
    voice::run(butler, user, words, intents).await;
}

fn numbered(items: &[String]) -> String {
    items
        .iter()
        .enumerate()
        .map(|(i, t)| format!("{}. {t}", i + 1))
        .collect::<Vec<_>>()
        .join("\n")
}

async fn prompt(butler: &Butler, arg: &str) {
    if arg.is_empty() {
        let current = butler
            .state
            .dynamic_prompt()
            .unwrap_or_else(|| "Default".into());
        butler
            .send_chat(&format!(
                "Current dynamic prompt: {current}. Use '?prompt reset' to restore the default."
            ))
            .await;
    } else if arg.eq_ignore_ascii_case("reset") {
        butler.state.set_dynamic_prompt(None);
        butler.send_chat("System prompt reset to default.").await;
    } else {
        butler.state.set_dynamic_prompt(Some(arg.to_string()));
        butler.send_chat("System prompt updated.").await;
    }
}

async fn voice(butler: &Butler, arg: &str) {
    let voices = butler
        .speech
        .tts()
        .list_voices()
        .await
        .unwrap_or_else(|err| {
            warn!(%err, "cannot list TTS voices");
            Vec::new()
        });
    if arg.is_empty() {
        let list = if voices.is_empty() {
            "none returned by the TTS API".to_string()
        } else {
            voices.join(", ")
        };
        butler.send_chat(&format!("Available voices: {list}")).await;
        return;
    }
    // Unknown names are allowed (the TTS server may accept voices it does not list).
    let chosen = voices
        .iter()
        .find(|v| v.eq_ignore_ascii_case(arg))
        .map_or(arg, String::as_str);
    butler.state.set_voice_id(chosen);
    butler
        .send_chat(&format!("Voice changed to: {chosen}"))
        .await;
}

async fn search(butler: &Arc<Butler>, user: &str, arg: &str) {
    if arg.is_empty() {
        butler
            .send_chat("Käyttö: ?search <hakusana>\nEsimerkki: ?search sää Helsingissä")
            .await;
        return;
    }
    butler
        .send_chat(&format!("Haetaan verkosta: {arg}..."))
        .await;
    let searcher = butler.brain.searcher();
    let results = searcher
        .search(arg, searcher.default_max_results())
        .await
        .unwrap_or_else(|err| {
            warn!(%err, "web search failed");
            Vec::new()
        });
    if results.is_empty() {
        butler
            .send_chat(&format!("Hakutuloksia ei löytynyt hakusanalle '{arg}'."))
            .await;
        return;
    }
    info!(user, query = arg, results = results.len(), "search summary");
    butler.speech.say_stream(
        &butler.brain,
        format!("Summarize the search results for '{arg}' concisely in English."),
        butler.state.dynamic_prompt(),
        Some(format_search_context(arg, &results)),
    );
}

async fn play(butler: &Arc<Butler>, arg: &str) {
    if arg.is_empty() {
        butler
            .send_chat("Usage: ?play <query or URL> (or try ?recommend, ?surprise)")
            .await;
    } else if is_vague_music_request(arg) {
        recommend(butler, arg, 1).await;
    } else {
        let canonical = butler.recommender.resolve_track(arg).await;
        butler
            .send_chat(&format!("Queued: {}", canonical.as_deref().unwrap_or(arg)))
            .await;
        play_direct(butler, arg).await;
    }
}

async fn recommend(butler: &Arc<Butler>, desc: &str, count: usize) {
    let rec = butler.recommend(desc, count).await;
    match rec.tracks.as_slice() {
        [] => {
            butler
                .send_chat("Sorry, I couldn't find a matching song right now.")
                .await
        }
        [one] => butler.send_chat(&format!("Queued: {one}")).await,
        many => {
            butler
                .send_chat(&format!(
                    "Queued {} tracks:\n{}",
                    many.len(),
                    numbered(many)
                ))
                .await;
        }
    }
    for track in &rec.tracks {
        butler.music(MusicCommand::play(track)).await;
    }
}

fn saysave_path(dir: &std::path::Path) -> PathBuf {
    let suffix: String = rand::thread_rng()
        .sample_iter(&Alphanumeric)
        .take(4)
        .map(|c| char::from(c).to_ascii_lowercase())
        .collect();
    let stamp = chrono::Local::now().format("%Y%m%d_%H%M%S");
    dir.join(format!("saysave_{stamp}_{suffix}.wav"))
}

/// Speak `text` and upload it as a WAV chat attachment.
async fn saysave(butler: &Arc<Butler>, arg: &str) {
    if arg.is_empty() {
        butler.send_chat("Usage: ?saysave <text>").await;
        return;
    }
    if arg.chars().count() > MAX_SAY_CHARS {
        butler
            .send_chat(&format!(
                "Error: text-to-speech is limited to {MAX_SAY_CHARS} characters."
            ))
            .await;
        return;
    }
    let text = collapse_whitespace(&clean_spoken_text(arg));
    if text.is_empty() {
        butler
            .send_chat("Error: empty text provided for saysave.")
            .await;
        return;
    }
    if let Err(err) = saysave_inner(butler, &text).await {
        warn!(%err, "saysave failed");
        butler
            .send_chat(&format!("Error: failed to save the voiceline: {err}"))
            .await;
    }
}

async fn saysave_inner(butler: &Arc<Butler>, text: &str) -> Result<()> {
    let pcm = butler.speech.synthesize(text).await?;
    if pcm.is_empty() {
        return Err(ButlerError::Audio(
            "speech generation returned no audio".into(),
        ));
    }
    let pcm = Arc::new(pcm);
    butler.speech.play_pcm(pcm.clone());
    let path = saysave_path(&butler.config.saysave_dir);
    let file = path.clone();
    tokio::task::spawn_blocking(move || -> Result<()> {
        let wav = encode_wav(&pcm, SAMPLE_RATE)?;
        if let Some(dir) = file.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(&file, wav)?;
        Ok(())
    })
    .await
    .map_err(|e| ButlerError::Audio(format!("saysave task: {e}")))??;
    let caption: String = format!("🗣️ {}", text.chars().take(200).collect::<String>());
    butler.transport.upload_attachment(&path, &caption).await
}
