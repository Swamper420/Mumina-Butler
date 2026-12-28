//! Timed work: spoken reminders, the hourly room status report and fast-audio precaching.

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

use chrono::{Local, Timelike};
use tracing::{info, warn};

use super::Butler;
use super::fast_audio::FastAudio;

/// Transcripts of the last minute feed the hourly report.
const REPORT_TRANSCRIPT_WINDOW: Duration = Duration::from_secs(60);

/// Speak `Reminder: <message>` after `seconds` (cancelled on shutdown).
pub fn schedule_reminder(butler: &Arc<Butler>, seconds: u64, message: String) {
    let speech = butler.speech.clone();
    let cancel = butler.cancel_token().clone();
    info!(seconds, message = %message, "reminder scheduled");
    tokio::spawn(async move {
        tokio::select! {
            () = cancel.cancelled() => {}
            () = tokio::time::sleep(Duration::from_secs(seconds)) => {
                speech.say(&format!("Reminder: {message}"));
            }
        }
    });
}

/// Time until the next full hour.
#[must_use]
pub fn until_next_hour(minute: u32, second: u32) -> Duration {
    let elapsed = u64::from(minute.min(59)) * 60 + u64::from(second.min(59));
    Duration::from_secs(3600 - elapsed)
}

/// Names of people in the room worth reporting on (once each, however many devices they use).
pub async fn active_users(butler: &Butler) -> Vec<String> {
    let channel = butler.transport.current_channel().await;
    let mut seen = HashSet::new();
    butler
        .transport
        .users()
        .await
        .into_iter()
        .filter(|u| !u.is_bot && !butler.is_ignored(&u.name))
        .filter(|u| channel.is_none() || u.channel_id == channel)
        .map(|u| u.name)
        .filter(|name| seen.insert(name.clone()))
        .collect()
}

/// Generate and speak one room report (skipped when nobody is around).
pub async fn hourly_report_once(butler: &Butler) {
    let users = active_users(butler).await;
    if users.is_empty() {
        return;
    }
    let transcripts = butler.state.transcripts_within(REPORT_TRANSCRIPT_WINDOW);
    let report = butler.brain.hourly_report(&users, &transcripts).await;
    if !report.is_empty() {
        butler.speech.say(&report);
    }
}

/// At every full hour, announce a room status report.
pub async fn hourly_report_worker(
    butler: Arc<Butler>,
    cancel: tokio_util::sync::CancellationToken,
) {
    info!("hourly reporter started");
    loop {
        let now = Local::now();
        let wait = until_next_hour(now.minute(), now.second());
        tokio::select! {
            () = cancel.cancelled() => return,
            () = tokio::time::sleep(wait) => {}
        }
        if butler.transport.is_connected() {
            hourly_report_once(&butler).await;
        }
        // Do not fire twice within the same second boundary.
        tokio::select! {
            () = cancel.cancelled() => return,
            () = tokio::time::sleep(Duration::from_secs(1)) => {}
        }
    }
}

/// Build the fast audio cache for every TTS voice (or just the configured one).
pub async fn precache_fast_audio(butler: Arc<Butler>) {
    let tts = butler.speech.tts().clone();
    let mut voices = match tts.list_voices().await {
        Ok(v) if !v.is_empty() => v,
        Ok(_) => Vec::new(),
        Err(err) => {
            warn!(%err, "cannot list TTS voices for fast audio");
            Vec::new()
        }
    };
    let current = butler.state.voice_id();
    if !voices.contains(&current) {
        voices.push(current);
    }
    let fast = tokio::select! {
        () = butler.cancel_token().cancelled() => return,
        f = FastAudio::precache(&butler.config.fast_audio, tts.as_ref(), &voices) => f,
    };
    butler.speech.set_fast_audio(fast);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn next_hour_wait() {
        assert_eq!(until_next_hour(0, 0), Duration::from_secs(3600));
        assert_eq!(until_next_hour(59, 59), Duration::from_secs(1));
        assert_eq!(until_next_hour(30, 0), Duration::from_secs(1800));
    }
}
