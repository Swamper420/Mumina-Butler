//! Incoming voice: per-speaker buffering and silence segmentation, wake word detection (with
//! barge-in), speech-to-text, then the voice router.

use std::sync::Arc;
use std::time::Instant;

use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, warn};

use super::Butler;
use crate::audio::manager::{AudioManager, AudioManagerConfig, VoiceClip};
use crate::transport::{SessionId, User};

#[derive(Debug)]
pub enum PipelineEvent {
    Voice {
        user: User,
        pcm: Vec<i16>,
    },
    /// The session left: drop its buffer and wake word state.
    RemoveUser(SessionId),
    /// Drop everything (reconnect).
    Reset,
}

/// Run the pipeline until cancelled.
pub async fn run(
    butler: Arc<Butler>,
    mut events: mpsc::Receiver<PipelineEvent>,
    cancel: CancellationToken,
) {
    let mut manager = AudioManager::new(AudioManagerConfig::from_config(
        &butler.config.audio,
        &butler.config.mumina,
    ));
    let mut ticker = tokio::time::interval(butler.config.audio.poll_rate);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    loop {
        tokio::select! {
            () = cancel.cancelled() => return,
            event = events.recv() => match event {
                Some(event) => handle_event(&butler, &mut manager, event).await,
                None => return,
            },
            _ = ticker.tick() => poll(&butler, &mut manager, Instant::now()),
        }
    }
}

async fn handle_event(butler: &Arc<Butler>, manager: &mut AudioManager, event: PipelineEvent) {
    match event {
        PipelineEvent::Voice { user, pcm } => {
            if !manager.accepts(&user) || pcm.is_empty() {
                return;
            }
            let session = user.session_id;
            manager.push(&user, &pcm, Instant::now());
            if butler.detector.is_some()
                && !manager.wake_detected(session)
                && detect_wake(butler, session, pcm).await
            {
                manager.mark_wake_detected(session);
                on_wake(butler, &user.name);
            }
        }
        PipelineEvent::RemoveUser(session) => {
            manager.remove_user(session);
            if let Some(detector) = &butler.detector {
                detector.remove(&session.to_string());
            }
        }
        PipelineEvent::Reset => {
            manager.clear();
            // The next connection hands out session ids afresh.
            if let Some(detector) = &butler.detector {
                detector.clear();
            }
        }
    }
}

/// Feed the detector off the async workers; `true` when the wake word fired.
async fn detect_wake(butler: &Butler, session: SessionId, pcm: Vec<i16>) -> bool {
    let Some(detector) = butler.detector.clone() else {
        return false;
    };
    match tokio::task::spawn_blocking(move || detector.feed(&session.to_string(), &pcm)).await {
        Ok(Ok(detection)) => detection.triggered,
        Ok(Err(err)) => {
            warn!(%err, "wake word inference failed");
            false
        }
        Err(err) => {
            warn!(%err, "wake word task failed");
            false
        }
    }
}

/// Barge-in (stop talking when addressed) and the activation acknowledgement.
fn on_wake(butler: &Butler, user: &str) {
    info!(user, "wake word detected");
    if butler.config.wakeword.barge_in {
        butler.speech.interrupt();
    }
    butler.speech.ack();
}

/// Close finished utterances and transcribe them concurrently.
pub fn poll(butler: &Arc<Butler>, manager: &mut AudioManager, now: Instant) {
    let outcome = manager.poll(now, butler.detector.is_some());
    if let Some(detector) = &butler.detector {
        for session in &outcome.ended {
            detector.reset(&session.to_string());
        }
    }
    if !butler.state.listening() {
        return;
    }
    for clip in outcome.clips {
        let butler = butler.clone();
        tokio::spawn(async move { process_clip(&butler, clip).await });
    }
}

/// STT, transcript bookkeeping and voice command routing for one utterance.
pub async fn process_clip(butler: &Arc<Butler>, clip: VoiceClip) {
    debug!(user = %clip.user, samples = clip.samples.len(), "transcribing");
    let text = match butler.stt.transcribe(&clip.samples).await {
        Ok(text) => text.trim().to_string(),
        Err(err) => {
            warn!(%err, user = %clip.user, "transcription failed");
            return;
        }
    };
    if text.is_empty() {
        return;
    }
    info!(user = %clip.user, text = %text, "heard");
    butler.state.add_transcript(&clip.user, &text);
    crate::commands::voice::handle(butler, &clip.user, &text).await;
}
