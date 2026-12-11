//! Silence-threshold segmentation of per-speaker voice streams into utterance clips, plus
//! filtering of ignored users and other bots.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use super::buffer::ClipBuffer;
use super::samples_for;
use crate::config::{AudioConfig, MuminaConfig};
use crate::transport::User;

#[derive(Debug, Clone)]
pub struct AudioManagerConfig {
    pub silence_threshold: Duration,
    pub min_samples: usize,
    pub max_samples: usize,
    pub ignored_users: Vec<String>,
    pub ignore_bot_audio: bool,
    /// The bot's own nickname (never transcribed).
    pub own_name: String,
}

impl AudioManagerConfig {
    #[must_use]
    pub fn from_config(audio: &AudioConfig, mumina: &MuminaConfig) -> Self {
        Self {
            silence_threshold: audio.silence_threshold,
            min_samples: samples_for(audio.min_audio_length),
            max_samples: samples_for(audio.max_buffer),
            ignored_users: mumina.ignored_users.clone(),
            ignore_bot_audio: audio.ignore_bot_audio,
            own_name: mumina.username.clone(),
        }
    }
}

/// A finished utterance ready for speech-to-text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VoiceClip {
    pub user: String,
    pub samples: Vec<i16>,
}

/// What one [`AudioManager::poll`] produced.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct PollOutcome {
    /// Utterances to transcribe.
    pub clips: Vec<VoiceClip>,
    /// Speakers whose utterance ended (transcribed or discarded): reset their wake word state.
    pub ended: Vec<String>,
}

#[derive(Debug)]
struct UserStream {
    buffer: ClipBuffer,
    wake_detected: bool,
}

#[derive(Debug)]
pub struct AudioManager {
    config: AudioManagerConfig,
    streams: HashMap<String, UserStream>,
}

impl AudioManager {
    #[must_use]
    pub fn new(config: AudioManagerConfig) -> Self {
        Self {
            config,
            streams: HashMap::new(),
        }
    }

    /// Whether audio from `user` should be buffered at all.
    #[must_use]
    pub fn accepts(&self, user: &User) -> bool {
        if user.name == self.config.own_name {
            return false;
        }
        if self.config.ignored_users.iter().any(|u| u == &user.name) {
            return false;
        }
        !(self.config.ignore_bot_audio && user.is_bot)
    }

    /// Buffer a voice packet from `user` received at `now`.
    pub fn push(&mut self, user: &str, pcm: &[i16], now: Instant) {
        let max = self.config.max_samples;
        self.streams
            .entry(user.to_string())
            .or_insert_with(|| UserStream {
                buffer: ClipBuffer::new(max),
                wake_detected: false,
            })
            .buffer
            .push(pcm, now);
    }

    /// Record that the wake word was heard in `user`'s current utterance.
    pub fn mark_wake_detected(&mut self, user: &str) {
        if let Some(stream) = self.streams.get_mut(user) {
            stream.wake_detected = true;
        }
    }

    #[must_use]
    pub fn wake_detected(&self, user: &str) -> bool {
        self.streams.get(user).is_some_and(|s| s.wake_detected)
    }

    /// Close every utterance followed by at least `silence_threshold` of silence.
    ///
    /// With `wake_required`, utterances in which the wake word was never detected are
    /// discarded; utterances shorter than `min_samples` are always discarded.
    pub fn poll(&mut self, now: Instant, wake_required: bool) -> PollOutcome {
        let mut outcome = PollOutcome::default();
        for (name, stream) in &mut self.streams {
            let silent = stream
                .buffer
                .last_packet()
                .is_some_and(|t| now.saturating_duration_since(t) > self.config.silence_threshold);
            if !silent || stream.buffer.is_empty() {
                continue;
            }
            let samples = stream.buffer.take();
            let woke = std::mem::take(&mut stream.wake_detected);
            outcome.ended.push(name.clone());
            if wake_required && !woke {
                continue;
            }
            if samples.len() >= self.config.min_samples {
                outcome.clips.push(VoiceClip {
                    user: name.clone(),
                    samples,
                });
            }
        }
        outcome.ended.sort();
        outcome.clips.sort_by(|a, b| a.user.cmp(&b.user));
        outcome
    }

    /// Forget a speaker entirely (they left).
    pub fn remove_user(&mut self, user: &str) {
        self.streams.remove(user);
    }

    /// Drop all buffered audio (e.g. after a reconnect, or when listening is turned off).
    pub fn clear(&mut self) {
        self.streams.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn manager(ignore_bots: bool) -> AudioManager {
        AudioManager::new(AudioManagerConfig {
            silence_threshold: Duration::from_millis(500),
            min_samples: 100,
            max_samples: 10_000,
            ignored_users: vec!["MusicBot".into()],
            ignore_bot_audio: ignore_bots,
            own_name: "Obama".into(),
        })
    }

    fn user(name: &str, is_bot: bool) -> User {
        User {
            session_id: 1,
            name: name.into(),
            channel_id: Some(1),
            is_bot,
        }
    }

    #[test]
    fn filters_ignored_own_and_bot_audio() {
        let m = manager(true);
        assert!(m.accepts(&user("alice", false)));
        assert!(!m.accepts(&user("MusicBot", false)));
        assert!(!m.accepts(&user("Obama", false)));
        assert!(!m.accepts(&user("dj", true)));
        assert!(manager(false).accepts(&user("dj", true)));
    }

    #[test]
    fn segments_on_silence_and_enforces_min_length() {
        let mut m = manager(true);
        let t0 = Instant::now();
        m.push("alice", &[1; 200], t0);
        m.push("bob", &[1; 50], t0);
        // Still speaking: nothing yet.
        assert!(
            m.poll(t0 + Duration::from_millis(300), false)
                .clips
                .is_empty()
        );
        let out = m.poll(t0 + Duration::from_millis(600), false);
        assert_eq!(out.clips.len(), 1);
        assert_eq!(out.clips[0].user, "alice");
        assert_eq!(out.clips[0].samples.len(), 200);
        // bob's clip was too short, but his utterance still ended.
        assert_eq!(out.ended, vec!["alice", "bob"]);
        assert!(m.poll(t0 + Duration::from_secs(5), false).clips.is_empty());
    }

    #[test]
    fn wake_requirement_discards_unwoken_utterances() {
        let mut m = manager(true);
        let t0 = Instant::now();
        m.push("alice", &[1; 200], t0);
        m.push("bob", &[1; 200], t0);
        m.mark_wake_detected("bob");
        assert!(m.wake_detected("bob"));
        let out = m.poll(t0 + Duration::from_secs(1), true);
        assert_eq!(out.clips.len(), 1);
        assert_eq!(out.clips[0].user, "bob");
        assert!(!m.wake_detected("bob"));
    }

    #[test]
    fn clear_and_remove_drop_audio() {
        let mut m = manager(true);
        let t0 = Instant::now();
        m.push("alice", &[1; 200], t0);
        m.remove_user("alice");
        m.push("bob", &[1; 200], t0);
        m.clear();
        assert_eq!(
            m.poll(t0 + Duration::from_secs(1), false),
            PollOutcome::default()
        );
    }
}
