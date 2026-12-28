//! Runtime-mutable bot state (never the config): listening toggle, speech generation for
//! interruption, active TTS voice, last music volume, dynamic system prompt and recent
//! transcripts.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Mutex, RwLock};
use std::time::{Duration, Instant};

use crate::brain::Transcript;
use crate::util::lock;

/// Transcripts kept for DJ context and the hourly report.
const MAX_TRANSCRIPTS: usize = 50;
/// How long "a bit more" can refer to the last command.
const LAST_ACTION_TTL: Duration = Duration::from_secs(120);
/// The music bot's volume until someone sets it.
pub const DEFAULT_VOLUME: u8 = 50;

#[derive(Debug)]
pub struct BotState {
    started: Instant,
    listening: AtomicBool,
    connected: AtomicBool,
    speech_generation: AtomicU64,
    last_volume: AtomicU8,
    voice_id: RwLock<String>,
    dynamic_prompt: RwLock<Option<String>>,
    transcripts: Mutex<VecDeque<Transcript>>,
    last_action: Mutex<Option<(Instant, String)>>,
}

impl BotState {
    #[must_use]
    pub fn new(voice_id: &str) -> Self {
        Self {
            started: Instant::now(),
            listening: AtomicBool::new(true),
            connected: AtomicBool::new(false),
            speech_generation: AtomicU64::new(0),
            last_volume: AtomicU8::new(DEFAULT_VOLUME),
            voice_id: RwLock::new(voice_id.to_string()),
            dynamic_prompt: RwLock::new(None),
            transcripts: Mutex::new(VecDeque::new()),
            last_action: Mutex::new(None),
        }
    }

    #[must_use]
    pub fn uptime(&self) -> Duration {
        self.started.elapsed()
    }

    #[must_use]
    pub fn listening(&self) -> bool {
        self.listening.load(Ordering::SeqCst)
    }

    /// Flip listening; returns the new value.
    pub fn toggle_listening(&self) -> bool {
        !self.listening.fetch_xor(true, Ordering::SeqCst)
    }

    #[must_use]
    pub fn connected(&self) -> bool {
        self.connected.load(Ordering::SeqCst)
    }

    pub fn set_connected(&self, value: bool) {
        self.connected.store(value, Ordering::SeqCst);
    }

    #[must_use]
    pub fn speech_generation(&self) -> u64 {
        self.speech_generation.load(Ordering::SeqCst)
    }

    /// Invalidate everything queued or being spoken; returns the new generation.
    pub fn next_speech_generation(&self) -> u64 {
        self.speech_generation.fetch_add(1, Ordering::SeqCst) + 1
    }

    #[must_use]
    pub fn last_volume(&self) -> u8 {
        self.last_volume.load(Ordering::SeqCst)
    }

    pub fn set_last_volume(&self, volume: u8) {
        self.last_volume.store(volume.min(100), Ordering::SeqCst);
    }

    /// `last_volume + delta`, clamped to 0..=100.
    #[must_use]
    pub fn volume_after(&self, delta: i32) -> u8 {
        u8::try_from((i32::from(self.last_volume()) + delta).clamp(0, 100)).unwrap_or(100)
    }

    #[must_use]
    pub fn voice_id(&self) -> String {
        self.voice_id
            .read()
            .map_or_else(|e| e.into_inner().clone(), |v| v.clone())
    }

    pub fn set_voice_id(&self, voice: &str) {
        match self.voice_id.write() {
            Ok(mut v) => *v = voice.to_string(),
            Err(e) => *e.into_inner() = voice.to_string(),
        }
    }

    #[must_use]
    pub fn dynamic_prompt(&self) -> Option<String> {
        self.dynamic_prompt
            .read()
            .map_or_else(|e| e.into_inner().clone(), |v| v.clone())
    }

    pub fn set_dynamic_prompt(&self, prompt: Option<String>) {
        match self.dynamic_prompt.write() {
            Ok(mut v) => *v = prompt,
            Err(e) => *e.into_inner() = prompt,
        }
    }

    /// The last command carried out, unless it is too old to refer to.
    #[must_use]
    pub fn last_action(&self) -> Option<String> {
        lock(&self.last_action)
            .as_ref()
            .filter(|(at, _)| at.elapsed() < LAST_ACTION_TTL)
            .map(|(_, action)| action.clone())
    }

    pub fn set_last_action(&self, action: String) {
        *lock(&self.last_action) = Some((Instant::now(), action));
    }

    pub fn add_transcript(&self, user: &str, text: &str) {
        let mut transcripts = lock(&self.transcripts);
        transcripts.push_back(Transcript {
            at: Instant::now(),
            user: user.to_string(),
            text: text.to_string(),
        });
        while transcripts.len() > MAX_TRANSCRIPTS {
            transcripts.pop_front();
        }
    }

    /// All kept transcripts, oldest first.
    #[must_use]
    pub fn transcripts(&self) -> Vec<Transcript> {
        lock(&self.transcripts).iter().cloned().collect()
    }

    /// Transcripts newer than `window`.
    #[must_use]
    pub fn transcripts_within(&self, window: Duration) -> Vec<Transcript> {
        lock(&self.transcripts)
            .iter()
            .filter(|t| t.at.elapsed() <= window)
            .cloned()
            .collect()
    }
}

/// `1h 2m 3s`.
#[must_use]
pub fn format_uptime(uptime: Duration) -> String {
    let secs = uptime.as_secs();
    format!("{}h {}m {}s", secs / 3600, secs % 3600 / 60, secs % 60)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn toggles_generation_and_volume() {
        let s = BotState::new("v1");
        assert!(s.listening());
        assert!(!s.toggle_listening());
        assert!(s.toggle_listening());
        assert_eq!(s.next_speech_generation(), 1);
        assert_eq!(s.speech_generation(), 1);
        assert_eq!(s.volume_after(-15), 35);
        s.set_last_volume(95);
        assert_eq!(s.volume_after(15), 100);
        s.set_last_volume(5);
        assert_eq!(s.volume_after(-15), 0);
        s.set_voice_id("v2");
        assert_eq!(s.voice_id(), "v2");
        for i in 0..60 {
            s.add_transcript("u", &i.to_string());
        }
        assert_eq!(s.transcripts().len(), 50);
        assert_eq!(s.transcripts()[0].text, "10");
        assert_eq!(format_uptime(Duration::from_secs(3723)), "1h 2m 3s");
    }
}
