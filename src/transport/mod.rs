//! The Mumina transport boundary: everything the bot does on the voice server goes through
//! [`MuminaTransport`], so all bot logic is testable against [`fake::FakeTransport`].

#[cfg(any(test, feature = "test-utils"))]
pub mod fake;
pub mod music_panel;
pub mod native;

use std::path::Path;

use async_trait::async_trait;
use tokio::sync::mpsc;

use crate::error::Result;
use crate::music::{MusicCommand, RepeatMode};

pub type SessionId = u16;
pub type ChannelId = u16;

/// Mumina's server-side limit for a chat message body, in bytes.
pub const MAX_CHAT_BYTES: usize = 16 * 1024;

/// A connected peer, as the bot sees it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct User {
    pub session_id: SessionId,
    pub name: String,
    pub channel_id: Option<ChannelId>,
    /// Automated client (shown with a BOT badge), e.g. the music bot.
    pub is_bot: bool,
}

/// Everything the bot reacts to.
#[derive(Debug, Clone, PartialEq)]
pub enum TransportEvent {
    /// Decoded speech from a peer in the bot's channel (48 kHz mono `i16`).
    Voice {
        user: User,
        pcm: Vec<i16>,
    },
    /// A plain-text chat message posted in the bot's channel by someone else.
    TextMessage {
        sender: User,
        body: String,
    },
    UserJoined(User),
    /// A peer changed channel (`from` is where they were before).
    UserMoved {
        user: User,
        from: Option<ChannelId>,
    },
    UserLeft(User),
    /// The connection is gone; no further events follow on this stream.
    Disconnected {
        reason: String,
    },
}

/// What became of a music command sent with [`MuminaTransport::send_music`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MusicDelivery {
    /// The music bot carried it out, without anything posted in chat; the text is its short
    /// answer (for `!np` / `!queue`: the now-playing line or the queue listing).
    Done(Option<String>),
    /// The music bot refused or failed it (no search results, bad link, ...).
    Refused(String),
    /// No music bot can be reached out of band (no music bot publishes a panel, or the panel
    /// stream closed): the caller may post the chat command instead.
    Unavailable(String),
}

/// What the music bot is doing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Playback {
    Playing,
    Paused,
    /// Nothing is playing.
    Idle,
}

/// The music bot's state, read from its published panel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MusicState {
    pub volume: u8,
    pub playback: Playback,
    pub repeat: RepeatMode,
    /// `Artist - Title` of the current song.
    pub current: Option<String>,
    /// The next few songs.
    pub upcoming: Vec<String>,
}

#[async_trait]
pub trait MuminaTransport: Send + Sync {
    /// Connect, authenticate, join the target channel and return this session's event stream.
    /// Fatal failures (no account, certificate pin, unknown channel) are
    /// [`crate::error::ButlerError::FatalConnection`].
    async fn connect(&self) -> Result<mpsc::Receiver<TransportEvent>>;
    /// Close the current session (no-op when not connected).
    async fn disconnect(&self);
    /// Send a plain-text chat message to the bot's channel (truncated to [`MAX_CHAT_BYTES`]).
    async fn send_chat(&self, text: &str) -> Result<()>;
    /// Send a command straight to the music bot (Mumina bot panel request), without chat.
    async fn send_music(&self, command: &MusicCommand) -> Result<MusicDelivery>;
    /// What the music bot is doing, read from its published panel (`None` when no music bot
    /// panel is reachable).
    async fn music_state(&self) -> Option<MusicState>;
    /// Upload a file and post it in the bot's channel with a caption.
    async fn upload_attachment(&self, path: &Path, caption: &str) -> Result<()>;
    /// Queue 48 kHz mono PCM to be spoken after anything already queued.
    fn send_audio(&self, pcm: &[i16]) -> Result<()>;
    /// Drop all queued speech immediately.
    fn stop_speaking(&self);
    /// Every connected peer except the bot itself.
    async fn users(&self) -> Vec<User>;
    /// The bot's current channel.
    async fn current_channel(&self) -> Option<ChannelId>;
    fn is_connected(&self) -> bool;
}

/// Truncate `text` to at most `limit` UTF-8 bytes without splitting a character, marking the
/// cut with `...`.
#[must_use]
pub fn truncate_utf8(text: &str, limit: usize) -> String {
    if text.len() <= limit {
        return text.to_string();
    }
    let budget = limit.saturating_sub(3);
    let mut end = budget;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}...", &text[..end])
}

/// Normalize an outgoing chat body: trimmed and within Mumina's size limit.
#[must_use]
pub fn prepare_chat(text: &str) -> String {
    truncate_utf8(text.trim(), MAX_CHAT_BYTES)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncation_respects_char_boundaries() {
        assert_eq!(truncate_utf8("short", 10), "short");
        assert_eq!(truncate_utf8("abcdefghij", 8), "abcde...");
        // 'ä' is two bytes: never split it.
        let s = "ääää";
        let cut = truncate_utf8(s, 6);
        assert_eq!(cut, "ä...");
        assert!(cut.len() <= 6);
        let long = "ö".repeat(MAX_CHAT_BYTES);
        let out = prepare_chat(&long);
        assert!(out.len() <= MAX_CHAT_BYTES);
        assert!(out.ends_with("..."));
    }
}
