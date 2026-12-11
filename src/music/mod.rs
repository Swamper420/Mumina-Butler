//! Music: `mumina-music-bot` commands (sent through its player panel, with the `!` chat form
//! as fallback), the curated catalog, live catalog verification / discovery, play history and
//! the DJ recommender.

pub mod catalog;
pub mod discovery;
pub mod dj;
pub mod history;
pub mod recommender;
pub mod select;
pub mod track;
pub mod verifier;

use std::fmt;
use std::sync::LazyLock;

use regex::Regex;

static URL: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^https?://\S+$").unwrap_or_else(|_| unreachable!("static regex is valid"))
});

/// `mumina-music-bot` repeat modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RepeatMode {
    Off,
    One,
    All,
}

impl RepeatMode {
    /// Legacy numeric repeat: `0` (or less) turns repeat off, anything else repeats one.
    #[must_use]
    pub fn from_count(count: i64) -> Self {
        if count <= 0 { Self::Off } else { Self::One }
    }

    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::One => "one",
            Self::All => "all",
        }
    }
}

/// Target position or offset for `mumina-music-bot`'s `!seek` command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeekTarget {
    /// Absolute timestamp in seconds (`!seek 90` or `!seek 1:30`).
    Absolute(u64),
    /// Relative offset in seconds (`!seek +15` or `!seek -10`).
    Relative(i64),
}

impl fmt::Display for SeekTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Absolute(secs) if secs >= 60 => {
                write!(f, "{}:{:02}", secs / 60, secs % 60)
            }
            Self::Absolute(secs) => write!(f, "{secs}"),
            Self::Relative(delta) if delta >= 0 => write!(f, "+{delta}"),
            Self::Relative(delta) => write!(f, "{delta}"),
        }
    }
}

/// One `mumina-music-bot` command. `Display` gives its `!` chat form.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MusicCommand {
    /// `!yplay <query>`: search and play.
    Search(String),
    /// `!url <url>`: a direct media or stream URL.
    Url(String),
    /// `!local <name>`: a file from the music bot's local cache.
    Local(String),
    /// `!play`: resume.
    Resume,
    Pause,
    Stop,
    Skip,
    Clear,
    /// `!volume <0-100>`.
    Volume(u8),
    NowPlaying,
    Queue,
    Repeat(RepeatMode),
    Shuffle,
    /// `!seek <1:30 | +15 | -10>`.
    Seek(SeekTarget),
}

impl MusicCommand {
    /// `!url` for URLs, `!yplay` for anything else.
    #[must_use]
    pub fn play(query: &str) -> Self {
        let query = query.trim();
        if is_url(query) {
            Self::Url(query.to_string())
        } else {
            Self::Search(query.to_string())
        }
    }

    /// Queues a song: the music bot may search or download first, so it can take a while.
    #[must_use]
    pub const fn is_slow(&self) -> bool {
        matches!(self, Self::Search(_) | Self::Url(_) | Self::Local(_))
    }

    /// Asks for information (`!np`, `!queue`) whose answer is meant for the person asking.
    #[must_use]
    pub const fn is_query(&self) -> bool {
        matches!(self, Self::NowPlaying | Self::Queue)
    }

    /// Volume clamped to 0..=100.
    #[must_use]
    pub fn volume(level: i64) -> Self {
        Self::Volume(u8::try_from(level.clamp(0, 100)).unwrap_or(100))
    }

    /// Playback mode by name (`one-shot`, `repeat`, `loop`, `random`, `shuffle`); `None` for
    /// modes the music bot does not support (e.g. `autoplay`).
    #[must_use]
    pub fn mode(name: &str) -> Option<Self> {
        match name.trim().to_lowercase().as_str() {
            "one-shot" | "oneshot" | "one shot" | "off" | "normal" => {
                Some(Self::Repeat(RepeatMode::Off))
            }
            "repeat" | "loop" | "all" => Some(Self::Repeat(RepeatMode::All)),
            "one" | "single" => Some(Self::Repeat(RepeatMode::One)),
            "random" | "shuffle" => Some(Self::Shuffle),
            _ => None,
        }
    }
}

impl fmt::Display for MusicCommand {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Search(q) => write!(f, "!yplay {q}"),
            Self::Url(u) => write!(f, "!url {u}"),
            Self::Local(n) => write!(f, "!local {n}"),
            Self::Resume => f.write_str("!play"),
            Self::Pause => f.write_str("!pause"),
            Self::Stop => f.write_str("!stop"),
            Self::Skip => f.write_str("!skip"),
            Self::Clear => f.write_str("!clear"),
            Self::Volume(v) => write!(f, "!volume {v}"),
            Self::NowPlaying => f.write_str("!np"),
            Self::Queue => f.write_str("!queue"),
            Self::Repeat(mode) => write!(f, "!repeat {}", mode.as_str()),
            Self::Shuffle => f.write_str("!shuffle"),
            Self::Seek(target) => write!(f, "!seek {target}"),
        }
    }
}

/// Whether `text` is a single `http(s)://` URL.
#[must_use]
pub fn is_url(text: &str) -> bool {
    URL.is_match(text.trim())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_commands() {
        assert_eq!(
            MusicCommand::play("toto africa").to_string(),
            "!yplay toto africa"
        );
        assert_eq!(
            MusicCommand::play(" https://example.com/a.mp3 ").to_string(),
            "!url https://example.com/a.mp3"
        );
        assert_eq!(MusicCommand::volume(150).to_string(), "!volume 100");
        assert_eq!(MusicCommand::volume(-3).to_string(), "!volume 0");
        assert_eq!(
            MusicCommand::Repeat(RepeatMode::from_count(0)).to_string(),
            "!repeat off"
        );
        assert_eq!(
            MusicCommand::Repeat(RepeatMode::from_count(3)).to_string(),
            "!repeat one"
        );
        assert_eq!(
            MusicCommand::mode("Loop"),
            Some(MusicCommand::Repeat(RepeatMode::All))
        );
        assert_eq!(MusicCommand::mode("random"), Some(MusicCommand::Shuffle));
        assert_eq!(MusicCommand::mode("autoplay"), None);
        assert!(MusicCommand::play("x").is_slow() && MusicCommand::Local("x".into()).is_slow());
        assert!(!MusicCommand::Skip.is_slow() && !MusicCommand::NowPlaying.is_slow());
        assert!(MusicCommand::Queue.is_query() && !MusicCommand::Pause.is_query());
        assert_eq!(
            MusicCommand::Seek(SeekTarget::Absolute(90)).to_string(),
            "!seek 1:30"
        );
        assert_eq!(
            MusicCommand::Seek(SeekTarget::Absolute(45)).to_string(),
            "!seek 45"
        );
        assert_eq!(
            MusicCommand::Seek(SeekTarget::Relative(15)).to_string(),
            "!seek +15"
        );
        assert_eq!(
            MusicCommand::Seek(SeekTarget::Relative(-10)).to_string(),
            "!seek -10"
        );
    }
}
