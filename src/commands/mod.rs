//! Command routing shared by voice and text: bilingual (EN/FI) triggers, music-request
//! classification (vague mood / genre vs concrete track), reminder parsing and duration
//! wording. Everything here is pure.

pub mod intent;
pub mod router;
pub mod text;
pub mod voice;

use std::sync::LazyLock;

use regex::Regex;

use crate::music::SeekTarget;
use crate::music::track::is_generic_query;
use crate::services::search::contains_phrase;

fn build(pattern: &str) -> Regex {
    Regex::new(pattern).unwrap_or_else(|_| unreachable!("static regex is valid: {pattern}"))
}

/// Voice trigger words (matched as whole words / phrases in the cleaned transcript).
pub mod triggers {
    pub const FORGET: &[&str] = &["forget", "unohda", "tyhjennä muisti", "unohda muisti"];
    pub const VOLUME: &[&str] = &["volume", "äänenvoimakkuus", "volyymi"];
    pub const PLAY_MUSIC: &[&str] = &["music", "musiikkia", "musiikki", "soita musiikkia"];
    pub const PLAY_SPECIFIC: &[&str] = &["play", "queue", "soita", "laita"];
    pub const RECOMMEND: &[&str] = &["recommend", "suosittele", "suosittele musiikkia", "ehdota"];
    pub const SEARCH: &[&str] = &["search", "google", "look up", "hae", "etsi", "googlaa"];
    pub const STOP: &[&str] = &[
        "stop",
        "silence",
        "pysäytä",
        "seis",
        "hiljaa",
        "lopeta",
        "vaienna",
    ];
    pub const PAUSE: &[&str] = &["pause", "tauko", "tauota"];
    pub const RESUME: &[&str] = &["resume", "jatka"];
    pub const SKIP: &[&str] = &["skip", "next", "seuraava", "ohita"];
    pub const PLAY_FILE: &[&str] = &["file", "tiedosto"];
    pub const REPEAT: &[&str] = &["repeat", "toista", "toisto", "toistoa"];
    pub const MODE: &[&str] = &["mode", "tila"];
    pub const REMIND: &[&str] = &["remind", "muistuta"];
    pub const STATUS: &[&str] = &["status", "tilanne"];
    pub const PING: &[&str] = &["ping", "are you there", "oletko siellä", "pingaa"];
    pub const NOW_PLAYING: &[&str] = &[
        "now playing",
        "whats playing",
        "what song is this",
        "mikä biisi tämä on",
        "mikä soi",
    ];
    pub const MORE_LIKE: &[&str] = &[
        "more like this",
        "similar",
        "like this",
        "samanlaista",
        "lisää tällaista",
        "lisaa tallaista",
        "tämän tapaista",
        "taman tapaista",
    ];
    pub const SURPRISE: &[&str] = &[
        "surprise me",
        "surprise",
        "yllätä",
        "yllata",
        "something random",
        "random music",
        "satunnainen musiikki",
    ];
    /// Single-word relative volume (longer natural phrasing goes to the Tier 2 LLM).
    pub const LOUDER: &[&str] = &["louder", "kovemmalle", "kovempaa", "lujempaa"];
    pub const QUIETER: &[&str] = &["quieter", "hiljemmalle", "hiljempaa"];
    pub const SEEK: &[&str] = &[
        "seek",
        "fast forward",
        "rewind",
        "skip forward",
        "skip ahead",
        "skip back",
        "skip backward",
        "jump forward",
        "jump back",
        "jump backward",
        "kelaa",
    ];
}

/// Default step for relative volume changes.
pub const VOLUME_STEP: i32 = 5;

/// Default relative seek step (seconds) when no amount is given ("rewind", "fast forward").
pub const DEFAULT_SEEK_SECONDS: i64 = 15;

const GENERIC_MUSIC_QUERIES: &[&str] = &[
    "music",
    "musik",
    "musiikki",
    "musiikkia",
    "song",
    "songs",
    "tune",
    "tunes",
    "biisi",
    "kappale",
    "jotain",
    "something",
    "anything",
    "whatever",
];

/// Words that make a play request a mood / genre request rather than a concrete track.
const VAGUE_MUSIC_WORDS: &[&str] = &[
    "something",
    "anything",
    "whatever",
    "chill",
    "relaxing",
    "relax",
    "good",
    "nice",
    "great",
    "cool",
    "random",
    "surprise",
    "vibe",
    "vibes",
    "mood",
    "genre",
    "music",
    "song",
    "songs",
    "tune",
    "tunes",
    "jotain",
    "hyvää",
    "hyvaa",
    "rento",
    "rentoa",
    "tunnelma",
    "musiikki",
    "musiikkia",
    "biisi",
    "kappale",
    "satunnainen",
    "satunnaista",
];

/// Single words naming a genre, not a track.
const GENRE_WORDS: &[&str] = &[
    "jazz",
    "rock",
    "pop",
    "techno",
    "lofi",
    "metal",
    "rap",
    "classical",
    "edm",
    "house",
    "ambient",
    "blues",
    "funk",
    "soul",
    "punk",
    "disco",
    "synthwave",
    "country",
    "reggae",
    "iskelmä",
    "iskelma",
    "suomipop",
    "suomirap",
    "hevi",
    "klassinen",
    "hyperpop",
    "glitchpop",
    "digicore",
];

static NON_WORD: LazyLock<Regex> = LazyLock::new(|| build(r"[^\w\s]"));
static WORD: LazyLock<Regex> = LazyLock::new(|| build(r"\w+"));
static BY_WORD: LazyLock<Regex> = LazyLock::new(|| build(r"\bby\b"));
static REMIND_EN_VOICE: LazyLock<Regex> = LazyLock::new(|| {
    build(
        r"(?i)\bremind(?: me)? in (\d+)\s+(second|minute|hour)s?\b(?:\s+(?:(?:about|to)\s+)?(.+))?",
    )
});
static REMIND_FI_VOICE: LazyLock<Regex> = LazyLock::new(|| {
    build(
        r"(?i)\bmuistuta(?: minua)? (\d+)\s+(sekunnin|minuutin|tunnin|sekuntia|minuuttia|tuntia)(?:\s+kuluttua)?(?:\s+(?:(?:asiasta|että|to|about)\s+)?(.+))?",
    )
});
static REMIND_TEXT: LazyLock<Regex> = LazyLock::new(|| {
    build(r"(?i)^(?:in\s+)?(\d+)\s+(second|minute|hour)s?(?:\s+(?:about|to))?\s+(.+)")
});
static RECOMMEND_ARGS: LazyLock<Regex> = LazyLock::new(|| build(r"^(.*?)(?:\s+([2-5]))?\s*$"));
static FIRST_NUMBER: LazyLock<Regex> = LazyLock::new(|| build(r"(\d+)"));
static SEEK_UNIT: LazyLock<Regex> = LazyLock::new(|| {
    build(
        r"(?i)\b(\d+)\s+(second|minute|hour|sekunnin|minuutin|tunnin|sekuntia|minuuttia|tuntia|sekunti|minuutti|tunti)s?\b",
    )
});
static SEEK_MMSS: LazyLock<Regex> = LazyLock::new(|| build(r"\b(\d{1,2})\s+(\d{2})\b"));

/// Lowercase, punctuation-free, whitespace-collapsed transcript.
#[must_use]
pub fn clean_voice_text(text: &str) -> String {
    let space_colons = text.replace(':', " ");
    let stripped = NON_WORD.replace_all(&space_colons, "");
    stripped
        .to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Any trigger present as a whole word / phrase.
#[must_use]
pub fn has_trigger(content: &str, triggers: &[&str]) -> bool {
    triggers.iter().any(|t| contains_phrase(content, t))
}

/// `content` with every trigger phrase removed.
#[must_use]
pub fn strip_triggers(content: &str, triggers: &[&str]) -> String {
    let mut text = content.to_string();
    for t in triggers {
        let pattern = format!(r"(?i)\b{}\b", regex::escape(t));
        if let Ok(re) = Regex::new(&pattern) {
            text = re.replace_all(&text, "").into_owned();
        }
    }
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Text following the first trigger word (`play <query>`), if any.
#[must_use]
pub fn text_after_trigger(content: &str, triggers: &[&str]) -> Option<String> {
    let alternation = triggers
        .iter()
        .map(|t| regex::escape(t))
        .collect::<Vec<_>>()
        .join("|");
    let re = Regex::new(&format!(r"\b(?:{alternation})\b\s+(.+)")).ok()?;
    let rest = re.captures(content)?.get(1)?.as_str().trim().to_string();
    (!rest.is_empty()).then_some(rest)
}

/// The first integer in `content`.
#[must_use]
pub fn first_number(content: &str) -> Option<i64> {
    FIRST_NUMBER
        .captures(content)?
        .get(1)?
        .as_str()
        .parse()
        .ok()
}

/// No musical information at all ("music", "jotain", "surprise me").
#[must_use]
pub fn is_generic_music_query(query: &str) -> bool {
    let q = query.trim().to_lowercase();
    q.is_empty() || GENERIC_MUSIC_QUERIES.contains(&q.as_str()) || is_generic_query(&q)
}

/// A mood / genre request ("something chill", "jazz") rather than a concrete track.
#[must_use]
pub fn is_vague_music_request(query: &str) -> bool {
    let q = query.trim().to_lowercase();
    if is_generic_music_query(&q) {
        return true;
    }
    if WORD
        .find_iter(&q)
        .any(|w| VAGUE_MUSIC_WORDS.contains(&w.as_str()))
    {
        return true;
    }
    if q.contains(" - ") || (BY_WORD.is_match(&q) && q.split_whitespace().count() <= 8) {
        return false;
    }
    GENRE_WORDS.contains(&q.as_str())
}

/// How a play request should be served.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlayRoute {
    /// Ask the DJ (empty description = open / random request).
    Recommend(String),
    /// Queue the query verbatim.
    Direct(String),
}

#[must_use]
pub fn route_play_query(query: &str) -> PlayRoute {
    let q = query.trim();
    if is_generic_music_query(q) {
        PlayRoute::Recommend(String::new())
    } else if is_vague_music_request(q) {
        PlayRoute::Recommend(q.to_string())
    } else {
        PlayRoute::Direct(q.to_string())
    }
}

/// A parsed reminder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reminder {
    pub seconds: u64,
    pub message: String,
}

fn unit_seconds(unit: &str) -> u64 {
    match unit {
        u if u.starts_with("hour") || u.starts_with("tun") => 3600,
        u if u.starts_with("minu") => 60,
        _ => 1,
    }
}

fn reminder_from(caps: &regex::Captures<'_>, default_message: Option<&str>) -> Option<Reminder> {
    let amount: u64 = caps.get(1)?.as_str().parse().ok()?;
    let unit = caps.get(2)?.as_str().to_lowercase();
    let message = caps
        .get(3)
        .map(|m| m.as_str().trim())
        .filter(|s| !s.is_empty())
        .or(default_message)?
        .to_string();
    let seconds = amount.checked_mul(unit_seconds(&unit))?;
    (seconds > 0).then_some(Reminder { seconds, message })
}

/// Spoken reminder: `remind me in 10 minutes [to X]` / `muistuta minua 10 minuutin kuluttua [X]`.
#[must_use]
pub fn parse_voice_reminder(content: &str) -> Option<Reminder> {
    REMIND_EN_VOICE
        .captures(content)
        .and_then(|c| reminder_from(&c, Some("time is up")))
        .or_else(|| {
            REMIND_FI_VOICE
                .captures(content)
                .and_then(|c| reminder_from(&c, Some("aika on täysi")))
        })
}

/// `?remind [in] <n> <second|minute|hour>s [about|to] <message>`.
#[must_use]
pub fn parse_text_reminder(arg: &str) -> Option<Reminder> {
    REMIND_TEXT
        .captures(arg.trim())
        .and_then(|c| reminder_from(&c, None))
}

/// Spoken seek command: `"seek to 1 30"`, `"fast forward 30 seconds"`, `"rewind"`, `"kelaa 10 sekuntia taaksepäin"`.
#[must_use]
pub fn parse_voice_seek(content: &str) -> Option<SeekTarget> {
    if !has_trigger(content, triggers::SEEK) {
        return None;
    }
    let is_backward = has_trigger(
        content,
        &[
            "back",
            "backward",
            "rewind",
            "taaksepäin",
            "taaksepain",
            "taakse",
        ],
    );
    let is_forward = has_trigger(
        content,
        &[
            "forward",
            "ahead",
            "fast forward",
            "eteenpäin",
            "eteenpain",
            "eteen",
        ],
    );

    let mut unit_secs: u64 = 0;
    let mut matched_unit = false;
    for caps in SEEK_UNIT.captures_iter(content) {
        let amount: u64 = caps.get(1)?.as_str().parse().ok()?;
        let unit = caps.get(2)?.as_str().to_lowercase();
        unit_secs = unit_secs.checked_add(amount.checked_mul(unit_seconds(&unit))?)?;
        matched_unit = true;
    }
    let secs = if matched_unit {
        Some(unit_secs)
    } else if let Some(caps) = SEEK_MMSS.captures(content) {
        let mins: u64 = caps.get(1)?.as_str().parse().ok()?;
        let rem: u64 = caps.get(2)?.as_str().parse().ok()?;
        (rem < 60).then_some(mins * 60 + rem)
    } else {
        first_number(content).and_then(|n| u64::try_from(n).ok())
    };

    match (secs, is_backward, is_forward) {
        (Some(s), true, false) => i64::try_from(s).ok().map(|d| SeekTarget::Relative(-d)),
        (Some(s), false, true) => i64::try_from(s).ok().map(SeekTarget::Relative),
        (Some(s), _, _) => Some(SeekTarget::Absolute(s)),
        (None, true, false) => Some(SeekTarget::Relative(-DEFAULT_SEEK_SECONDS)),
        (None, false, true) => Some(SeekTarget::Relative(DEFAULT_SEEK_SECONDS)),
        (None, _, _) => None,
    }
}

/// `?seek <1:30 | +15 | -10>`.
#[must_use]
pub fn parse_seek_arg(arg: &str) -> Option<SeekTarget> {
    let s = arg.trim();
    if s.is_empty() {
        return None;
    }
    if s.starts_with('+') || s.starts_with('-') {
        let delta: i64 = s.parse().ok()?;
        return (delta != 0).then_some(SeekTarget::Relative(delta));
    }
    if s.contains(':') {
        let mut total: u64 = 0;
        let parts: Vec<&str> = s.split(':').collect();
        if !(2..=3).contains(&parts.len()) {
            return None;
        }
        for (i, part) in parts.iter().enumerate() {
            let val: u64 = part.parse().ok()?;
            if i > 0 && val >= 60 {
                return None;
            }
            total = total.checked_mul(60)?.checked_add(val)?;
        }
        return Some(SeekTarget::Absolute(total));
    }
    s.parse::<u64>().ok().map(SeekTarget::Absolute)
}

fn split_duration(seconds: u64) -> (u64, u64, u64) {
    (seconds / 3600, seconds % 3600 / 60, seconds % 60)
}

/// `10 minutes`, `1 hour 30 minutes`, `45 seconds`.
#[must_use]
pub fn format_duration_en(seconds: u64) -> String {
    let (h, m, s) = split_duration(seconds);
    let part = |n: u64, unit: &str| format!("{n} {unit}{}", if n == 1 { "" } else { "s" });
    let parts: Vec<String> = [(h, "hour"), (m, "minute"), (s, "second")]
        .iter()
        .filter(|(n, _)| *n > 0)
        .map(|(n, u)| part(*n, u))
        .collect();
    if parts.is_empty() {
        "0 seconds".into()
    } else {
        parts.join(" ")
    }
}

/// Finnish genitive for "in …" (`10 minuutin`, `1 tunnin ja 30 minuutin`).
#[must_use]
pub fn format_duration_fi(seconds: u64) -> String {
    let (h, m, s) = split_duration(seconds);
    let parts: Vec<String> = [(h, "tunnin"), (m, "minuutin"), (s, "sekunnin")]
        .iter()
        .filter(|(n, _)| *n > 0)
        .map(|(n, u)| format!("{n} {u}"))
        .collect();
    if parts.is_empty() {
        "0 sekunnin".into()
    } else {
        parts.join(" ja ")
    }
}

/// `?recommend <vibe> [2-5]` -> (description, count).
#[must_use]
pub fn parse_recommend_args(arg: &str) -> (String, usize) {
    let text = arg.trim();
    match RECOMMEND_ARGS.captures(text) {
        Some(caps) => {
            let desc = caps.get(1).map_or("", |m| m.as_str()).trim().to_string();
            let count = caps
                .get(2)
                .and_then(|m| m.as_str().parse().ok())
                .unwrap_or(1usize);
            (desc, count.clamp(1, 5))
        }
        None => (text.to_string(), 1),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cleans_and_matches_triggers() {
        assert_eq!(
            clean_voice_text("Obama, play  Toto – Africa!"),
            "obama play toto africa"
        );
        assert!(has_trigger("soita jotain", triggers::PLAY_SPECIFIC));
        assert!(!has_trigger("display", triggers::PLAY_SPECIFIC));
        assert!(has_trigger("oletko siellä", triggers::PING));
        assert_eq!(
            strip_triggers("suosittele jotain rentoa", triggers::RECOMMEND),
            "jotain rentoa"
        );
        assert_eq!(
            text_after_trigger("could you play hotel california", triggers::PLAY_SPECIFIC)
                .as_deref(),
            Some("hotel california")
        );
        assert_eq!(text_after_trigger("play", triggers::PLAY_SPECIFIC), None);
        assert_eq!(first_number("volume 35 please"), Some(35));
    }

    #[test]
    fn routes_play_queries() {
        assert_eq!(
            route_play_query("musiikkia"),
            PlayRoute::Recommend(String::new())
        );
        assert_eq!(
            route_play_query("something chill"),
            PlayRoute::Recommend("something chill".into())
        );
        assert_eq!(
            route_play_query("jazz"),
            PlayRoute::Recommend("jazz".into())
        );
        assert_eq!(
            route_play_query("hotel california"),
            PlayRoute::Direct("hotel california".into())
        );
        assert_eq!(
            route_play_query("africa by toto"),
            PlayRoute::Direct("africa by toto".into())
        );
    }

    #[test]
    fn parses_reminders_and_durations() {
        assert_eq!(
            parse_voice_reminder("remind me in 10 minutes to check the oven"),
            Some(Reminder {
                seconds: 600,
                message: "check the oven".into()
            })
        );
        assert_eq!(
            parse_voice_reminder("muistuta minua 2 tunnin kuluttua asiasta kokous"),
            Some(Reminder {
                seconds: 7200,
                message: "kokous".into()
            })
        );
        assert_eq!(
            parse_voice_reminder("remind me in 20 minutes"),
            Some(Reminder {
                seconds: 1200,
                message: "time is up".into()
            })
        );
        assert_eq!(
            parse_voice_reminder("muistuta minua 20 minuutin kuluttua"),
            Some(Reminder {
                seconds: 1200,
                message: "aika on täysi".into()
            })
        );
        assert_eq!(parse_voice_reminder("remind me later"), None);
        assert_eq!(
            parse_text_reminder("in 1 hour about standup"),
            Some(Reminder {
                seconds: 3600,
                message: "standup".into()
            })
        );
        assert_eq!(format_duration_en(5400), "1 hour 30 minutes");
        assert_eq!(format_duration_en(1), "1 second");
        assert_eq!(format_duration_fi(1800), "30 minuutin");
        assert_eq!(format_duration_fi(3660), "1 tunnin ja 1 minuutin");
        assert_eq!(
            parse_recommend_args("chill vibes 3"),
            ("chill vibes".into(), 3)
        );
        assert_eq!(parse_recommend_args("top 40"), ("top 40".into(), 1));
        assert_eq!(parse_recommend_args(""), (String::new(), 1));
    }
}
