//! Track representation plus the pure text helpers behind verification and dedup:
//! normalization, `Artist - Title` splitting, generic-query and junk detection, strict scoring.

use std::collections::HashSet;
use std::sync::LazyLock;

use regex::Regex;
use unicode_normalization::UnicodeNormalization;
use unicode_normalization::char::is_combining_mark;

/// Where a track came from (affects selection weighting).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TrackSource {
    Itunes,
    Deezer,
    /// An LLM suggestion that verified against a live catalog.
    VerifiedLlm,
    Curated,
}

/// A real music track.
#[derive(Debug, Clone, PartialEq)]
pub struct Track {
    pub artist: String,
    pub title: String,
    pub source: TrackSource,
    pub genre: String,
    /// Deezer rank (0 when unknown).
    pub popularity: u64,
    pub duration_sec: u32,
    pub weight: f64,
}

impl Track {
    #[must_use]
    pub fn new(artist: impl Into<String>, title: impl Into<String>, source: TrackSource) -> Self {
        Self {
            artist: artist.into(),
            title: title.into(),
            source,
            genre: String::new(),
            popularity: 0,
            duration_sec: 0,
            weight: 1.0,
        }
    }

    /// `Artist - Title`.
    #[must_use]
    pub fn canonical(&self) -> String {
        format!("{} - {}", self.artist, self.title)
    }
}

fn build(pattern: &str) -> Regex {
    Regex::new(pattern).unwrap_or_else(|_| unreachable!("static regex is valid: {pattern}"))
}

static SQUARE_BRACKETS: LazyLock<Regex> = LazyLock::new(|| build(r"\[.*?\]"));
static NOISE_PARENS: LazyLock<Regex> = LazyLock::new(|| {
    build(
        r"(?i)\((?:[^)]*(?:remaster|remix|live|deluxe|version|edition|feat|ft|audio|video|edit|mix|official|lyric|visualizer|extended|radio|single|album|bonus|explicit|acoustic|instrumental|karaoke|mono|stereo|anniversary)[^)]*)\)",
    )
});
static TRAILING_REMASTER: LazyLock<Regex> = LazyLock::new(|| {
    build(
        r"(?i)\s*[-–—]\s*(?:\d{4}\s+)?(?:remaster(?:ed)?|radio edit|single version|album version|original mix|mono|stereo|deluxe).*$",
    )
});
static FEAT_CLAUSE: LazyLock<Regex> =
    LazyLock::new(|| build(r"(?i)\b(?:featuring|feat|ft)\.?\s+[^\s\-,;]+(?:\s+[^\s\-,;&]+){0,3}"));
static NON_ALPHANUM: LazyLock<Regex> = LazyLock::new(|| build(r"[^a-z0-9\s]"));
static DASHES: LazyLock<Regex> = LazyLock::new(|| build(r"[–—−]"));
static TITLE_BY_ARTIST: LazyLock<Regex> =
    LazyLock::new(|| build(r"(?i)^\s*(.+?)\s+by\s+(.+?)\s*$"));
static MULTI_SPACE: LazyLock<Regex> = LazyLock::new(|| build(r"\s{2,}"));

/// Quote characters trimmed from user / LLM track strings.
pub const QUOTES: &[char] = &['"', '\'', '“', '”', '‘', '’'];

/// Queries that carry no musical information on their own.
const GENERIC_TERMS: &[&str] = &[
    "random music",
    "music",
    "song",
    "songs",
    "tune",
    "tunes",
    "satunnainen musiikki",
    "musiikki",
    "musiikkia",
    "biisi",
    "kappale",
    "jotain",
    "jotain hyvää",
    "jotain hyvaa",
    "something",
    "anything",
    "whatever",
    "surprise me",
    "yllätä minut",
    "yllata minut",
    "yllätä",
    "yllata",
    "recommend",
    "recommend a song",
    "recommend music",
    "recommend a good song",
    "recommend a good song for the room",
    "play music",
    "good music",
];

/// Substrings marking karaoke / tribute / spam uploads instead of real originals.
const JUNK_MARKERS: &[&str] = &[
    "karaoke",
    "backing track",
    "in the style of",
    "made famous by",
    "originally performed by",
    "tribute to",
    "tribute band",
    "ringtone",
    "lullaby rendition",
    "lullaby version",
    "rockabye baby",
    "music box version",
    "8-bit",
    "8 bit",
    "chiptune",
    "sped up",
    "slowed + reverb",
    "slowed and reverb",
    "nightcore",
    "track commentary",
    "audio commentary",
    "interview",
    "sound effect",
    "workout mix",
    "megamix",
    "non-stop mix",
    "instrumental tribute",
];

static GENERIC_NORMALIZED: LazyLock<HashSet<String>> =
    LazyLock::new(|| GENERIC_TERMS.iter().map(|t| normalize_track(t)).collect());

/// Fold diacritics (`ä` -> `a`) for matching.
#[must_use]
pub fn strip_accents(text: &str) -> String {
    text.nfkd().filter(|c| !is_combining_mark(*c)).collect()
}

/// Replace en/em/minus dashes with `-`.
#[must_use]
pub fn normalize_dashes(text: &str) -> String {
    DASHES.replace_all(text, "-").into_owned()
}

/// Case-, accent-, punctuation- and noise-insensitive key (`(Remastered)`, `feat. X`, ...).
#[must_use]
pub fn normalize_track(name: &str) -> String {
    let text = normalize_dashes(name).to_lowercase();
    let text = SQUARE_BRACKETS.replace_all(text.trim(), "");
    let text = NOISE_PARENS.replace_all(&text, "");
    let text = TRAILING_REMASTER.replace_all(&text, "");
    let text = FEAT_CLAUSE.replace_all(&text, "");
    let text = strip_accents(&text);
    let text = NON_ALPHANUM.replace_all(&text, " ");
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Remove remaster / deluxe noise from a catalog title for display.
#[must_use]
pub fn clean_display_title(title: &str) -> String {
    let cleaned = SQUARE_BRACKETS.replace_all(title, "");
    let cleaned = NOISE_PARENS.replace_all(cleaned.trim(), "");
    let cleaned = TRAILING_REMASTER.replace_all(cleaned.trim(), "");
    let cleaned = MULTI_SPACE
        .replace_all(cleaned.trim(), " ")
        .trim()
        .to_string();
    if cleaned.chars().count() >= 2 {
        cleaned
    } else {
        title.trim().to_string()
    }
}

/// Split `Artist - Title` (any dash) or `Title by Artist`; otherwise `("", text)`.
#[must_use]
pub fn split_artist_title(text: &str) -> (String, String) {
    let cleaned = normalize_dashes(text);
    let cleaned = cleaned.trim().trim_matches(QUOTES);
    if let Some((artist, title)) = cleaned.split_once(" - ") {
        return (artist.trim().to_string(), title.trim().to_string());
    }
    if let Some(caps) = TITLE_BY_ARTIST.captures(cleaned) {
        let title = caps.get(1).map_or("", |m| m.as_str()).trim();
        let artist = caps.get(2).map_or("", |m| m.as_str()).trim();
        return (artist.to_string(), title.to_string());
    }
    (String::new(), cleaned.trim().to_string())
}

/// Clean a user/LLM track string for lookups: dashes, quotes, whitespace.
#[must_use]
pub fn clean_track_query(text: &str) -> String {
    let dashed = normalize_dashes(text);
    let trimmed = dashed.trim().trim_matches(QUOTES);
    trimmed.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// True when `query` carries no musical information ("music", "something", "yllätä minut").
#[must_use]
pub fn is_generic_query(query: &str) -> bool {
    let norm = normalize_track(query);
    norm.is_empty() || GENERIC_NORMALIZED.contains(&norm)
}

/// True for karaoke / tribute / ringtone uploads and implausible durations.
#[must_use]
pub fn is_junk_track(artist: &str, title: &str, duration_sec: u32, query_hint: &str) -> bool {
    let combined = format!("{artist} {title}").to_lowercase();
    let hint = query_hint.to_lowercase();
    if JUNK_MARKERS
        .iter()
        .any(|m| combined.contains(m) && !hint.contains(m))
    {
        return true;
    }
    if duration_sec > 0 {
        if duration_sec < 45 {
            return true;
        }
        if duration_sec > 900 && !hint.contains("classical") && !hint.contains("ambient") {
            return true;
        }
    }
    false
}

fn tokens(text: &str) -> HashSet<&str> {
    text.split_whitespace().collect()
}

fn overlap(query: &HashSet<&str>, candidate: &HashSet<&str>) -> f64 {
    if query.is_empty() || candidate.is_empty() {
        return 0.0;
    }
    query.intersection(candidate).count() as f64 / query.len() as f64
}

/// Strict query-vs-candidate match score; `0.0` means "not this song" (so a hallucinated title
/// never matches another song by the same artist).
#[must_use]
pub fn strict_match_score(query: &str, artist: &str, title: &str) -> f64 {
    let (q_artist, q_title) = split_artist_title(query);
    let cand_artist = normalize_track(artist);
    let cand_title = normalize_track(title);
    if cand_artist.is_empty() || cand_title.is_empty() {
        return 0.0;
    }
    let artist_tokens = tokens(&cand_artist);
    let title_tokens = tokens(&cand_title);

    if !q_artist.is_empty() && !q_title.is_empty() {
        let qa = normalize_track(&q_artist);
        let qt = normalize_track(&q_title);
        let qa_tokens = tokens(&qa);
        let qt_tokens = tokens(&qt);
        if qa_tokens.is_empty() || qt_tokens.is_empty() {
            return 0.0;
        }
        let artist_ov = overlap(&qa_tokens, &artist_tokens);
        let title_ov = overlap(&qt_tokens, &title_tokens);
        let artist_ok = artist_ov >= 0.6 || cand_artist.contains(&qa) || qa.contains(&cand_artist);
        let title_ok = title_ov >= 0.6 || cand_title.contains(&qt) || qt.contains(&cand_title);
        if !(artist_ok && title_ok) {
            return 0.0;
        }
        let mut score = artist_ov + title_ov;
        if qa == cand_artist {
            score += 0.5;
        }
        if qt == cand_title {
            score += 0.5;
        }
        return score;
    }

    let q = normalize_track(query);
    let q_tokens = tokens(&q);
    if q_tokens.is_empty() {
        return 0.0;
    }
    let all_tokens: HashSet<&str> = artist_tokens.union(&title_tokens).copied().collect();
    let all_ov = overlap(&q_tokens, &all_tokens);
    let title_ov = overlap(&q_tokens, &title_tokens);
    if all_ov < 0.75 || title_ov < 0.4 {
        return 0.0;
    }
    let mut score = all_ov + 0.5 * title_ov;
    if q == cand_title || q == format!("{cand_artist} {cand_title}") {
        score += 0.5;
    }
    score
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_noise_accents_and_dashes() {
        assert_eq!(
            normalize_track("Queen – Bohemian Rhapsody (Remastered 2011)"),
            "queen bohemian rhapsody"
        );
        assert_eq!(
            normalize_track("Käärijä - Cha Cha Cha [Official]"),
            "kaarija cha cha cha"
        );
        assert_eq!(
            normalize_track("Daft Punk - One More Time - Radio Edit"),
            "daft punk one more time"
        );
        assert_eq!(normalize_track("A - Song feat. Someone Else"), "a song");
        assert_eq!(clean_display_title("Song (2011 Remaster)"), "Song");
        assert_eq!(clean_display_title("[x]"), "[x]");
    }

    #[test]
    fn splits_artist_and_title() {
        assert_eq!(
            split_artist_title("Toto – Africa"),
            ("Toto".into(), "Africa".into())
        );
        assert_eq!(
            split_artist_title("\"Hotel California by Eagles\""),
            ("Eagles".into(), "Hotel California".into())
        );
        assert_eq!(
            split_artist_title("just words"),
            (String::new(), "just words".into())
        );
    }

    #[test]
    fn detects_generic_and_junk() {
        assert!(is_generic_query("Music!"));
        assert!(is_generic_query("yllätä minut"));
        assert!(is_generic_query(""));
        assert!(!is_generic_query("jazz"));
        assert!(is_junk_track("Karaoke Kings", "Africa", 200, "toto africa"));
        assert!(!is_junk_track(
            "Karaoke Kings",
            "Africa",
            200,
            "karaoke africa"
        ));
        assert!(is_junk_track("Toto", "Africa", 30, ""));
        assert!(is_junk_track("Toto", "Africa", 1000, "rock"));
        assert!(!is_junk_track("Eno", "Long", 1000, "ambient"));
    }

    #[test]
    fn strict_scoring_rejects_wrong_titles() {
        assert!(strict_match_score("Toto - Africa", "TOTO", "Africa (Remastered)") > 2.0);
        assert_eq!(
            strict_match_score("Toto - Made Up Song", "Toto", "Africa"),
            0.0
        );
        assert_eq!(strict_match_score("Other - Africa", "Toto", "Africa"), 0.0);
        assert!(strict_match_score("hotel california", "Eagles", "Hotel California") > 1.5);
        assert_eq!(
            strict_match_score("eagles", "Eagles", "Hotel California"),
            0.0
        );
    }

    #[test]
    fn cleans_track_queries() {
        assert_eq!(clean_track_query("  \"Toto  —  Africa\" "), "Toto - Africa");
    }
}
