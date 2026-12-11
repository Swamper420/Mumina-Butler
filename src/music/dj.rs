//! The LLM DJ: prompt construction and tolerant parsing of its `[INTENT]` / `[VIBE]` /
//! `[SEARCH_QUERIES]` / `[RECOMMENDATIONS]` reply (pure functions).

use std::sync::LazyLock;

use regex::Regex;

use super::track::{QUOTES, is_generic_query, split_artist_title};
use crate::brain::Transcript;
use crate::services::think::strip_thinking;

fn build(pattern: &str) -> Regex {
    Regex::new(pattern).unwrap_or_else(|_| unreachable!("static regex is valid: {pattern}"))
}

static HEADER: LazyLock<Regex> = LazyLock::new(|| {
    build(
        r"(?i)^\s*\**\s*\[?\s*(intent|vibe|search[_\s]*queries|queries|recommendations)\s*\]?\s*:?\s*\**\s*(.*)$",
    )
});
static BULLET: LazyLock<Regex> = LazyLock::new(|| build(r"^[\s\-*•·–>]+"));
static NUMBERING: LazyLock<Regex> = LazyLock::new(|| build(r"^\d+[.):\-–\s]+"));
static CHECKBOX: LazyLock<Regex> = LazyLock::new(|| build(r"^\[\s*[xX ]\s*\]\s*"));
static COMMENTARY: LazyLock<Regex> =
    LazyLock::new(|| build(r"(?i)^(?:note|revised|final|explanation)\b"));
static TITLE_BY_ARTIST: LazyLock<Regex> =
    LazyLock::new(|| build(r"(?i)^\s*(.+?)\s+by\s+(.+?)\s*$"));
static ITALIC_NOTE: LazyLock<Regex> = LazyLock::new(|| build(r"\s*\*+\([^)]*\)\*+\s*$"));
static MULTI_SPACE: LazyLock<Regex> = LazyLock::new(|| build(r"\s{2,}"));

const LEAKS: &[&str] = &[
    "not sure",
    "maybe not",
    "let me ",
    "wait,",
    "actually,",
    "artist name - song title",
    "song title",
    "search queries",
    "verified real",
    "common finnish",
    "etc.",
];

/// What kind of request the DJ thinks this is.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum DjIntent {
    /// A specific song / artist: recently played tracks may be repeated.
    Specific,
    GenreMood,
    #[default]
    Open,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DjResponse {
    pub intent: DjIntent,
    pub vibe: String,
    pub search_queries: Vec<String>,
    /// `Artist - Title` candidates (unverified!).
    pub recommendations: Vec<String>,
}

/// Normalize one candidate line to `Artist - Title`, or `None` for commentary / junk.
#[must_use]
pub fn clean_recommendation_line(line: &str) -> Option<String> {
    let s = line.trim();
    if s.chars().count() > 95 || s.contains('?') {
        return None;
    }
    let low = s.to_lowercase();
    if LEAKS.iter().any(|leak| low.contains(leak)) {
        return None;
    }
    let s = BULLET.replace(s, "");
    let s = NUMBERING.replace(s.trim(), "");
    let s = CHECKBOX.replace(s.trim(), "");
    let s = ITALIC_NOTE.replace(s.trim(), "");
    let s = s.replace("**", "").replace('*', "");
    let s = s
        .trim()
        .trim_matches(|c| c == ' ' || c == '`' || QUOTES.contains(&c))
        .trim()
        .replace(['–', '—', '−'], "-");
    if s.chars().count() < 3 {
        return None;
    }
    let s = if s.contains(" - ") {
        s
    } else {
        let caps = TITLE_BY_ARTIST.captures(&s)?;
        let title = caps.get(1)?.as_str().trim();
        let artist = caps.get(2)?.as_str().trim();
        if title.chars().count() < 2 || artist.chars().count() < 2 {
            return None;
        }
        format!("{artist} - {title}")
    };
    let s = MULTI_SPACE.replace_all(&s, " ").trim().to_string();
    let (artist, title) = s.split_once(" - ")?;
    let artist = artist
        .trim()
        .trim_matches(|c| c == ' ' || QUOTES.contains(&c));
    let title = title
        .trim()
        .trim_matches(|c| c == ' ' || QUOTES.contains(&c));
    let (a, t) = (artist.chars().count(), title.chars().count());
    if !(2..=50).contains(&a) || !(2..=65).contains(&t) || title.contains(" - ") {
        return None;
    }
    Some(format!("{artist} - {title}"))
}

fn strip_list_marker(line: &str) -> String {
    let s = BULLET.replace(line.trim(), "");
    let s = NUMBERING.replace(s.trim(), "");
    s.trim()
        .trim_matches(|c| c == ' ' || c == '`' || QUOTES.contains(&c))
        .trim()
        .to_string()
}

/// Parse the DJ reply. Headers are matched loosely (`[intent]`, `Intent:`, `**VIBE**`), list
/// markers stripped, `Title by Artist` flipped; without a recommendations section every line
/// that looks like a track counts.
#[must_use]
pub fn parse_dj_response(output: &str) -> DjResponse {
    let mut response = DjResponse::default();
    let text = strip_thinking(output).replace("```", "");
    let text = text.trim();
    if text.is_empty() {
        return response;
    }
    #[derive(PartialEq)]
    enum Section {
        None,
        Intent,
        Vibe,
        Queries,
        Recs,
    }
    let mut section = Section::None;
    let (mut intent, mut vibe, mut queries, mut recs) = (vec![], vec![], vec![], vec![]);
    for line in text.lines() {
        if let Some(caps) = HEADER.captures(line.trim()) {
            let header = caps.get(1).map_or("", |m| m.as_str()).to_lowercase();
            section = if header.contains("quer") {
                Section::Queries
            } else if header == "intent" {
                Section::Intent
            } else if header == "vibe" {
                Section::Vibe
            } else {
                Section::Recs
            };
            let inline = caps.get(2).map_or("", |m| m.as_str()).trim().to_string();
            if !inline.is_empty() {
                match section {
                    Section::Intent => intent.push(inline),
                    Section::Vibe => vibe.push(inline),
                    Section::Queries => queries.push(inline),
                    Section::Recs => recs.push(inline),
                    Section::None => {}
                }
            }
            continue;
        }
        match section {
            Section::Intent => intent.push(line.trim().to_string()),
            Section::Vibe => vibe.push(line.trim().to_string()),
            Section::Queries => queries.push(line.to_string()),
            Section::Recs => {
                if !recs.is_empty() && COMMENTARY.is_match(line.trim()) {
                    break;
                }
                recs.push(line.to_string());
            }
            Section::None => {}
        }
    }

    let raw_intent = intent.join(" ").to_uppercase();
    let first_word = raw_intent
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .find(|w| !w.is_empty())
        .unwrap_or_default();
    response.intent = match first_word {
        "SPECIFIC" | "EXACT" => DjIntent::Specific,
        "GENRE_MOOD" | "GENRE" | "MOOD" | "VIBE" => DjIntent::GenreMood,
        "OPEN" | "RANDOM" => DjIntent::Open,
        _ if ["GENRE_MOOD", "GENRE", "MOOD", "VIBE"]
            .iter()
            .any(|k| raw_intent.contains(k)) =>
        {
            DjIntent::GenreMood
        }
        _ if ["SPECIFIC", "EXACT", "REQUEST"]
            .iter()
            .any(|k| raw_intent.contains(k)) =>
        {
            DjIntent::Specific
        }
        _ => DjIntent::Open,
    };

    let mut vibe_text = vibe
        .iter()
        .filter(|v| !v.is_empty())
        .cloned()
        .collect::<Vec<_>>()
        .join(" ")
        .trim()
        .trim_matches(QUOTES)
        .to_string();
    if vibe_text.chars().count() > 200 {
        let cut: String = vibe_text.chars().take(200).collect();
        vibe_text = cut
            .rsplit_once(' ')
            .map_or(cut.clone(), |(a, _)| a.to_string());
    }
    response.vibe = vibe_text;

    for line in &queries {
        let q = strip_list_marker(line);
        if q.chars().count() >= 2
            && !response
                .search_queries
                .iter()
                .any(|x| x.eq_ignore_ascii_case(&q))
        {
            response.search_queries.push(q);
        }
    }
    response.search_queries.truncate(4);

    let mut candidates: Vec<String> = recs
        .iter()
        .filter_map(|l| clean_recommendation_line(l))
        .collect();
    if candidates.is_empty() {
        candidates = text
            .lines()
            .filter(|l| !HEADER.is_match(l.trim()))
            .filter_map(clean_recommendation_line)
            .collect();
    }
    for c in candidates {
        if !response
            .recommendations
            .iter()
            .any(|r| r.eq_ignore_ascii_case(&c))
        {
            response.recommendations.push(c);
        }
    }
    response
}

/// `Artist - Title` when the user named a concrete track (not a sentence or a mood).
#[must_use]
pub fn extract_explicit_track(description: &str) -> Option<String> {
    let s = description.trim().trim_matches(QUOTES);
    if s.is_empty() || is_generic_query(s) {
        return None;
    }
    let (artist, title) = split_artist_title(s);
    (artist.chars().count() >= 2
        && title.chars().count() >= 2
        && s.split_whitespace().count() <= 12)
        .then(|| format!("{artist} - {title}"))
}

/// Recent voice chat as one short line for the DJ prompt.
#[must_use]
pub fn describe_chat_context(transcripts: &[Transcript]) -> String {
    let start = transcripts.len().saturating_sub(8);
    let parts: Vec<String> = transcripts[start..]
        .iter()
        .map(|t| {
            format!(
                "{}: {}",
                t.user,
                t.text.chars().take(120).collect::<String>()
            )
        })
        .collect();
    if parts.is_empty() {
        return "No recent messages.".into();
    }
    parts.join(" | ").chars().take(800).collect()
}

/// `(system, user)` prompts for the DJ.
#[must_use]
pub fn build_dj_prompt(
    description: &str,
    context: &str,
    num_candidates: usize,
    variety_note: &str,
    recent_history: &[String],
) -> (String, String) {
    let system = format!(
        "You are an expert music DJ and recommendation engine for a voice-chat butler.\n\
         Analyze the recent room chat context and the user's request.\n\
         Give 2-3 short catalog search queries AND {num_candidates} different, real, released \
         songs in 'Artist - Title' form.\n\
         CRITICAL: Only output real songs that actually exist. Never invent or guess titles.\n\
         Variety guidance: {variety_note}\n\
         Reply STRICTLY in the plain-text format below. No markdown, no bold, no quotes, no \
         emojis, no explanations, no parenthetical notes, and no preamble:\n\n\
         [INTENT]\n\
         <one word only: SPECIFIC (exact song/artist), GENRE_MOOD (genre/mood/vibe), or OPEN (random)>\n\n\
         [SEARCH_QUERIES]\n\
         1. <short 2-4 word genre/mood/era query>\n\
         2. <another distinct 2-4 word query>\n\n\
         [RECOMMENDATIONS]\n\
         1. Artist - Title\n\
         2. Artist - Title\n\
         3. Artist - Title\n"
    );
    let avoid = if recent_history.is_empty() {
        String::new()
    } else {
        format!(
            "\nRecently played (DO NOT repeat these tracks or their artists): {}\n",
            recent_history
                .iter()
                .take(10)
                .cloned()
                .collect::<Vec<_>>()
                .join(", ")
        )
    };
    let request = if description.trim().is_empty() {
        "Recommend a good song for the room"
    } else {
        description
    };
    let user = format!(
        "Recent chat context: {context}\nUser request: {request}{avoid}\n\
         Create fresh, real-song recommendations."
    );
    (system, user)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cleans_candidate_lines() {
        assert_eq!(
            clean_recommendation_line("1. Toto – Africa"),
            Some("Toto - Africa".into())
        );
        assert_eq!(
            clean_recommendation_line("- **Queen - Bohemian Rhapsody**"),
            Some("Queen - Bohemian Rhapsody".into())
        );
        assert_eq!(
            clean_recommendation_line("\"Hotel California\" by Eagles"),
            Some("Eagles - Hotel California".into())
        );
        assert_eq!(
            clean_recommendation_line("[x] Daft Punk - One More Time"),
            Some("Daft Punk - One More Time".into())
        );
        assert_eq!(
            clean_recommendation_line("2. **The Midnight – \"Sunset\"** *(chill synthwave vibe)*"),
            Some("The Midnight - Sunset".into())
        );
        assert_eq!(clean_recommendation_line("Is this real? - maybe"), None);
        assert_eq!(clean_recommendation_line("Artist Name - Song Title"), None);
        assert_eq!(clean_recommendation_line("just some words"), None);
        assert_eq!(clean_recommendation_line("A - B - C"), None);
    }

    #[test]
    fn parses_structured_reply() {
        let reply = "<think>hmm</think>\n**[INTENT]**\nGENRE_MOOD\n[VIBE]: \"Late night drive\"\n\
                     [SEARCH_QUERIES]\n1. synthwave night\n2. Synthwave Night\n3. retro drive\n\
                     [RECOMMENDATIONS]\n1. Kavinsky - Nightcall\n2. College – A Real Hero\n\
                     3. Kavinsky - Nightcall\nNote: these are great\n4. Never - Parsed";
        let r = parse_dj_response(reply);
        assert_eq!(r.intent, DjIntent::GenreMood);
        assert_eq!(r.vibe, "Late night drive");
        assert_eq!(r.search_queries, vec!["synthwave night", "retro drive"]);
        assert_eq!(
            r.recommendations,
            vec!["Kavinsky - Nightcall", "College - A Real Hero"]
        );
    }

    #[test]
    fn falls_back_to_any_track_lines() {
        let r = parse_dj_response("Sure! Here you go:\nToto - Africa\nSPECIFIC");
        assert_eq!(r.recommendations, vec!["Toto - Africa"]);
        assert_eq!(r.intent, DjIntent::Open);
        let r = parse_dj_response("Intent: SPECIFIC request\nRecommendations: Toto - Africa");
        assert_eq!(r.intent, DjIntent::Specific);
        assert_eq!(r.recommendations, vec!["Toto - Africa"]);
        let r = parse_dj_response(
            "[INTENT]\nGENRE_MOOD — User explicitly requested synthwave\n[RECOMMENDATIONS]\n1. Kavinsky - Nightcall",
        );
        assert_eq!(r.intent, DjIntent::GenreMood);
        assert_eq!(r.recommendations, vec!["Kavinsky - Nightcall"]);
        assert_eq!(parse_dj_response(""), DjResponse::default());
    }

    #[test]
    fn explicit_tracks_and_prompts() {
        assert_eq!(
            extract_explicit_track("toto - africa"),
            Some("toto - africa".into())
        );
        assert_eq!(
            extract_explicit_track("africa by toto"),
            Some("toto - africa".into())
        );
        assert_eq!(extract_explicit_track("something chill"), None);
        assert_eq!(extract_explicit_track("music"), None);
        let (sys, user) = build_dj_prompt(
            "",
            "No recent messages.",
            7,
            "Be varied.",
            &["A - B".into()],
        );
        assert!(sys.contains("AND 7 different") && sys.contains("Be varied."));
        assert!(user.contains("Recommend a good song for the room"));
        assert!(user.contains("DO NOT repeat these tracks or their artists): A - B"));
    }
}
