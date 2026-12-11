//! The curated real-song catalog (`data/music_catalog.toml`): tracks with tags, EN/FI query
//! expansions, exploration seeds and DJ variety directives.

use std::collections::HashSet;
use std::path::Path;
use std::sync::LazyLock;

use regex::Regex;
use serde::Deserialize;

use super::track::{
    QUOTES, Track, TrackSource, is_generic_query, normalize_dashes, split_artist_title,
    strip_accents,
};
use crate::error::{ButlerError, Result};

/// Weight of curated tracks tagged `favorite`.
pub const FAVORITE_WEIGHT: f64 = 3.0;

static WORDS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\w+").unwrap_or_else(|_| unreachable!("static regex")));
static ASCII_TOKENS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[a-z0-9]+").unwrap_or_else(|_| unreachable!("static regex")));

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct CatalogTrack {
    pub artist: String,
    pub title: String,
    pub tags: Vec<String>,
}

impl CatalogTrack {
    #[must_use]
    pub fn is_favorite(&self) -> bool {
        self.tags.iter().any(|t| t == "favorite")
    }

    fn to_track(&self) -> Track {
        let mut t = Track::new(&self.artist, &self.title, TrackSource::Curated);
        if self.is_favorite() {
            t.weight = FAVORITE_WEIGHT;
        }
        t
    }
}

/// A (search query, vibe label, tag hint) used for open / random requests.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct Seed {
    pub query: String,
    pub vibe: String,
    pub tag: String,
}

#[derive(Deserialize)]
struct CatalogFile {
    #[serde(default)]
    favorite_seed_tags: Vec<String>,
    #[serde(default)]
    variety_directives: Vec<String>,
    #[serde(default)]
    expansions: toml::Table,
    #[serde(default)]
    seeds: Vec<Seed>,
    #[serde(default)]
    tracks: Vec<CatalogTrack>,
}

#[derive(Debug, Clone)]
pub struct Catalog {
    pub tracks: Vec<CatalogTrack>,
    /// Ordered phrase -> expansion terms.
    pub expansions: Vec<(String, Vec<String>)>,
    pub seeds: Vec<Seed>,
    pub favorite_seed_tags: HashSet<String>,
    pub variety_directives: Vec<String>,
    favorite_artists: HashSet<String>,
}

impl Catalog {
    /// Parse and validate catalog TOML.
    pub fn from_toml_str(text: &str) -> Result<Self> {
        let file: CatalogFile = toml::from_str(text)
            .map_err(|e| ButlerError::FatalConfig(format!("music catalog: {e}")))?;
        let mut expansions = Vec::new();
        for (phrase, value) in file.expansions {
            let terms = value
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(String::from))
                        .collect()
                })
                .unwrap_or_default();
            expansions.push((phrase.to_lowercase(), terms));
        }
        let favorite_artists = file
            .tracks
            .iter()
            .filter(|t| t.is_favorite())
            .map(|t| t.artist.to_lowercase())
            .collect();
        let catalog = Self {
            tracks: file.tracks,
            expansions,
            seeds: file.seeds,
            favorite_seed_tags: file.favorite_seed_tags.into_iter().collect(),
            variety_directives: file.variety_directives,
            favorite_artists,
        };
        catalog.validate()?;
        Ok(catalog)
    }

    /// Read and parse the catalog file.
    pub async fn load(path: &Path) -> Result<Self> {
        let text = tokio::fs::read_to_string(path).await.map_err(|e| {
            ButlerError::FatalConfig(format!("music catalog {}: {e}", path.display()))
        })?;
        Self::from_toml_str(&text)
    }

    fn validate(&self) -> Result<()> {
        let fail = |m: String| Err(ButlerError::FatalConfig(format!("music catalog: {m}")));
        if self.tracks.is_empty() {
            return fail("no tracks".into());
        }
        if self.seeds.is_empty() {
            return fail("no exploration seeds".into());
        }
        let mut seen = HashSet::new();
        for t in &self.tracks {
            if t.artist.trim().is_empty() || t.title.trim().is_empty() || t.tags.is_empty() {
                return fail(format!("incomplete track '{} - {}'", t.artist, t.title));
            }
            if !seen.insert(format!("{} - {}", t.artist, t.title).to_lowercase()) {
                return fail(format!("duplicate track '{} - {}'", t.artist, t.title));
            }
        }
        Ok(())
    }

    #[must_use]
    pub fn is_favorite_artist(&self, artist: &str) -> bool {
        self.favorite_artists.contains(&artist.to_lowercase())
    }

    /// Expand a vibe / genre phrase (EN or FI) into catalog tags and search terms; the
    /// cleaned query itself comes first.
    #[must_use]
    pub fn expand_query_terms(&self, query: &str) -> Vec<String> {
        if is_generic_query(query) {
            return Vec::new();
        }
        let dashed = normalize_dashes(query);
        let cleaned = dashed.trim().trim_matches(QUOTES);
        let low = cleaned.to_lowercase();
        let mut terms: Vec<String> = Vec::new();
        let push = |item: &String, terms: &mut Vec<String>| {
            if !terms.contains(item) {
                terms.push(item.clone());
            }
        };
        for (phrase, expanded) in &self.expansions {
            if phrase.contains(' ') && low.contains(phrase.as_str()) {
                for item in expanded {
                    push(item, &mut terms);
                }
            }
        }
        for word in WORDS.find_iter(&low) {
            if let Some((_, expanded)) = self.expansions.iter().find(|(p, _)| p == word.as_str()) {
                for item in expanded {
                    push(item, &mut terms);
                }
            }
        }
        if !cleaned.is_empty() && !terms.iter().any(|t| t.to_lowercase() == low) {
            terms.insert(0, cleaned.to_string());
        }
        terms
    }

    /// Curated tracks whose tags match `texts`, best matches first (weak incidental overlaps
    /// are cut when a strong match exists).
    #[must_use]
    pub fn score_curated(&self, texts: &[String]) -> Vec<Track> {
        let mut tokens: HashSet<String> = HashSet::new();
        for text in texts {
            let low = strip_accents(&text.to_lowercase());
            tokens.extend(ASCII_TOKENS.find_iter(&low).map(|m| m.as_str().to_string()));
            let whole = low.trim();
            if !whole.is_empty() {
                tokens.insert(whole.to_string());
            }
        }
        if tokens.is_empty() {
            return Vec::new();
        }
        let mut scored: Vec<(usize, Track)> = Vec::new();
        for entry in &self.tracks {
            let tags: HashSet<String> = entry
                .tags
                .iter()
                .filter(|t| t.as_str() != "favorite")
                .map(|t| strip_accents(&t.to_lowercase()))
                .collect();
            let tag_words: HashSet<&str> = tags.iter().flat_map(|t| t.split_whitespace()).collect();
            let overlap = tokens.iter().filter(|t| tags.contains(*t)).count() * 2
                + tokens
                    .iter()
                    .filter(|t| tag_words.contains(t.as_str()))
                    .count();
            if overlap > 0 {
                scored.push((overlap, entry.to_track()));
            }
        }
        // Stable: ties keep catalog order.
        scored.sort_by_key(|s| std::cmp::Reverse(s.0));
        let Some(&(best, _)) = scored.first() else {
            return Vec::new();
        };
        let cutoff = if best >= 3 { (best - 1).max(1) } else { 1 };
        scored
            .into_iter()
            .filter(|(ov, _)| *ov >= cutoff)
            .map(|(_, t)| t)
            .collect()
    }

    /// Curated tracks matching `query` plus its expansions (none for generic queries).
    #[must_use]
    pub fn matches_for(&self, query: &str) -> Vec<Track> {
        if is_generic_query(query) {
            return Vec::new();
        }
        let mut texts = vec![query.to_string()];
        texts.extend(self.expand_query_terms(query));
        self.score_curated(&texts)
    }

    /// Curated tracks for a request: the user's query first, then LLM/seed queries, else the
    /// whole catalog. A non-empty `override_tracks` (`RECOMMENDER_FALLBACK_TRACKS`) replaces it.
    #[must_use]
    pub fn curated_for_query(
        &self,
        query: &str,
        seed_queries: &[String],
        override_tracks: &[String],
    ) -> Vec<Track> {
        if !override_tracks.is_empty() {
            return override_tracks
                .iter()
                .filter_map(|item| {
                    let (artist, title) = split_artist_title(item);
                    (!artist.is_empty() && !title.is_empty())
                        .then(|| Track::new(artist, title, TrackSource::Curated))
                })
                .collect();
        }
        if !query.trim().is_empty() && !is_generic_query(query) {
            let matched = self.matches_for(query);
            if !matched.is_empty() {
                return matched;
            }
        }
        let mut seed_texts = Vec::new();
        for sq in seed_queries.iter().filter(|q| !is_generic_query(q)) {
            seed_texts.push(sq.clone());
            seed_texts.extend(self.expand_query_terms(sq));
        }
        if !seed_texts.is_empty() {
            let matched = self.score_curated(&seed_texts);
            if !matched.is_empty() {
                return matched;
            }
        }
        self.tracks.iter().map(CatalogTrack::to_track).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"
        favorite_seed_tags = ["hyperpop"]
        variety_directives = ["Be varied."]
        [expansions]
        "finnish music" = ["suomipop", "suomirock", "finnish"]
        "rento" = ["chill", "relaxing"]
        [[seeds]]
        query = "chill beats"
        vibe = "Chill"
        tag = "chill"
        [[tracks]]
        artist = "Bonobo"
        title = "Kerala"
        tags = ["chill", "electronic"]
        [[tracks]]
        artist = "Haloo Helsinki!"
        title = "Maailman toisella puolen"
        tags = ["finnish", "suomipop", "pop"]
        [[tracks]]
        artist = "SOPHIE"
        title = "Immaterial"
        tags = ["favorite", "hyperpop", "pop"]
    "#;

    fn catalog() -> Catalog {
        Catalog::from_toml_str(SAMPLE).expect("catalog")
    }

    #[test]
    fn expands_finnish_and_phrases() {
        let c = catalog();
        assert_eq!(c.expand_query_terms("rentoa"), vec!["rentoa"]);
        assert_eq!(
            c.expand_query_terms("jotain rento"),
            vec!["jotain rento", "chill", "relaxing"]
        );
        assert_eq!(
            c.expand_query_terms("Finnish music"),
            vec!["Finnish music", "suomipop", "suomirock", "finnish"]
        );
        assert!(c.expand_query_terms("music").is_empty());
    }

    #[test]
    fn scores_tags_and_falls_back() {
        let c = catalog();
        let m = c.matches_for("rento");
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].artist, "Bonobo");
        let fin = c.curated_for_query("finnish music", &[], &[]);
        assert_eq!(fin[0].artist, "Haloo Helsinki!");
        assert_eq!(c.curated_for_query("something", &[], &[]).len(), 3);
        let seeded = c.curated_for_query("", &["hyperpop".into()], &[]);
        assert_eq!(seeded[0].weight, FAVORITE_WEIGHT);
        let over = c.curated_for_query("jazz", &[], &["A - B".into(), "bad".into()]);
        assert_eq!(over.len(), 1);
        assert!(c.is_favorite_artist("sophie"));
    }

    #[test]
    fn rejects_invalid_catalogs() {
        assert!(Catalog::from_toml_str("tracks = []").is_err());
        let dup = format!(
            "{SAMPLE}\n[[tracks]]\nartist = \"Bonobo\"\ntitle = \"Kerala\"\ntags = [\"x\"]\n"
        );
        assert!(Catalog::from_toml_str(&dup).is_err());
    }
}
