//! The DJ recommendation pipeline: explicit-track fast path, direct catalog path, and the LLM
//! DJ path whose candidates are strictly verified (hallucinations dropped) and blended with
//! live discovery and curated real songs before diversity-aware selection.

use std::sync::{Arc, LazyLock, Mutex};

use futures::future::join_all;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use regex::Regex;
use tracing::{info, warn};

use super::catalog::{Catalog, Seed};
use super::discovery::TrackDiscovery;
use super::dj::{
    DjIntent, build_dj_prompt, describe_chat_context, extract_explicit_track, parse_dj_response,
};
use super::history::HistoryStore;
use super::select::{SelectOptions, dedupe_tracks, select_tracks};
use super::track::{
    QUOTES, Track, TrackSource, is_generic_query, normalize_dashes, split_artist_title,
};
use super::verifier::TrackVerifier;
use crate::brain::Transcript;
use crate::config::{RecommenderConfig, ThinkSetting};
use crate::services::llm::{ChatMessage, ChatRequest, LlmClient};
use crate::util::{collapse_whitespace, lock};

/// At most this many LLM candidates are verified per request.
const MAX_VERIFIED_CANDIDATES: usize = 5;

static SIMILAR_PREFIX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)^(?:more\s+like|similar\s+to|songs?\s+like|tracks?\s+like|like|samanlaista\s+kuin|lisää\s+tämän\s+tapaista\s+kuin)\s+(.+)$",
    )
    .unwrap_or_else(|_| unreachable!("static regex is valid"))
});

/// Picked tracks (canonical `Artist - Title`, all verified real songs) and a vibe line.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Recommendation {
    pub tracks: Vec<String>,
    pub vibe: String,
}

/// Collaborators of the recommender (all behind traits for offline tests).
pub struct RecommenderDeps {
    pub catalog: Arc<Catalog>,
    pub verifier: Arc<dyn TrackVerifier>,
    pub discovery: Arc<dyn TrackDiscovery>,
    pub history: Arc<dyn HistoryStore>,
    /// `None` runs catalog-only.
    pub llm: Option<Arc<dyn LlmClient>>,
}

pub struct Recommender {
    deps: RecommenderDeps,
    config: RecommenderConfig,
    rng: Mutex<StdRng>,
    recent_seeds: Mutex<Vec<usize>>,
}

impl Recommender {
    #[must_use]
    pub fn new(deps: RecommenderDeps, config: RecommenderConfig) -> Self {
        Self::with_rng(deps, config, StdRng::from_entropy())
    }

    /// Deterministic randomness for tests.
    #[must_use]
    pub fn with_rng(deps: RecommenderDeps, config: RecommenderConfig, rng: StdRng) -> Self {
        Self {
            deps,
            config,
            rng: Mutex::new(rng),
            recent_seeds: Mutex::new(Vec::new()),
        }
    }

    #[must_use]
    pub fn history(&self) -> &Arc<dyn HistoryStore> {
        &self.deps.history
    }

    #[must_use]
    pub fn catalog(&self) -> &Catalog {
        &self.deps.catalog
    }

    /// Canonical verified `Artist - Title` for a concrete query; never echoes unverified text.
    pub async fn resolve_track(&self, query: &str) -> Option<String> {
        if is_generic_query(query) {
            return None;
        }
        let cleaned = collapse_whitespace(normalize_dashes(query).trim().trim_matches(QUOTES));
        if cleaned.is_empty() {
            return None;
        }
        self.deps.verifier.verify(&cleaned).await
    }

    /// True when `query` maps directly onto the curated catalog or similar-artist discovery.
    #[must_use]
    pub fn has_direct_catalog_match(&self, query: &str) -> bool {
        let q = query.trim();
        if q.is_empty() {
            return false;
        }
        if SIMILAR_PREFIX.is_match(q) {
            return true;
        }
        !is_generic_query(q) && !self.deps.catalog.matches_for(q).is_empty()
    }

    /// Recommend up to `count` (1..=5) verified real tracks for a free-form request.
    pub async fn recommend_songs(
        &self,
        description: &str,
        chat_context: &[Transcript],
        count: usize,
    ) -> Recommendation {
        let count = count.clamp(1, 5);
        let desc = description.trim().trim_matches(QUOTES).trim().to_string();

        if let Some(explicit) = extract_explicit_track(&desc)
            && let Some(verified) = self.resolve_track(&explicit).await
        {
            self.deps.history.add(&verified).await;
            return Recommendation {
                vibe: format!("Requested track: {verified}"),
                tracks: vec![verified],
            };
        }

        let generic = desc.is_empty() || is_generic_query(&desc);
        let llm = match &self.deps.llm {
            Some(llm)
                if !(generic && chat_context.is_empty())
                    && !self.has_direct_catalog_match(&desc) =>
            {
                llm
            }
            _ => {
                let mut rec = self.recommend(&desc, count, &[], &[], false).await;
                if rec.vibe.is_empty() {
                    rec.vibe = if generic {
                        "Fresh catalog mix".into()
                    } else {
                        format!("Picked for '{desc}'")
                    };
                }
                return rec;
            }
        };

        let num_candidates = self.config.num_candidates.max(count + 3);
        let variety = {
            let mut rng = lock(&self.rng);
            self.deps
                .catalog
                .variety_directives
                .choose(&mut *rng)
                .cloned()
                .unwrap_or_else(|| "Be varied.".into())
        };
        let (system, user) = build_dj_prompt(
            &desc,
            &describe_chat_context(chat_context),
            num_candidates,
            &variety,
            &self.deps.history.recent(10),
        );
        let mut request =
            ChatRequest::new(vec![ChatMessage::system(system), ChatMessage::user(user)]);
        request.max_tokens = Some(self.config.llm_tokens);
        request.temperature = Some(self.config.llm_temperature);
        request.think = Some(ThinkSetting::Disabled);
        match llm.chat(request).await {
            Ok(output) => {
                let dj = parse_dj_response(&output);
                info!(intent = ?dj.intent, vibe = %dj.vibe, queries = ?dj.search_queries,
                      candidates = ?dj.recommendations, "music DJ suggestions");
                let mut rec = self
                    .recommend(
                        &desc,
                        count,
                        &dj.recommendations,
                        &dj.search_queries,
                        dj.intent == DjIntent::Specific,
                    )
                    .await;
                if !dj.vibe.is_empty() {
                    rec.vibe = dj.vibe;
                } else if rec.vibe.is_empty() {
                    rec.vibe = "Picked for the vibe".into();
                }
                rec
            }
            Err(err) => {
                warn!(%err, "music DJ unavailable; falling back to catalog discovery");
                let mut rec = self.recommend(&desc, count, &[], &[], false).await;
                if rec.vibe.is_empty() {
                    rec.vibe = "Fresh catalog mix".into();
                }
                rec
            }
        }
    }

    /// Catalog-first pipeline: verify LLM candidates, discover live, top up with curated songs,
    /// select with track + artist cooldowns and record the picks.
    pub async fn recommend(
        &self,
        query: &str,
        count: usize,
        llm_candidates: &[String],
        search_queries: &[String],
        allow_history_override: bool,
    ) -> Recommendation {
        let count = count.max(1);
        let mut pool = self.verify_candidates(llm_candidates).await;
        let mut vibe = String::new();
        if !allow_history_override || pool.len() < count {
            let (found, hint) = self
                .discover_tracks(query, search_queries, (count * 8).max(25))
                .await;
            pool.extend(found);
            vibe = hint;
        }
        let fresh = dedupe_tracks(pool.clone())
            .iter()
            .filter(|t| {
                let c = t.canonical();
                !self.deps.history.contains(&c) && !self.deps.history.is_disliked(&c)
            })
            .count();
        if fresh < count.max(3) {
            pool.extend(self.deps.catalog.curated_for_query(
                query,
                search_queries,
                &self.config.fallback_tracks,
            ));
        }
        let options = SelectOptions {
            count,
            allow_history_override,
            shuffle: self.config.shuffle,
            artist_cooldown: self.config.artist_cooldown,
        };
        let selected = {
            let mut rng = lock(&self.rng);
            select_tracks(
                pool,
                options,
                self.deps.history.as_ref(),
                &self.deps.catalog,
                &mut *rng,
            )
        };
        let mut tracks = Vec::with_capacity(selected.len());
        for t in selected {
            let canonical = t.canonical();
            self.deps.history.add(&canonical).await;
            tracks.push(canonical);
        }
        Recommendation { tracks, vibe }
    }

    /// One guaranteed-real curated pick (used when everything else failed).
    pub async fn fallback(&self, query: &str) -> Option<String> {
        self.recommend_from(self.deps.catalog.curated_for_query(
            query,
            &[],
            &self.config.fallback_tracks,
        ))
        .await
    }

    async fn recommend_from(&self, tracks: Vec<Track>) -> Option<String> {
        let options = SelectOptions {
            count: 1,
            allow_history_override: false,
            shuffle: self.config.shuffle,
            artist_cooldown: self.config.artist_cooldown,
        };
        let picked = {
            let mut rng = lock(&self.rng);
            select_tracks(
                tracks,
                options,
                self.deps.history.as_ref(),
                &self.deps.catalog,
                &mut *rng,
            )
        };
        let canonical = picked.first()?.canonical();
        self.deps.history.add(&canonical).await;
        Some(canonical)
    }

    /// Verify up to five candidates concurrently; unverifiable ones are dropped.
    async fn verify_candidates(&self, candidates: &[String]) -> Vec<Track> {
        let checks = candidates
            .iter()
            .map(|c| c.trim())
            .filter(|c| !c.is_empty() && !is_generic_query(c))
            .take(MAX_VERIFIED_CANDIDATES)
            .map(|c| self.deps.verifier.verify(c));
        let verified: Vec<Track> = join_all(checks)
            .await
            .into_iter()
            .flatten()
            .map(|v| {
                let (artist, title) = split_artist_title(&v);
                Track::new(artist, title, TrackSource::VerifiedLlm)
            })
            .collect();
        dedupe_tracks(verified)
    }

    /// Weighted rotating exploration seed (favorite tags ×3.5), avoiding the last 8 used.
    fn pick_exploration_seed(&self) -> Option<Seed> {
        let seeds = &self.deps.catalog.seeds;
        let mut recent = lock(&self.recent_seeds);
        let skip: Vec<usize> = recent.iter().rev().take(8).copied().collect();
        let mut available: Vec<usize> = (0..seeds.len()).filter(|i| !skip.contains(i)).collect();
        if available.is_empty() {
            available = (0..seeds.len()).collect();
        }
        let favorites = &self.deps.catalog.favorite_seed_tags;
        let index = {
            let mut rng = lock(&self.rng);
            *available
                .choose_weighted(&mut *rng, |&i| {
                    if favorites.contains(&seeds[i].tag) {
                        3.5
                    } else {
                        1.0
                    }
                })
                .ok()?
        };
        recent.push(index);
        let excess = recent.len().saturating_sub(16);
        recent.drain(..excess);
        seeds.get(index).cloned()
    }

    /// A diverse pool of real tracks from live catalogs, plus a vibe hint.
    pub async fn discover_tracks(
        &self,
        query: &str,
        search_queries: &[String],
        limit: usize,
    ) -> (Vec<Track>, String) {
        let discovery = &self.deps.discovery;
        let catalog = &self.deps.catalog;
        let query = query.trim();
        let mut pool = Vec::new();
        let mut vibe = String::new();

        let similar = SIMILAR_PREFIX
            .captures(query)
            .and_then(|c| c.get(1))
            .map(|m| m.as_str().trim().to_string());
        if let Some(seed) = similar
            .as_deref()
            .filter(|s| !s.is_empty() && !is_generic_query(s))
        {
            pool.extend(discovery.similar_tracks(seed, limit).await);
            if !pool.is_empty() {
                return (pool, format!("Similar to {seed}"));
            }
        }

        let mut playlist_queries: Vec<String> = Vec::new();
        let anchor;
        if !query.is_empty() && !is_generic_query(query) && similar.is_none() {
            let expanded = catalog.expand_query_terms(query);
            if expanded.len() > 1 {
                playlist_queries.extend(expanded.iter().skip(1).take(2).cloned());
            } else {
                playlist_queries.push(
                    expanded
                        .first()
                        .cloned()
                        .unwrap_or_else(|| query.to_string()),
                );
            }
            anchor = query.to_string();
        } else if let Some(seed) = self.pick_exploration_seed() {
            playlist_queries.push(seed.query);
            vibe = seed.vibe;
            anchor = seed.tag;
        } else {
            anchor = String::new();
        }

        let anchor_matches = if anchor.is_empty() {
            Vec::new()
        } else {
            catalog.matches_for(&anchor)
        };
        if anchor_matches.is_empty() {
            for sq in search_queries.iter().map(|s| s.trim()) {
                if playlist_queries.len() >= 2 {
                    break;
                }
                if !sq.is_empty()
                    && !is_generic_query(sq)
                    && !playlist_queries.iter().any(|q| q.eq_ignore_ascii_case(sq))
                {
                    playlist_queries.push(sq.to_string());
                }
            }
        }

        for pq in playlist_queries.iter().take(2) {
            pool.extend(discovery.playlist_tracks(pq, limit / 2 + 5).await);
        }
        let seed_artist = {
            let mut rng = lock(&self.rng);
            anchor_matches.choose(&mut *rng).map(|t| t.artist.clone())
        };
        if let Some(artist) = seed_artist {
            pool.extend(discovery.similar_tracks(&artist, 15).await);
        }
        if pool.is_empty()
            && let Some(q0) = playlist_queries.first()
        {
            pool.extend(discovery.search_tracks(q0, 15).await);
        }
        (pool, vibe)
    }
}
