//! Live music catalogs (iTunes Search API, Deezer public API): strict verification of candidate
//! tracks with a bounded TTL cache, plus the raw search calls discovery builds on.

use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use serde_json::Value;
use tracing::warn;

use super::track::{
    Track, TrackSource, clean_display_title, clean_track_query, is_generic_query, is_junk_track,
    normalize_track, split_artist_title, strict_match_score,
};
use crate::config::RecommenderConfig;
use crate::error::Result;
use crate::services::http_client;
use crate::util::lock;

/// Negative ("not a real song") results are re-checked sooner than positive ones.
const NEGATIVE_TTL_CAP: Duration = Duration::from_secs(300);

#[async_trait]
pub trait TrackVerifier: Send + Sync {
    /// Canonical `Artist - Title` when `candidate` is a real song, else `None`. Never echoes
    /// unverified text back.
    async fn verify(&self, candidate: &str) -> Option<String>;
}

/// Bounded insertion-ordered cache with TTL; `None` values (misses) expire sooner.
#[derive(Debug)]
pub struct TtlCache {
    entries: HashMap<String, (Option<String>, Instant)>,
    order: VecDeque<String>,
    ttl: Duration,
    capacity: usize,
}

impl TtlCache {
    #[must_use]
    pub fn new(ttl: Duration, capacity: usize) -> Self {
        Self {
            entries: HashMap::new(),
            order: VecDeque::new(),
            ttl,
            capacity: capacity.max(1),
        }
    }

    /// `Some(value)` on a fresh hit (the value itself may be `None`: a cached miss).
    pub fn get(&mut self, key: &str, now: Instant) -> Option<Option<String>> {
        let (value, at) = self.entries.get(key)?;
        let ttl = if value.is_some() {
            self.ttl
        } else {
            self.ttl.min(NEGATIVE_TTL_CAP)
        };
        if now.saturating_duration_since(*at) > ttl {
            self.entries.remove(key);
            self.order.retain(|k| k != key);
            return None;
        }
        Some(value.clone())
    }

    pub fn put(&mut self, key: String, value: Option<String>, now: Instant) {
        if !self.entries.contains_key(&key) {
            self.order.push_back(key.clone());
            while self.order.len() > self.capacity {
                if let Some(oldest) = self.order.pop_front() {
                    self.entries.remove(&oldest);
                }
            }
        }
        self.entries.insert(key, (value, now));
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Parse an iTunes `/search` response into tracks (junk filtered, titles cleaned).
#[must_use]
pub fn parse_itunes_results(body: &Value, query_hint: &str) -> Vec<Track> {
    let Some(results) = body.get("results").and_then(Value::as_array) else {
        return Vec::new();
    };
    results
        .iter()
        .filter_map(|item| {
            let kind = item.get("kind").and_then(Value::as_str).unwrap_or("song");
            if !kind.eq_ignore_ascii_case("song") {
                return None;
            }
            let artist = item.get("artistName")?.as_str()?.trim();
            let raw_title = item.get("trackName")?.as_str()?.trim();
            if artist.is_empty() || raw_title.is_empty() {
                return None;
            }
            let millis = item
                .get("trackTimeMillis")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let duration = u32::try_from(millis / 1000).unwrap_or(u32::MAX);
            if is_junk_track(artist, raw_title, duration, query_hint) {
                return None;
            }
            let mut track = Track::new(artist, clean_display_title(raw_title), TrackSource::Itunes);
            track.genre = item
                .get("primaryGenreName")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .trim()
                .to_string();
            track.duration_sec = duration;
            Some(track)
        })
        .collect()
}

/// Parse Deezer track objects (`data` arrays of search / playlist / top endpoints).
#[must_use]
pub fn parse_deezer_tracks(items: &[Value], query_hint: &str) -> Vec<Track> {
    items
        .iter()
        .filter_map(|item| {
            let artist = item.pointer("/artist/name")?.as_str()?.trim();
            let raw_title = item.get("title")?.as_str()?.trim();
            if artist.is_empty() || raw_title.is_empty() {
                return None;
            }
            let duration = item
                .get("duration")
                .and_then(Value::as_u64)
                .map_or(0, |d| u32::try_from(d).unwrap_or(u32::MAX));
            if is_junk_track(artist, raw_title, duration, query_hint) {
                return None;
            }
            let mut track = Track::new(artist, clean_display_title(raw_title), TrackSource::Deezer);
            track.popularity = item.get("rank").and_then(Value::as_u64).unwrap_or(0);
            track.duration_sec = duration;
            Some(track)
        })
        .collect()
}

/// Highest-scoring strict match among `candidates`.
#[must_use]
pub fn best_match(term: &str, candidates: &[Track]) -> Option<String> {
    let mut best: Option<(&Track, f64)> = None;
    for track in candidates {
        let score = strict_match_score(term, &track.artist, &track.title);
        if score > best.map_or(0.0, |(_, s)| s) {
            best = Some((track, score));
        }
    }
    best.map(|(t, _)| t.canonical())
}

/// HTTP client for iTunes + Deezer.
pub struct CatalogApi {
    pub(crate) client: reqwest::Client,
    pub(crate) itunes_url: String,
    pub(crate) deezer_url: String,
    pub(crate) itunes_limit: u32,
    pub(crate) use_deezer: bool,
    cache: Mutex<TtlCache>,
}

impl CatalogApi {
    pub fn new(config: &RecommenderConfig) -> Result<Self> {
        Self::with_endpoints(
            config,
            "https://itunes.apple.com/search",
            "https://api.deezer.com",
        )
    }

    /// Custom endpoints (tests point these at a mock server).
    pub fn with_endpoints(
        config: &RecommenderConfig,
        itunes_url: &str,
        deezer_url: &str,
    ) -> Result<Self> {
        Ok(Self {
            client: http_client("music catalog", config.http_timeout)?,
            itunes_url: itunes_url.trim_end_matches('/').to_string(),
            deezer_url: deezer_url.trim_end_matches('/').to_string(),
            itunes_limit: config.itunes_limit,
            use_deezer: config.use_deezer,
            cache: Mutex::new(TtlCache::new(config.cache_ttl, config.verify_cache_size)),
        })
    }

    pub(crate) async fn get_json(&self, url: &str, params: &[(&str, String)]) -> Option<Value> {
        let result = self
            .client
            .get(url)
            .query(params)
            .send()
            .await
            .and_then(reqwest::Response::error_for_status);
        match result {
            Ok(response) => response.json().await.ok(),
            Err(err) => {
                warn!(%url, %err, "music catalog request failed");
                None
            }
        }
    }

    /// iTunes song search.
    pub async fn search_itunes(&self, query: &str, limit: u32, offset: u32) -> Vec<Track> {
        if query.trim().is_empty() {
            return Vec::new();
        }
        let mut params = vec![
            ("term", query.trim().to_string()),
            ("limit", limit.clamp(1, 50).to_string()),
            ("entity", "song".to_string()),
            ("media", "music".to_string()),
        ];
        if offset > 0 {
            params.push(("offset", offset.to_string()));
        }
        self.get_json(&self.itunes_url, &params)
            .await
            .map(|body| parse_itunes_results(&body, query))
            .unwrap_or_default()
    }

    /// Deezer track search.
    pub async fn search_deezer(&self, query: &str, limit: u32, index: u32) -> Vec<Track> {
        if query.trim().is_empty() {
            return Vec::new();
        }
        let mut params = vec![
            ("q", query.trim().to_string()),
            ("limit", limit.clamp(1, 50).to_string()),
        ];
        if index > 0 {
            params.push(("index", index.to_string()));
        }
        let url = format!("{}/search/track", self.deezer_url);
        self.deezer_data(&url, &params, query).await
    }

    pub(crate) async fn deezer_data(
        &self,
        url: &str,
        params: &[(&str, String)],
        hint: &str,
    ) -> Vec<Track> {
        self.get_json(url, params)
            .await
            .and_then(|b| b.get("data").and_then(Value::as_array).cloned())
            .map(|items| parse_deezer_tracks(&items, hint))
            .unwrap_or_default()
    }

    async fn cached(&self, key: &str) -> Option<Option<String>> {
        lock(&self.cache).get(key, Instant::now())
    }

    fn remember(&self, key: String, value: Option<String>) {
        lock(&self.cache).put(key, value, Instant::now());
    }

    /// Strictly verify against iTunes.
    pub async fn verify_on_itunes(&self, term: &str) -> Option<String> {
        let key = format!("itunes:{}", normalize_track(term));
        if let Some(hit) = self.cached(&key).await {
            return hit;
        }
        let candidates = self.search_itunes(term, self.itunes_limit, 0).await;
        let verified = best_match(term, &candidates);
        self.remember(key, verified.clone());
        verified
    }

    /// Strictly verify against Deezer (fielded search first, then plain).
    pub async fn verify_on_deezer(&self, term: &str) -> Option<String> {
        let key = format!("deezer:{}", normalize_track(term));
        if let Some(hit) = self.cached(&key).await {
            return hit;
        }
        let (artist, title) = split_artist_title(term);
        let fielded = !artist.is_empty() && !title.is_empty();
        let query = if fielded {
            format!("artist:\"{artist}\" track:\"{title}\"")
        } else {
            term.to_string()
        };
        let mut candidates = self.search_deezer(&query, 8, 0).await;
        if candidates.is_empty() && fielded {
            candidates = self.search_deezer(&format!("{artist} {title}"), 8, 0).await;
        }
        let verified = best_match(term, &candidates);
        self.remember(key, verified.clone());
        verified
    }
}

#[async_trait]
impl TrackVerifier for CatalogApi {
    async fn verify(&self, candidate: &str) -> Option<String> {
        if is_generic_query(candidate) {
            return None;
        }
        let term = clean_track_query(candidate);
        if term.is_empty() {
            return None;
        }
        if let Some(found) = self.verify_on_itunes(&term).await {
            return Some(found);
        }
        if self.use_deezer {
            return self.verify_on_deezer(&term).await;
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn cache_expires_and_evicts() {
        let t0 = Instant::now();
        let mut c = TtlCache::new(Duration::from_secs(3600), 2);
        c.put("a".into(), Some("A".into()), t0);
        c.put("miss".into(), None, t0);
        assert_eq!(c.get("a", t0), Some(Some("A".into())));
        assert_eq!(c.get("miss", t0), Some(None));
        // Misses expire after at most 5 minutes, hits after the TTL.
        assert_eq!(c.get("miss", t0 + Duration::from_secs(301)), None);
        assert!(c.get("a", t0 + Duration::from_secs(301)).is_some());
        c.put("b".into(), None, t0);
        c.put("c".into(), None, t0);
        assert_eq!(c.get("a", t0), None, "oldest evicted");
        assert_eq!(c.len(), 2);
    }

    #[test]
    fn parses_itunes_and_deezer_payloads() {
        let itunes = json!({"results": [
            {"kind": "song", "artistName": "Toto", "trackName": "Africa (Remastered)", "trackTimeMillis": 295000, "primaryGenreName": "Rock"},
            {"kind": "music-video", "artistName": "Toto", "trackName": "Africa"},
            {"artistName": "Karaoke Hits", "trackName": "Africa (Karaoke)", "trackTimeMillis": 295000},
        ]});
        let tracks = parse_itunes_results(&itunes, "toto africa");
        assert_eq!(tracks.len(), 1);
        assert_eq!(tracks[0].canonical(), "Toto - Africa");
        assert_eq!(tracks[0].genre, "Rock");

        let deezer = json!([
            {"title": "Sandstorm", "duration": 225, "rank": 900000, "artist": {"name": "Darude"}},
            {"title": "Intro", "duration": 20, "artist": {"name": "X"}},
            {"title": "No artist"},
        ]);
        let tracks = parse_deezer_tracks(deezer.as_array().expect("array"), "");
        assert_eq!(tracks.len(), 1);
        assert_eq!(tracks[0].popularity, 900_000);
    }

    #[test]
    fn best_match_prefers_exact() {
        let cands = vec![
            Track::new("Toto", "Rosanna", TrackSource::Itunes),
            Track::new("Toto", "Africa", TrackSource::Itunes),
        ];
        assert_eq!(
            best_match("toto - africa", &cands),
            Some("Toto - Africa".into())
        );
        assert_eq!(best_match("toto - hold the line", &cands), None);
    }
}
