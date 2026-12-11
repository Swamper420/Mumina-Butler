//! Played-track history (MRU, deduplicated) and disliked tracks, persisted as JSON.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use async_trait::async_trait;
use serde_json::Value;
use tracing::warn;

use super::track::{normalize_track, split_artist_title};
use crate::util::lock;

#[async_trait]
pub trait HistoryStore: Send + Sync {
    /// Most recent first, at most `count`.
    fn recent(&self, count: usize) -> Vec<String>;
    fn last_played(&self) -> Option<String>;
    /// Position in history (0 = oldest) of `track`, if present.
    fn recency_index(&self, track: &str) -> Option<usize>;
    fn contains(&self, track: &str) -> bool;
    fn is_disliked(&self, track: &str) -> bool;
    /// Normalized artists of the last `window` tracks (artist cooldown).
    fn recent_artists(&self, window: usize) -> HashSet<String>;
    /// Append `track` as most recent (deduplicated, capped).
    async fn add(&self, track: &str);
    /// Remove `track`; `false` when absent.
    async fn remove(&self, track: &str) -> bool;
    /// Blocklist `track`; `false` for empty input.
    async fn dislike(&self, track: &str) -> bool;
}

#[derive(Debug, Default)]
struct State {
    history: Vec<String>,
    dislikes: HashSet<String>,
}

/// JSON-file history (pass `None` paths for an in-memory store).
pub struct JsonHistoryStore {
    state: Mutex<State>,
    history_path: Option<PathBuf>,
    dislikes_path: Option<PathBuf>,
    max_history: usize,
    /// Serializes file writes; each write snapshots the state *after* acquiring it, so the
    /// newest state always lands last.
    write_lock: tokio::sync::Mutex<()>,
}

/// Accept `["Artist - Title", ...]` and `[{"track": "..."}]`.
fn parse_history(value: &Value) -> Vec<String> {
    value
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|e| match e {
            Value::String(s) => Some(s.trim().to_string()),
            Value::Object(o) => o
                .get("track")
                .and_then(Value::as_str)
                .map(|s| s.trim().to_string()),
            _ => None,
        })
        .filter(|s| !s.is_empty())
        .collect()
}

async fn read_json(path: &Path) -> Option<Value> {
    match tokio::fs::read_to_string(path).await {
        Ok(text) => match serde_json::from_str(&text) {
            Ok(v) => Some(v),
            Err(err) => {
                warn!(path = %path.display(), %err, "ignoring malformed music history file");
                None
            }
        },
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
        Err(err) => {
            warn!(path = %path.display(), %err, "cannot read music history file");
            None
        }
    }
}

async fn write_json_atomic(path: &Path, value: &Value) {
    let result = async {
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            tokio::fs::create_dir_all(dir).await?;
        }
        let tmp = path.with_extension("json.tmp");
        tokio::fs::write(&tmp, value.to_string()).await?;
        tokio::fs::rename(&tmp, path).await
    }
    .await;
    if let Err(err) = result {
        warn!(path = %path.display(), %err, "cannot save music history");
    }
}

impl JsonHistoryStore {
    /// An empty, non-persistent store.
    #[must_use]
    pub fn in_memory(max_history: usize) -> Self {
        Self {
            state: Mutex::new(State::default()),
            history_path: None,
            dislikes_path: None,
            max_history: max_history.max(1),
            write_lock: tokio::sync::Mutex::new(()),
        }
    }

    /// Load both files (missing or malformed files start empty).
    pub async fn load(history_path: PathBuf, dislikes_path: PathBuf, max_history: usize) -> Self {
        let max_history = max_history.max(1);
        let mut history = read_json(&history_path)
            .await
            .map(|v| parse_history(&v))
            .unwrap_or_default();
        let excess = history.len().saturating_sub(max_history);
        history.drain(..excess);
        let dislikes = read_json(&dislikes_path)
            .await
            .map(|v| {
                parse_history(&v)
                    .iter()
                    .map(|t| normalize_track(t))
                    .filter(|t| !t.is_empty())
                    .collect()
            })
            .unwrap_or_default();
        Self {
            state: Mutex::new(State { history, dislikes }),
            history_path: Some(history_path),
            dislikes_path: Some(dislikes_path),
            max_history,
            write_lock: tokio::sync::Mutex::new(()),
        }
    }

    async fn save_history(&self) {
        let Some(path) = &self.history_path else {
            return;
        };
        let _guard = self.write_lock.lock().await;
        let snapshot = Value::from(lock(&self.state).history.clone());
        write_json_atomic(path, &snapshot).await;
    }

    async fn save_dislikes(&self) {
        let Some(path) = &self.dislikes_path else {
            return;
        };
        let _guard = self.write_lock.lock().await;
        let mut items: Vec<String> = lock(&self.state).dislikes.iter().cloned().collect();
        items.sort();
        write_json_atomic(path, &Value::from(items)).await;
    }
}

#[async_trait]
impl HistoryStore for JsonHistoryStore {
    fn recent(&self, count: usize) -> Vec<String> {
        lock(&self.state)
            .history
            .iter()
            .rev()
            .take(count)
            .cloned()
            .collect()
    }

    fn last_played(&self) -> Option<String> {
        lock(&self.state).history.last().cloned()
    }

    fn recency_index(&self, track: &str) -> Option<usize> {
        let norm = normalize_track(track);
        lock(&self.state)
            .history
            .iter()
            .position(|h| normalize_track(h) == norm)
    }

    fn contains(&self, track: &str) -> bool {
        self.recency_index(track).is_some()
    }

    fn is_disliked(&self, track: &str) -> bool {
        let norm = normalize_track(track);
        !norm.is_empty() && lock(&self.state).dislikes.contains(&norm)
    }

    fn recent_artists(&self, window: usize) -> HashSet<String> {
        let state = lock(&self.state);
        let start = state.history.len().saturating_sub(window);
        state.history[start..]
            .iter()
            .map(|entry| normalize_track(&split_artist_title(entry).0))
            .filter(|a| !a.is_empty())
            .collect()
    }

    async fn add(&self, track: &str) {
        let track = track.trim();
        if track.is_empty() {
            return;
        }
        {
            let mut state = lock(&self.state);
            let norm = normalize_track(track);
            state.history.retain(|h| normalize_track(h) != norm);
            state.history.push(track.to_string());
            let excess = state.history.len().saturating_sub(self.max_history);
            state.history.drain(..excess);
        }
        self.save_history().await;
    }

    async fn remove(&self, track: &str) -> bool {
        let norm = normalize_track(track);
        let removed = {
            let mut state = lock(&self.state);
            let before = state.history.len();
            state.history.retain(|h| normalize_track(h) != norm);
            state.history.len() != before
        };
        if removed {
            self.save_history().await;
        }
        removed
    }

    async fn dislike(&self, track: &str) -> bool {
        let norm = normalize_track(track);
        if norm.is_empty() {
            return false;
        }
        lock(&self.state).dislikes.insert(norm);
        self.save_dislikes().await;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn mru_dedup_cap_and_cooldown() {
        let store = JsonHistoryStore::in_memory(3);
        store.add("Toto - Africa").await;
        store.add("Queen - Bohemian Rhapsody").await;
        store.add("TOTO – Africa (Remastered)").await;
        assert_eq!(
            store.recent(10),
            vec!["TOTO – Africa (Remastered)", "Queen - Bohemian Rhapsody"]
        );
        store.add("A - 1").await;
        store.add("B - 2").await;
        assert_eq!(store.recent(10).len(), 3);
        assert!(!store.contains("Queen - Bohemian Rhapsody"));
        assert_eq!(store.recency_index("toto - africa"), Some(0));
        assert_eq!(
            store.recent_artists(2),
            HashSet::from(["a".into(), "b".into()])
        );
        assert!(store.remove("b - 2").await);
        assert!(!store.remove("b - 2").await);
        assert_eq!(store.last_played().as_deref(), Some("A - 1"));
    }

    #[tokio::test]
    async fn persists_history_and_dislikes() {
        let dir = tempfile::tempdir().expect("dir");
        let hp = dir.path().join("hist.json");
        let dp = dir.path().join("dis.json");
        std::fs::write(&hp, r#"["Old - One", {"track": "Old - Two"}, 5]"#).expect("seed");
        let store = JsonHistoryStore::load(hp.clone(), dp.clone(), 50).await;
        assert_eq!(store.recent(5), vec!["Old - Two", "Old - One"]);
        store.add("New - Three").await;
        assert!(store.dislike("Bad – Song (Live)").await);
        assert!(!store.dislike("  ").await);

        let reloaded = JsonHistoryStore::load(hp, dp, 50).await;
        assert_eq!(reloaded.last_played().as_deref(), Some("New - Three"));
        assert!(reloaded.is_disliked("bad - song"));
    }

    #[tokio::test]
    async fn malformed_files_start_empty() {
        let dir = tempfile::tempdir().expect("dir");
        let hp = dir.path().join("hist.json");
        std::fs::write(&hp, "not json").expect("seed");
        let store = JsonHistoryStore::load(hp, dir.path().join("missing.json"), 50).await;
        assert!(store.recent(5).is_empty());
    }
}
