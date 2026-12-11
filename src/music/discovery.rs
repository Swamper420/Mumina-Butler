//! Live track discovery for variety: Deezer's related-artist graph, human-curated Deezer
//! playlists (instead of spammy tracks literally titled after a genre) and direct search.

use async_trait::async_trait;
use rand::Rng;
use rand::seq::SliceRandom;
use serde_json::Value;

use super::track::{Track, split_artist_title};
use super::verifier::CatalogApi;

#[async_trait]
pub trait TrackDiscovery: Send + Sync {
    /// Top tracks of artists related to `seed` (an artist or `Artist - Title`).
    async fn similar_tracks(&self, seed: &str, limit: usize) -> Vec<Track>;
    /// Tracks from curated playlists matching a genre / mood query.
    async fn playlist_tracks(&self, query: &str, limit: usize) -> Vec<Track>;
    /// Plain track search (last resort for niche queries).
    async fn search_tracks(&self, query: &str, limit: usize) -> Vec<Track>;
}

fn ids_of(body: &Value) -> Vec<Value> {
    body.get("data")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter(|i| i.get("id").is_some_and(|id| !id.is_null()))
                .cloned()
                .collect()
        })
        .unwrap_or_default()
}

fn id_string(item: &Value) -> String {
    match item.get("id") {
        Some(Value::Number(n)) => n.to_string(),
        Some(Value::String(s)) => s.clone(),
        _ => String::new(),
    }
}

#[async_trait]
impl TrackDiscovery for CatalogApi {
    async fn similar_tracks(&self, seed: &str, limit: usize) -> Vec<Track> {
        if seed.trim().is_empty() {
            return Vec::new();
        }
        let (artist, _) = split_artist_title(seed);
        let artist_query = if artist.is_empty() {
            seed.trim().to_string()
        } else {
            artist
        };
        let mut tracks = Vec::new();
        if self.use_deezer {
            let search = format!("{}/search/artist", self.deezer_url);
            let found = self
                .get_json(
                    &search,
                    &[("q", artist_query.clone()), ("limit", "3".into())],
                )
                .await;
            if let Some(first) = found
                .as_ref()
                .map(ids_of)
                .and_then(|a| a.into_iter().next())
            {
                let related_url =
                    format!("{}/artist/{}/related", self.deezer_url, id_string(&first));
                let related = self
                    .get_json(&related_url, &[("limit", "15".into())])
                    .await
                    .map(|b| ids_of(&b))
                    .unwrap_or_default();
                let chosen: Vec<Value> = {
                    let mut rng = rand::thread_rng();
                    related
                        .choose_multiple(&mut rng, 4.min(related.len()))
                        .cloned()
                        .collect()
                };
                for artist in chosen {
                    let url = format!("{}/artist/{}/top", self.deezer_url, id_string(&artist));
                    tracks.extend(self.deezer_data(&url, &[("limit", "8".into())], seed).await);
                }
            }
        }
        if tracks.is_empty() {
            // Fallback: the seed's genre on iTunes.
            let hits = self.search_itunes(&artist_query, 10, 0).await;
            if let Some(genre) = hits.iter().map(|t| t.genre.clone()).find(|g| !g.is_empty()) {
                let offset = *[0u32, 10, 20].choose(&mut rand::thread_rng()).unwrap_or(&0);
                let lim = u32::try_from(limit).unwrap_or(50);
                tracks = self.search_itunes(&genre, lim, offset).await;
                if tracks.is_empty() && offset > 0 {
                    tracks = self.search_itunes(&genre, lim, 0).await;
                }
            }
        }
        tracks.truncate(limit);
        tracks
    }

    async fn playlist_tracks(&self, query: &str, limit: usize) -> Vec<Track> {
        if query.trim().is_empty() || !self.use_deezer {
            return Vec::new();
        }
        let url = format!("{}/search/playlist", self.deezer_url);
        let Some(body) = self
            .get_json(
                &url,
                &[("q", query.trim().to_string()), ("limit", "8".into())],
            )
            .await
        else {
            return Vec::new();
        };
        let all = ids_of(&body);
        let size = |p: &Value| p.get("nb_tracks").and_then(Value::as_u64).unwrap_or(0);
        let mut playlists: Vec<Value> = all.iter().filter(|p| size(p) >= 10).cloned().collect();
        if playlists.is_empty() {
            playlists = all.into_iter().filter(|p| size(p) > 0).collect();
        }
        if playlists.is_empty() {
            return Vec::new();
        }
        playlists.truncate(5);
        let picks: Vec<(String, u64, u64)> = {
            let mut rng = rand::thread_rng();
            let chosen: Vec<&Value> = playlists
                .choose_multiple(&mut rng, 2.min(playlists.len()))
                .collect();
            let per = (limit / chosen.len()).max(10) as u64;
            chosen
                .into_iter()
                .map(|p| {
                    let max_offset = size(p).saturating_sub(per).min(120);
                    let index = if max_offset > 0 {
                        rng.gen_range(0..=max_offset)
                    } else {
                        0
                    };
                    (id_string(p), per, index)
                })
                .collect()
        };
        let mut tracks = Vec::new();
        for (id, per, index) in picks {
            let url = format!("{}/playlist/{id}/tracks", self.deezer_url);
            let mut items = self
                .deezer_data(
                    &url,
                    &[("limit", per.to_string()), ("index", index.to_string())],
                    query,
                )
                .await;
            if items.is_empty() && index > 0 {
                items = self
                    .deezer_data(
                        &url,
                        &[("limit", per.to_string()), ("index", "0".into())],
                        query,
                    )
                    .await;
            }
            tracks.extend(items);
        }
        tracks.truncate(limit);
        tracks
    }

    async fn search_tracks(&self, query: &str, limit: usize) -> Vec<Track> {
        let lim = u32::try_from(limit).unwrap_or(50);
        let mut tracks = Vec::new();
        if self.use_deezer {
            tracks.extend(self.search_deezer(query, lim, 0).await);
        }
        tracks.extend(self.search_itunes(query, lim, 0).await);
        tracks
    }
}
