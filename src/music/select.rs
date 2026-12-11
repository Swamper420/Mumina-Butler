//! Diversity-aware track selection (pure apart from the injected RNG and history reads):
//! dedup, dislike filtering, fresh / recent-artist / already-played tiers, weighted shuffle
//! and unique artists per batch.

use std::collections::HashSet;

use rand::Rng;

use super::catalog::Catalog;
use super::history::HistoryStore;
use super::track::{Track, TrackSource, normalize_track};

/// Drop empty and duplicate (normalized) tracks, keeping the first occurrence.
#[must_use]
pub fn dedupe_tracks(tracks: Vec<Track>) -> Vec<Track> {
    let mut seen = HashSet::new();
    tracks
        .into_iter()
        .filter(|t| !t.artist.trim().is_empty() && !t.title.trim().is_empty())
        .filter(|t| {
            let norm = normalize_track(&t.canonical());
            !norm.is_empty() && seen.insert(norm)
        })
        .collect()
}

/// Shuffle bias: verified LLM picks and recognizable catalog tracks are favored, favorites
/// boosted, while still leaving plenty of variance.
#[must_use]
pub fn shuffle_weight(track: &Track, catalog: &Catalog) -> f64 {
    let mut base = match track.source {
        TrackSource::VerifiedLlm => 1.6,
        TrackSource::Deezer | TrackSource::Itunes => match track.popularity {
            p if p >= 400_000 => 1.5,
            p if p >= 150_000 => 1.25,
            0 => 1.15,
            _ => 0.85,
        },
        TrackSource::Curated => 1.0,
    };
    base *= track.weight.max(0.25);
    if (track.weight - 1.0).abs() < f64::EPSILON && catalog.is_favorite_artist(&track.artist) {
        base *= 2.0;
    }
    base
}

/// Weighted random permutation (Efraimidis–Spirakis keys `u^(1/w)`).
pub fn order_tier(
    tier: Vec<Track>,
    shuffle: bool,
    catalog: &Catalog,
    rng: &mut impl Rng,
) -> Vec<Track> {
    if !shuffle || tier.len() <= 1 {
        return tier;
    }
    let mut keyed: Vec<(f64, Track)> = tier
        .into_iter()
        .map(|t| {
            let w = shuffle_weight(&t, catalog);
            (rng.r#gen::<f64>().powf(1.0 / w), t)
        })
        .collect();
    keyed.sort_by(|a, b| b.0.total_cmp(&a.0));
    keyed.into_iter().map(|(_, t)| t).collect()
}

/// Selection knobs.
#[derive(Debug, Clone, Copy)]
pub struct SelectOptions {
    pub count: usize,
    /// A specific request: ignore history tiers and dislikes.
    pub allow_history_override: bool,
    pub shuffle: bool,
    pub artist_cooldown: usize,
}

/// Choose up to `count` tracks. The caller records the picks in history.
pub fn select_tracks(
    tracks: Vec<Track>,
    options: SelectOptions,
    history: &dyn HistoryStore,
    catalog: &Catalog,
    rng: &mut impl Rng,
) -> Vec<Track> {
    let count = options.count.max(1);
    let mut unique = dedupe_tracks(tracks);
    if unique.is_empty() {
        return unique;
    }
    let ordered = if options.allow_history_override {
        order_tier(unique, options.shuffle, catalog, rng)
    } else {
        if unique.iter().any(|t| !history.is_disliked(&t.canonical())) {
            unique.retain(|t| !history.is_disliked(&t.canonical()));
        }
        let recent_artists = history.recent_artists(options.artist_cooldown);
        let (mut ideal, mut recent_artist, mut stale) = (vec![], vec![], vec![]);
        for t in unique {
            if let Some(index) = history.recency_index(&t.canonical()) {
                stale.push((index, t));
            } else if recent_artists.contains(&normalize_track(&t.artist)) {
                recent_artist.push(t);
            } else {
                ideal.push(t);
            }
        }
        // Least recently played first.
        stale.sort_by_key(|(index, _)| *index);
        let mut ordered = order_tier(ideal, options.shuffle, catalog, rng);
        ordered.extend(order_tier(recent_artist, options.shuffle, catalog, rng));
        ordered.extend(stale.into_iter().map(|(_, t)| t));
        ordered
    };

    let mut selected = Vec::new();
    let mut deferred = Vec::new();
    let mut used_artists = HashSet::new();
    for t in ordered {
        if selected.len() >= count {
            break;
        }
        let artist = normalize_track(&t.artist);
        if !artist.is_empty() && !used_artists.insert(artist) {
            deferred.push(t);
        } else {
            selected.push(t);
        }
    }
    let missing = count.saturating_sub(selected.len());
    selected.extend(deferred.into_iter().take(missing));
    selected
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::music::history::JsonHistoryStore;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    fn catalog() -> Catalog {
        Catalog::from_toml_str(
            "[[seeds]]\nquery = \"q\"\nvibe = \"v\"\ntag = \"t\"\n\
             [[tracks]]\nartist = \"Fav\"\ntitle = \"Song\"\ntags = [\"favorite\", \"pop\"]\n",
        )
        .expect("catalog")
    }

    fn t(artist: &str, title: &str) -> Track {
        Track::new(artist, title, TrackSource::Itunes)
    }

    fn opts(count: usize) -> SelectOptions {
        SelectOptions {
            count,
            allow_history_override: false,
            shuffle: false,
            artist_cooldown: 6,
        }
    }

    #[test]
    fn dedupes_and_weights() {
        let d = dedupe_tracks(vec![
            t("A", "B"),
            t("a", "b (Remastered)"),
            t("", "x"),
            t("C", "D"),
        ]);
        assert_eq!(d.len(), 2);
        let c = catalog();
        let mut fav = t("Fav", "Other");
        fav.popularity = 500_000;
        assert!((shuffle_weight(&fav, &c) - 3.0).abs() < 1e-9);
        let llm = Track::new("X", "Y", TrackSource::VerifiedLlm);
        assert!((shuffle_weight(&llm, &c) - 1.6).abs() < 1e-9);
    }

    #[tokio::test]
    async fn tiers_cooldown_dislikes_and_unique_artists() {
        let c = catalog();
        let h = JsonHistoryStore::in_memory(50);
        h.add("Old - Played").await;
        h.add("Cool - Down").await;
        h.dislike("Bad - Song").await;
        let mut rng = StdRng::seed_from_u64(7);
        let pool = vec![
            t("Old", "Played"),
            t("Cool", "Other"),
            t("Bad", "Song"),
            t("Fresh", "One"),
            t("Fresh", "Two"),
            t("New", "Three"),
        ];
        let picked = select_tracks(pool.clone(), opts(3), &h, &c, &mut rng);
        let names: Vec<String> = picked.iter().map(Track::canonical).collect();
        assert_eq!(names, vec!["Fresh - One", "New - Three", "Cool - Other"]);

        let picked = select_tracks(pool.clone(), opts(6), &h, &c, &mut rng);
        assert_eq!(picked.len(), 5, "disliked track dropped");
        assert_eq!(
            picked[3].canonical(),
            "Old - Played",
            "played tracks come last"
        );
        assert_eq!(
            picked[4].canonical(),
            "Fresh - Two",
            "repeat artists deferred"
        );

        let specific = SelectOptions {
            allow_history_override: true,
            ..opts(1)
        };
        let picked = select_tracks(vec![t("Bad", "Song")], specific, &h, &c, &mut rng);
        assert_eq!(picked[0].canonical(), "Bad - Song");
    }

    #[test]
    fn shuffle_is_a_permutation() {
        let c = catalog();
        let mut rng = StdRng::seed_from_u64(1);
        let tier: Vec<Track> = (0..20).map(|i| t(&format!("A{i}"), "T")).collect();
        let mut out = order_tier(tier.clone(), true, &c, &mut rng);
        assert_ne!(out, tier);
        out.sort_by(|a, b| a.artist.cmp(&b.artist));
        let mut sorted = tier;
        sorted.sort_by(|a, b| a.artist.cmp(&b.artist));
        assert_eq!(out, sorted);
    }
}
