//! Phase 5 gate: catalog integrity, recommendation routing (explicit / direct catalog / LLM
//! DJ), EN/FI discovery, cooldowns and dislikes, plus mocked iTunes / Deezer HTTP clients.
#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use std::path::Path;
use std::sync::Arc;

use common::{FakeDiscovery, FakeLlm, FakeVerifier, config, tracks};
use mumina_butler::brain::Transcript;
use mumina_butler::config::{RecommenderConfig, ThinkSetting};
use mumina_butler::music::catalog::Catalog;
use mumina_butler::music::discovery::TrackDiscovery;
use mumina_butler::music::history::{HistoryStore, JsonHistoryStore};
use mumina_butler::music::recommender::{Recommender, RecommenderDeps};
use mumina_butler::music::track::{TrackSource, normalize_track, split_artist_title};
use mumina_butler::music::verifier::{CatalogApi, TrackVerifier};
use rand::SeedableRng;
use rand::rngs::StdRng;
use serde_json::json;
use wiremock::matchers::{method, path, query_param};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn real_catalog() -> Catalog {
    let text = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("data/music_catalog.toml"),
    )
    .expect("catalog file");
    Catalog::from_toml_str(&text).expect("valid catalog")
}

fn rec_config() -> RecommenderConfig {
    config().recommender
}

struct Harness {
    rec: Recommender,
    llm: Arc<FakeLlm>,
    verifier: Arc<FakeVerifier>,
    discovery: Arc<FakeDiscovery>,
    history: Arc<JsonHistoryStore>,
}

fn harness(
    llm: Option<FakeLlm>,
    verifier: FakeVerifier,
    discovery: FakeDiscovery,
    cfg: RecommenderConfig,
) -> Harness {
    let with_llm = llm.is_some();
    let llm = Arc::new(llm.unwrap_or_default());
    let verifier = Arc::new(verifier);
    let discovery = Arc::new(discovery);
    let history = Arc::new(JsonHistoryStore::in_memory(cfg.max_history));
    let deps = RecommenderDeps {
        catalog: Arc::new(real_catalog()),
        verifier: verifier.clone(),
        discovery: discovery.clone(),
        history: history.clone(),
        llm: with_llm.then(|| llm.clone() as _),
    };
    Harness {
        rec: Recommender::with_rng(deps, cfg, StdRng::seed_from_u64(42)),
        llm,
        verifier,
        discovery,
        history,
    }
}

fn transcript(user: &str, text: &str) -> Transcript {
    Transcript {
        at: std::time::Instant::now(),
        user: user.into(),
        text: text.into(),
    }
}

#[test]
fn real_catalog_is_complete_and_consistent() {
    let c = real_catalog();
    assert!(
        c.tracks.len() >= 200,
        "catalog has {} tracks",
        c.tracks.len()
    );
    assert!(c.seeds.len() >= 30);
    assert!(c.variety_directives.len() >= 5);
    let seed_tags: Vec<&str> = c.seeds.iter().map(|s| s.tag.as_str()).collect();
    for fav in &c.favorite_seed_tags {
        assert!(
            seed_tags.contains(&fav.as_str()),
            "favorite seed tag {fav} has no seed"
        );
    }
    assert!(c.tracks.iter().any(|t| t.is_favorite()));
    // Every expansion phrase is lowercase and non-empty.
    for (phrase, terms) in &c.expansions {
        assert_eq!(phrase, &phrase.to_lowercase());
        assert!(!terms.is_empty(), "expansion {phrase} is empty");
    }
}

#[test]
fn finnish_and_english_queries_route_to_matching_tags() {
    let c = real_catalog();
    for query in ["finnish music", "suomirock", "suomalaista musiikkia"] {
        let m = c.matches_for(query);
        assert!(!m.is_empty(), "{query} matched nothing");
        let finnish = c.tracks.iter().filter(|t| {
            t.tags
                .iter()
                .any(|g| g.contains("suomi") || g.contains("finnish"))
        });
        let names: Vec<String> = finnish
            .map(|t| format!("{} - {}", t.artist, t.title))
            .collect();
        assert!(
            names.contains(&m[0].canonical()),
            "{query} -> {}",
            m[0].canonical()
        );
    }
    let chill = c.matches_for("jotain rentoa");
    assert!(!chill.is_empty());
    let entry = c
        .tracks
        .iter()
        .find(|t| format!("{} - {}", t.artist, t.title) == chill[0].canonical())
        .unwrap();
    assert!(
        entry
            .tags
            .iter()
            .any(|t| ["chill", "relaxing", "downtempo"].contains(&t.as_str()))
    );
    assert!(
        c.matches_for("music").is_empty(),
        "generic queries carry no tags"
    );
}

#[tokio::test]
async fn explicit_track_is_verified_without_llm() {
    let h = harness(
        Some(FakeLlm::new(&[])),
        FakeVerifier::new(&[("toto - africa", "TOTO - Africa")]),
        FakeDiscovery::default(),
        rec_config(),
    );
    let r = h.rec.recommend_songs("africa by toto", &[], 1).await;
    assert_eq!(r.tracks, vec!["TOTO - Africa"]);
    assert_eq!(r.vibe, "Requested track: TOTO - Africa");
    assert_eq!(h.llm.request_count(), 0);
    assert_eq!(h.history.last_played().as_deref(), Some("TOTO - Africa"));
}

#[tokio::test]
async fn genre_requests_use_direct_catalog_path() {
    let h = harness(
        Some(FakeLlm::new(&[Some("should not be used")])),
        FakeVerifier::default(),
        FakeDiscovery::default(),
        rec_config(),
    );
    let r = h.rec.recommend_songs("finnish music", &[], 3).await;
    assert_eq!(
        h.llm.request_count(),
        0,
        "direct catalog match skips the LLM"
    );
    assert_eq!(r.tracks.len(), 3);
    assert_eq!(r.vibe, "Picked for 'finnish music'");
    let calls = h.discovery.calls();
    assert!(
        calls.contains(&"playlist:suomipop".to_string()),
        "{calls:?}"
    );
    assert!(
        calls.contains(&"playlist:suomirock".to_string()),
        "{calls:?}"
    );
    let catalog = real_catalog();
    for t in &r.tracks {
        let entry = catalog
            .tracks
            .iter()
            .find(|c| &format!("{} - {}", c.artist, c.title) == t)
            .unwrap();
        assert!(
            entry
                .tags
                .iter()
                .any(|g| g.contains("finnish") || g.contains("suomi")),
            "{t}"
        );
    }
    let artists: std::collections::HashSet<String> = r
        .tracks
        .iter()
        .map(|t| normalize_track(&split_artist_title(t).0))
        .collect();
    assert_eq!(artists.len(), 3, "unique artists per batch");
}

#[tokio::test]
async fn similar_requests_use_artist_graph() {
    let discovery = FakeDiscovery {
        similar: tracks(
            TrackSource::Deezer,
            &[("Journey", "Separate Ways"), ("Foreigner", "Juke Box Hero")],
        ),
        ..Default::default()
    };
    let h = harness(None, FakeVerifier::default(), discovery, rec_config());
    let r = h.rec.recommend_songs("more like Toto", &[], 2).await;
    assert_eq!(r.vibe, "Similar to Toto");
    assert_eq!(h.discovery.calls()[0], "similar:Toto");
    assert_eq!(r.tracks.len(), 2);
}

#[tokio::test]
async fn open_requests_rotate_exploration_seeds() {
    let h = harness(
        None,
        FakeVerifier::default(),
        FakeDiscovery::default(),
        rec_config(),
    );
    let catalog = real_catalog();
    let mut seeds = std::collections::HashSet::new();
    for _ in 0..8 {
        let r = h.rec.recommend_songs("random music", &[], 1).await;
        assert_eq!(r.tracks.len(), 1);
        assert!(
            catalog.seeds.iter().any(|s| s.vibe == r.vibe),
            "vibe {}",
            r.vibe
        );
        seeds.insert(r.vibe);
    }
    assert_eq!(seeds.len(), 8, "the last 8 seeds are never reused");
}

#[tokio::test]
async fn llm_dj_candidates_are_verified_and_hallucinations_dropped() {
    let reply = "[INTENT]\nGENRE_MOOD\n[VIBE]\nRainy cozy morning\n[SEARCH_QUERIES]\n1. rainy day acoustic\n\
                 [RECOMMENDATIONS]\n1. Real Artist - Real Song\n2. Fake Band - Made Up Tune\n";
    let mut cfg = rec_config();
    cfg.fallback_tracks = vec!["Fallback - Track".into()];
    let h = harness(
        Some(FakeLlm::new(&[Some(reply)])),
        FakeVerifier::new(&[("real artist - real song", "Real Artist - Real Song")]),
        FakeDiscovery::default(),
        cfg,
    );
    h.history.add("Earlier - Pick").await;
    let chat = [transcript("alice", "it is raining again")];
    let r = h
        .rec
        .recommend_songs("rainy sunday morning vibes", &chat, 2)
        .await;
    assert_eq!(r.vibe, "Rainy cozy morning");
    let mut picked = r.tracks.clone();
    picked.sort();
    assert_eq!(picked, vec!["Fallback - Track", "Real Artist - Real Song"]);
    assert!(
        h.verifier
            .calls
            .lock()
            .unwrap()
            .contains(&"Fake Band - Made Up Tune".to_string())
    );

    {
        let req = &h.llm.requests.lock().unwrap()[0];
        assert_eq!(req.think, Some(ThinkSetting::Disabled));
        assert_eq!(req.max_tokens, Some(450));
    }
    let text = h.llm.request_text(0);
    assert!(text.contains("alice: it is raining again"));
    assert!(text.contains("DO NOT repeat these tracks or their artists): Earlier - Pick"));
    assert!(
        h.discovery
            .calls()
            .contains(&"playlist:rainy sunday morning vibes".to_string())
    );
}

#[tokio::test]
async fn llm_failure_falls_back_to_catalog() {
    let h = harness(
        Some(FakeLlm::new(&[None])),
        FakeVerifier::default(),
        FakeDiscovery::default(),
        rec_config(),
    );
    let chat = [transcript("bob", "play something")];
    let r = h
        .rec
        .recommend_songs("something for a rainy evening", &chat, 1)
        .await;
    assert_eq!(h.llm.request_count(), 1);
    assert_eq!(r.tracks.len(), 1);
    assert_eq!(r.vibe, "Fresh catalog mix");
}

#[tokio::test]
async fn artist_cooldown_and_dislikes_are_respected() {
    let pool = tracks(
        TrackSource::Deezer,
        &[
            ("Cooldown", "Song A"),
            ("Disliked", "Bad Song"),
            ("Fresh", "Song B"),
            ("Also Fresh", "Song C"),
        ],
    );
    let discovery = FakeDiscovery {
        similar: pool,
        ..Default::default()
    };
    let mut cfg = rec_config();
    cfg.fallback_tracks = vec!["Cooldown - Other Song".into()];
    let h = harness(None, FakeVerifier::default(), discovery, cfg);
    h.history.add("Cooldown - Older Hit").await;
    h.history.dislike("Disliked - Bad Song").await;
    for _ in 0..5 {
        h.history.remove("Fresh - Song B").await;
        h.history.remove("Also Fresh - Song C").await;
        let r = h.rec.recommend_songs("more like Someone", &[], 2).await;
        let mut picked = r.tracks.clone();
        picked.sort();
        assert_eq!(picked, vec!["Also Fresh - Song C", "Fresh - Song B"]);
    }
    // Once everything fresh has been played the cooled-down artist comes back before
    // replaying, and the disliked track never does.
    let r = h.rec.recommend_songs("more like Someone", &[], 4).await;
    assert!(!r.tracks.iter().any(|t| t.starts_with("Disliked")));
    assert!(r.tracks[0].starts_with("Cooldown"), "{:?}", r.tracks);
}

#[tokio::test]
async fn persisted_history_survives_restart() {
    let dir = tempfile::tempdir().unwrap();
    let (hp, dp) = (dir.path().join("h.json"), dir.path().join("d.json"));
    let store = JsonHistoryStore::load(hp.clone(), dp.clone(), 50).await;
    store.add("A - One").await;
    store.dislike("B - Two").await;
    let again = JsonHistoryStore::load(hp, dp, 50).await;
    assert_eq!(again.recent(5), vec!["A - One"]);
    assert!(again.is_disliked("b - two"));
}

// --- HTTP catalog clients (wiremock) ---------------------------------------------------------

async fn api(server: &MockServer, use_deezer: bool) -> CatalogApi {
    let mut cfg = rec_config();
    cfg.use_deezer = use_deezer;
    CatalogApi::with_endpoints(&cfg, &format!("{}/search", server.uri()), &server.uri()).unwrap()
}

#[tokio::test]
async fn itunes_verification_is_strict_and_cached() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/search"))
        .and(query_param("term", "Toto - Africa"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"results": [
            {"kind": "song", "artistName": "TOTO", "trackName": "Africa", "trackTimeMillis": 295000},
            {"kind": "song", "artistName": "Karaoke Stars", "trackName": "Africa (Karaoke Version)", "trackTimeMillis": 295000}
        ]})))
        .expect(1)
        .mount(&server)
        .await;
    let catalog = api(&server, false).await;
    assert_eq!(
        catalog.verify("Toto – Africa").await.as_deref(),
        Some("TOTO - Africa")
    );
    assert_eq!(
        catalog.verify("toto - africa").await.as_deref(),
        Some("TOTO - Africa"),
        "cached"
    );
    assert_eq!(
        catalog.verify("music").await,
        None,
        "generic never verifies"
    );
}

#[tokio::test]
async fn deezer_fallback_verifies_when_itunes_misses() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/search"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"results": []})))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/search/track"))
        .and(query_param("q", "artist:\"Haloo Helsinki!\" track:\"Vapaa\""))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"data": [
            {"title": "Vapaa", "duration": 210, "rank": 300000, "artist": {"name": "Haloo Helsinki!"}}
        ]})))
        .mount(&server)
        .await;
    let catalog = api(&server, true).await;
    assert_eq!(
        catalog.verify("Haloo Helsinki! - Vapaa").await.as_deref(),
        Some("Haloo Helsinki! - Vapaa")
    );
    assert_eq!(catalog.verify("Nobody - Nothing").await, None);
}

#[tokio::test]
async fn deezer_discovery_uses_playlists_and_related_artists() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/search/playlist"))
        .and(query_param("q", "suomirock"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"data": [
            {"id": 11, "nb_tracks": 12}, {"id": 12, "nb_tracks": 0}
        ]})))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/playlist/11/tracks"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"data": [
            {"title": "Kummitusjuna", "duration": 200, "artist": {"name": "Eppu Normaali"}},
            {"title": "Suomirock (Karaoke)", "duration": 200, "artist": {"name": "Karaoke"}}
        ]})))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/search/artist"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"data": [{"id": 5}]})))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/artist/5/related"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"data": [{"id": 6}]})))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/artist/6/top"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"data": [
            {"title": "Kaksi Sydäntä", "duration": 230, "artist": {"name": "Kaija Koo"}}
        ]})))
        .mount(&server)
        .await;
    let catalog = api(&server, true).await;
    let found = catalog.playlist_tracks("suomirock", 20).await;
    assert_eq!(
        found.iter().map(|t| t.canonical()).collect::<Vec<_>>(),
        vec!["Eppu Normaali - Kummitusjuna"]
    );
    let similar = catalog.similar_tracks("Haloo Helsinki! - Vapaa", 10).await;
    assert_eq!(similar[0].canonical(), "Kaija Koo - Kaksi Sydäntä");
    assert_eq!(similar[0].source, TrackSource::Deezer);
}
