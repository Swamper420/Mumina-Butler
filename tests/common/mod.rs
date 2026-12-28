//! Shared in-memory test doubles for integration tests.
#![allow(dead_code, clippy::unwrap_used, clippy::expect_used)]

use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;

use async_trait::async_trait;
use futures::stream;
use mumina_butler::config::Config;
use mumina_butler::error::{ButlerError, Result};
use mumina_butler::music::discovery::TrackDiscovery;
use mumina_butler::music::track::{Track, TrackSource};
use mumina_butler::music::verifier::TrackVerifier;
use mumina_butler::services::llm::{ChatRequest, LlmClient, TokenStream};

/// Defaults-only config (no env).
pub fn config() -> Config {
    Config::from_lookup(|_| None).expect("default config")
}

/// Scripted LLM: replies are popped in order (`Err` when the script is empty or holds `None`);
/// every request is recorded.
#[derive(Default)]
pub struct FakeLlm {
    replies: Mutex<VecDeque<Option<String>>>,
    pub requests: Mutex<Vec<ChatRequest>>,
}

impl FakeLlm {
    pub fn new(replies: &[Option<&str>]) -> Self {
        Self {
            replies: Mutex::new(replies.iter().map(|r| r.map(String::from)).collect()),
            requests: Mutex::default(),
        }
    }

    pub fn push(&self, reply: Option<&str>) {
        self.replies
            .lock()
            .unwrap()
            .push_back(reply.map(String::from));
    }

    pub fn request_count(&self) -> usize {
        self.requests.lock().unwrap().len()
    }

    /// All message contents of request `i`, joined.
    pub fn request_text(&self, i: usize) -> String {
        self.requests.lock().unwrap()[i]
            .messages
            .iter()
            .map(|m| m.content.clone())
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn next(&self, request: ChatRequest) -> Result<String> {
        self.requests.lock().unwrap().push(request);
        self.replies
            .lock()
            .unwrap()
            .pop_front()
            .flatten()
            .ok_or_else(|| ButlerError::service("llm", "offline"))
    }
}

#[async_trait]
impl LlmClient for FakeLlm {
    async fn chat_stream(&self, request: ChatRequest) -> Result<TokenStream> {
        let reply = self.next(request)?;
        let words: Vec<Result<String>> = reply
            .split_inclusive(' ')
            .map(|w| Ok(w.to_string()))
            .collect();
        Ok(Box::pin(stream::iter(words)))
    }

    async fn chat(&self, request: ChatRequest) -> Result<String> {
        self.next(request)
    }

    async fn health_check(&self) -> Result<()> {
        Ok(())
    }

    fn thinking_disabled(&self) -> bool {
        false
    }
}

/// Scripted decision model: answers are popped in order (`Err` once empty or on `None`).
#[derive(Default)]
pub struct FakeDecision {
    replies: Mutex<VecDeque<Option<String>>>,
    /// The `state | transcript` line of every request.
    pub inputs: Mutex<Vec<String>>,
}

impl FakeDecision {
    /// Each reply is the content of the `actions` array.
    pub fn new(replies: &[Option<&str>]) -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            replies: Mutex::new(
                replies
                    .iter()
                    .map(|r| r.map(|actions| format!("{{\"actions\":[{actions}]}}")))
                    .collect(),
            ),
            inputs: Mutex::default(),
        })
    }

    pub fn inputs(&self) -> Vec<String> {
        self.inputs.lock().unwrap().clone()
    }
}

#[async_trait]
impl mumina_butler::services::decide::DecisionClient for FakeDecision {
    async fn decide(
        &self,
        _system: &str,
        user: &str,
        _schema: &serde_json::Value,
    ) -> Result<String> {
        self.inputs.lock().unwrap().push(user.to_string());
        self.replies
            .lock()
            .unwrap()
            .pop_front()
            .flatten()
            .ok_or_else(|| ButlerError::service("decision model", "offline"))
    }

    async fn health_check(&self) -> Result<()> {
        Ok(())
    }
}

/// Verifier backed by a map of lowercase candidate -> canonical.
#[derive(Default)]
pub struct FakeVerifier {
    pub known: HashMap<String, String>,
    pub calls: Mutex<Vec<String>>,
}

impl FakeVerifier {
    pub fn new(known: &[(&str, &str)]) -> Self {
        Self {
            known: known
                .iter()
                .map(|(k, v)| (k.to_lowercase(), (*v).to_string()))
                .collect(),
            calls: Mutex::default(),
        }
    }
}

#[async_trait]
impl TrackVerifier for FakeVerifier {
    async fn verify(&self, candidate: &str) -> Option<String> {
        self.calls.lock().unwrap().push(candidate.to_string());
        self.known.get(&candidate.to_lowercase()).cloned()
    }
}

/// Discovery returning fixed pools and recording queries.
#[derive(Default)]
pub struct FakeDiscovery {
    pub similar: Vec<Track>,
    pub playlists: Vec<Track>,
    pub search: Vec<Track>,
    pub calls: Mutex<Vec<String>>,
}

impl FakeDiscovery {
    pub fn calls(&self) -> Vec<String> {
        self.calls.lock().unwrap().clone()
    }
}

pub fn tracks(source: TrackSource, items: &[(&str, &str)]) -> Vec<Track> {
    items
        .iter()
        .map(|(a, t)| Track::new(*a, *t, source))
        .collect()
}

#[async_trait]
impl TrackDiscovery for FakeDiscovery {
    async fn similar_tracks(&self, seed: &str, _limit: usize) -> Vec<Track> {
        self.calls.lock().unwrap().push(format!("similar:{seed}"));
        self.similar.clone()
    }

    async fn playlist_tracks(&self, query: &str, _limit: usize) -> Vec<Track> {
        self.calls.lock().unwrap().push(format!("playlist:{query}"));
        self.playlists.clone()
    }

    async fn search_tracks(&self, query: &str, _limit: usize) -> Vec<Track> {
        self.calls.lock().unwrap().push(format!("search:{query}"));
        self.search.clone()
    }
}

// --- Bot-level doubles ------------------------------------------------------------------------

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use mumina_butler::audio::wakeword::{FrameScorer, StreamingDetector, WakeWordDetector};
use mumina_butler::bot::{Butler, ButlerDeps};
use mumina_butler::music::catalog::Catalog;
use mumina_butler::music::history::JsonHistoryStore;
use mumina_butler::music::recommender::{Recommender, RecommenderDeps};
use mumina_butler::services::search::{SearchResult, WebSearcher};
use mumina_butler::services::tts::TtsClient;
use mumina_butler::transport::fake::FakeTransport;
use mumina_butler::transport::{TransportEvent, User};
use rand::SeedableRng;
use tokio_util::sync::CancellationToken;

/// STT returning scripted transcripts in order ("" once exhausted).
#[derive(Default)]
pub struct FakeStt {
    pub transcripts: Mutex<VecDeque<String>>,
    pub calls: AtomicUsize,
}

impl FakeStt {
    pub fn push(&self, text: &str) {
        self.transcripts.lock().unwrap().push_back(text.to_string());
    }
}

#[async_trait]
impl mumina_butler::services::stt::SttClient for FakeStt {
    async fn transcribe(&self, _pcm: &[i16]) -> Result<String> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(self
            .transcripts
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or_default())
    }

    async fn health_check(&self) -> Result<()> {
        Ok(())
    }
}

/// TTS recording every synthesized text; returns 100 samples of value 1, after `delay`.
#[derive(Default)]
pub struct FakeTts {
    pub texts: Mutex<Vec<(String, Option<String>)>>,
    pub delay: Duration,
}

impl FakeTts {
    pub fn texts(&self) -> Vec<String> {
        self.texts
            .lock()
            .unwrap()
            .iter()
            .map(|(t, _)| t.clone())
            .collect()
    }

    pub fn spoke(&self, needle: &str) -> bool {
        self.texts().iter().any(|t| t.contains(needle))
    }
}

/// Samples the fake TTS returns.
pub const TTS_SAMPLE: i16 = 1;

#[async_trait]
impl TtsClient for FakeTts {
    async fn synthesize(&self, text: &str, voice: Option<&str>) -> Result<Vec<i16>> {
        self.texts
            .lock()
            .unwrap()
            .push((text.to_string(), voice.map(String::from)));
        if !self.delay.is_zero() {
            tokio::time::sleep(self.delay).await;
        }
        Ok(vec![TTS_SAMPLE; 100])
    }

    async fn list_voices(&self) -> Result<Vec<String>> {
        Ok(vec!["mieto_fi".into(), "Other_Voice".into()])
    }

    async fn health_check(&self) -> Result<()> {
        Ok(())
    }
}

/// Searcher with fixed results; never triggers automatic searches.
#[derive(Default)]
pub struct FakeSearcher {
    pub results: Vec<SearchResult>,
}

#[async_trait]
impl WebSearcher for FakeSearcher {
    fn should_search(&self, _prompt: &str) -> bool {
        false
    }

    async fn search(&self, _query: &str, max_results: usize) -> Result<Vec<SearchResult>> {
        Ok(self.results.iter().take(max_results).cloned().collect())
    }

    fn default_max_results(&self) -> usize {
        3
    }
}

/// PCM value that the marker scorer treats as "wake word".
pub const WAKE_SAMPLE: i16 = 1000;

/// Scores 1.0 for frames made entirely of [`WAKE_SAMPLE`].
pub struct MarkerScorer;

impl FrameScorer for MarkerScorer {
    fn score(&mut self, frame: &[i16]) -> Result<f32> {
        Ok(if frame.iter().all(|&s| s == WAKE_SAMPLE) {
            1.0
        } else {
            0.0
        })
    }

    fn reset(&mut self) {}
}

/// A real streaming detector over the marker scorer (`hey_jarvis` keywords).
pub fn marker_detector(consecutive_hits: u32) -> Arc<dyn WakeWordDetector> {
    Arc::new(StreamingDetector::new(
        || Ok(Box::new(MarkerScorer) as Box<dyn FrameScorer>),
        0.5,
        consecutive_hits,
        &["hey_jarvis".to_string()],
    ))
}

pub fn user(session: u16, name: &str) -> User {
    User {
        session_id: session,
        name: name.into(),
        channel_id: Some(1),
        is_bot: false,
    }
}

pub fn real_catalog() -> Catalog {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("data/music_catalog.toml");
    Catalog::from_toml_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Knobs for [`start_bot`].
pub struct BotOptions {
    pub decision: Option<Arc<FakeDecision>>,
    pub detector: Option<Arc<dyn WakeWordDetector>>,
    pub llm: FakeLlm,
    pub tts_delay: Duration,
    pub chime: Option<Vec<i16>>,
    pub search_results: Vec<SearchResult>,
    pub known_tracks: Vec<(&'static str, &'static str)>,
    pub tweak: Box<dyn FnOnce(&mut Config)>,
}

impl Default for BotOptions {
    fn default() -> Self {
        Self {
            decision: None,
            detector: None,
            llm: FakeLlm::default(),
            tts_delay: Duration::ZERO,
            chime: None,
            search_results: Vec::new(),
            known_tracks: vec![("hotel california", "Eagles - Hotel California")],
            tweak: Box::new(|_| {}),
        }
    }
}

/// A running bot over fakes.
pub struct TestBot {
    pub butler: Arc<Butler>,
    pub transport: Arc<FakeTransport>,
    pub stt: Arc<FakeStt>,
    pub tts: Arc<FakeTts>,
    pub llm: Arc<FakeLlm>,
    pub history: Arc<JsonHistoryStore>,
    pub cancel: CancellationToken,
    pub run: tokio::task::JoinHandle<mumina_butler::error::Result<()>>,
    pub _dir: tempfile::TempDir,
}

pub const WAIT: Duration = Duration::from_secs(5);

pub fn test_config(dir: &std::path::Path) -> Config {
    let mut cfg = config();
    cfg.audio.silence_threshold = Duration::from_millis(120);
    cfg.audio.poll_rate = Duration::from_millis(20);
    cfg.audio.min_audio_length = Duration::from_millis(40);
    cfg.mumina.reconnect_delay = Duration::from_millis(50);
    cfg.hourly_report_enabled = false;
    cfg.fast_audio.enabled = false;
    cfg.saysave_dir = dir.join("saysaves");
    cfg
}

/// Build the bot (not yet running) over fakes.
pub fn build_bot(opts: BotOptions) -> TestBot {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = test_config(dir.path());
    (opts.tweak)(&mut cfg);
    let transport = Arc::new(FakeTransport::new());
    let stt = Arc::new(FakeStt::default());
    let tts = Arc::new(FakeTts {
        delay: opts.tts_delay,
        ..Default::default()
    });
    let llm = Arc::new(opts.llm);
    let history = Arc::new(JsonHistoryStore::in_memory(50));
    let recommender = Arc::new(Recommender::with_rng(
        RecommenderDeps {
            catalog: Arc::new(real_catalog()),
            verifier: Arc::new(FakeVerifier::new(&opts.known_tracks)),
            discovery: Arc::new(FakeDiscovery::default()),
            history: history.clone(),
            llm: None,
        },
        cfg.recommender.clone(),
        rand::rngs::StdRng::seed_from_u64(3),
    ));
    let cancel = CancellationToken::new();
    let butler = Butler::new(
        cfg,
        ButlerDeps {
            transport: transport.clone(),
            stt: stt.clone(),
            tts: tts.clone(),
            llm: llm.clone(),
            searcher: Arc::new(FakeSearcher {
                results: opts.search_results,
            }),
            recommender,
            detector: opts.detector,
            decision: opts.decision.map(|d| d as _),
            chime: opts.chime,
        },
        cancel.clone(),
    );
    let run = tokio::spawn(async { Ok(()) });
    TestBot {
        butler,
        transport,
        stt,
        tts,
        llm,
        history,
        cancel,
        run,
        _dir: dir,
    }
}

/// Build and run the bot, waiting until it is connected.
pub async fn start_bot(opts: BotOptions) -> TestBot {
    let mut bot = build_bot(opts);
    let butler = bot.butler.clone();
    bot.run = tokio::spawn(async move { butler.run().await });
    assert!(
        bot.transport
            .wait_for(WAIT, |t| t.connect_count() > 0
                && mumina_butler::transport::MuminaTransport::is_connected(t))
            .await
    );
    bot
}

impl TestBot {
    pub async fn text(&self, from: &str, body: &str) {
        assert!(
            self.transport
                .emit(TransportEvent::TextMessage {
                    sender: user(9, from),
                    body: body.into()
                })
                .await
        );
    }

    pub async fn wait_chat(&self, needle: &str) -> bool {
        let needle = needle.to_string();
        self.transport
            .wait_for(WAIT, move |t| t.chats().iter().any(|c| c.contains(&needle)))
            .await
    }

    pub async fn wait_spoken(&self, needle: &str) -> bool {
        eventually(|| self.tts.spoke(needle)).await
    }

    pub async fn stop(self) -> mumina_butler::error::Result<()> {
        self.cancel.cancel();
        self.run.await.unwrap()
    }
}

/// Poll `condition` every 10 ms until it holds or [`WAIT`] passes.
pub async fn eventually(condition: impl Fn() -> bool) -> bool {
    let deadline = tokio::time::Instant::now() + WAIT;
    while tokio::time::Instant::now() < deadline {
        if condition() {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    condition()
}
