//! Production wiring: real Mumina transport, HTTP services, music catalog / history, wake word
//! models and the chime, all built from the validated [`Config`].

use std::sync::Arc;

use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

use super::{Butler, ButlerDeps};
use crate::audio::load_wav_file;
use crate::audio::oww::load_detector;
use crate::audio::wakeword::WakeWordDetector;
use crate::config::Config;
use crate::error::Result;
use crate::music::catalog::Catalog;
use crate::music::history::JsonHistoryStore;
use crate::music::recommender::{Recommender, RecommenderDeps};
use crate::music::verifier::CatalogApi;
use crate::services::decide::{DecisionClient, HttpDecisionClient};
use crate::services::llm::{LlmClient, OllamaClient};
use crate::services::search::DuckDuckGoSearcher;
use crate::services::stt::{HttpSttClient, SttClient};
use crate::services::tts::{HttpTtsClient, TtsClient};
use crate::transport::native::NativeTransport;

/// The wake word detector, or `None` (keyword fallback) when disabled or unloadable.
async fn wake_detector(config: &Config) -> Option<Arc<dyn WakeWordDetector>> {
    if !config.wakeword.enabled {
        info!("wake word models disabled; using transcript activation keywords");
        return None;
    }
    match load_detector(&config.wakeword).await {
        Ok(detector) => {
            info!(keywords = ?detector.keywords(), "wake word detector ready");
            Some(Arc::new(detector))
        }
        Err(err) => {
            warn!(%err, "wake word models unavailable; falling back to transcript activation keywords");
            None
        }
    }
}

async fn chime(config: &Config) -> Option<Vec<i16>> {
    let path = config.audio.chime_file.clone();
    match tokio::task::spawn_blocking(move || load_wav_file(&path)).await {
        Ok(Ok(pcm)) => Some(pcm),
        Ok(Err(err)) => {
            warn!(%err, "no activation chime");
            None
        }
        Err(err) => {
            warn!(%err, "chime loading task failed");
            None
        }
    }
}

/// Log (but tolerate) unreachable services at startup.
async fn check_services(stt: &dyn SttClient, tts: &dyn TtsClient, llm: &dyn LlmClient) {
    let checks = [
        ("STT", stt.health_check().await),
        ("TTS", tts.health_check().await),
        ("LLM", llm.health_check().await),
    ];
    for (name, result) in checks {
        match result {
            Ok(()) => info!(service = name, "service reachable"),
            Err(err) => warn!(service = name, %err, "service not reachable yet"),
        }
    }
}

/// Build the production bot.
pub async fn build(config: Config, cancel: CancellationToken) -> Result<Arc<Butler>> {
    let transport = Arc::new(NativeTransport::new(config.mumina.clone())?);
    let stt: Arc<dyn SttClient> = Arc::new(HttpSttClient::new(config.stt.clone())?);
    let tts: Arc<dyn TtsClient> = Arc::new(HttpTtsClient::new(config.tts.clone())?);
    let llm: Arc<dyn LlmClient> = Arc::new(OllamaClient::new(config.llm.clone())?);
    let searcher = Arc::new(DuckDuckGoSearcher::new(
        config.search.clone(),
        config.activation_keywords.clone(),
    )?);
    let decision: Option<Arc<dyn DecisionClient>> =
        HttpDecisionClient::from_config(&config.decision)?.map(|c| Arc::new(c) as _);
    check_services(stt.as_ref(), tts.as_ref(), llm.as_ref()).await;
    match &decision {
        Some(client) => match client.health_check().await {
            Ok(()) => info!(model = %config.decision.model, "decision model reachable"),
            Err(err) => warn!(%err, "decision model not reachable yet"),
        },
        None => info!("no DECISION_API_URL; vague commands use the built-in classifier"),
    }

    let rc = &config.recommender;
    let catalog = Arc::new(Catalog::load(&rc.catalog_file).await?);
    let api = Arc::new(CatalogApi::new(rc)?);
    let history = Arc::new(
        JsonHistoryStore::load(
            rc.history_file.clone(),
            rc.dislikes_file.clone(),
            rc.max_history,
        )
        .await,
    );
    info!(tracks = catalog.tracks.len(), "music catalog loaded");
    let recommender = Arc::new(Recommender::new(
        RecommenderDeps {
            catalog,
            verifier: api.clone(),
            discovery: api,
            history,
            llm: Some(llm.clone()),
        },
        rc.clone(),
    ));

    let deps = ButlerDeps {
        transport,
        stt,
        tts,
        llm,
        searcher,
        recommender,
        detector: wake_detector(&config).await,
        decision,
        chime: chime(&config).await,
    };
    Ok(Butler::new(config, deps, cancel))
}
