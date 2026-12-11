//! Speech-to-text: `POST /api/v1/transcribe` (multipart WAV) on an external Whisper-style API.

use async_trait::async_trait;
use reqwest::multipart::{Form, Part};
use serde::Deserialize;

use super::{http_client, http_error};
use crate::audio::{SAMPLE_RATE, encode_wav};
use crate::config::SttConfig;
use crate::error::{ButlerError, Result};

const SERVICE: &str = "STT";

#[async_trait]
pub trait SttClient: Send + Sync {
    /// Transcribe 48 kHz mono PCM. Returns the trimmed text (empty when nothing was said).
    async fn transcribe(&self, pcm: &[i16]) -> Result<String>;
    /// `GET /health`: `Ok` when the service answers 200.
    async fn health_check(&self) -> Result<()>;
}

pub struct HttpSttClient {
    client: reqwest::Client,
    config: SttConfig,
}

#[derive(Deserialize)]
struct TranscribeResponse {
    #[serde(default)]
    text: Option<String>,
}

impl HttpSttClient {
    pub fn new(config: SttConfig) -> Result<Self> {
        Ok(Self {
            client: http_client(SERVICE, config.timeout)?,
            config,
        })
    }

    fn form(&self, wav: Vec<u8>) -> Result<Form> {
        let file = Part::bytes(wav)
            .file_name("audio.wav")
            .mime_str("audio/wav")
            .map_err(|e| http_error(SERVICE, e))?;
        let flag = |b: bool| if b { "true" } else { "false" };
        let mut form = Form::new()
            .part("file", file)
            .text("beam_size", self.config.beam_size.to_string())
            .text("vad_filter", flag(self.config.vad_filter))
            .text("word_timestamps", flag(self.config.word_timestamps));
        if let Some(prompt) = &self.config.initial_prompt {
            form = form.text("initial_prompt", prompt.clone());
        }
        Ok(form)
    }
}

#[async_trait]
impl SttClient for HttpSttClient {
    async fn transcribe(&self, pcm: &[i16]) -> Result<String> {
        if pcm.is_empty() {
            return Ok(String::new());
        }
        let samples = pcm.to_vec();
        let wav = tokio::task::spawn_blocking(move || encode_wav(&samples, SAMPLE_RATE))
            .await
            .map_err(|e| ButlerError::Audio(format!("WAV encode task: {e}")))??;
        let response = self
            .client
            .post(format!("{}/api/v1/transcribe", self.config.api_url))
            .multipart(self.form(wav)?)
            .send()
            .await
            .and_then(reqwest::Response::error_for_status)
            .map_err(|e| http_error(SERVICE, e))?;
        let body: TranscribeResponse = response.json().await.map_err(|e| http_error(SERVICE, e))?;
        Ok(body.text.unwrap_or_default().trim().to_string())
    }

    async fn health_check(&self) -> Result<()> {
        self.client
            .get(format!("{}/health", self.config.api_url))
            .send()
            .await
            .and_then(reqwest::Response::error_for_status)
            .map(|_| ())
            .map_err(|e| http_error(SERVICE, e))
    }
}
