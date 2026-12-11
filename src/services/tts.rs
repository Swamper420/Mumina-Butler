//! Text-to-speech: `POST /api/v1/tts` returning audio (WAV decoded natively; other formats
//! through an optional `ffmpeg` fallback), `GET /api/v1/voices`, `GET /health`.

use std::process::Stdio;

use async_trait::async_trait;
use serde::Serialize;
use serde_json::Value;
use tokio::io::AsyncWriteExt;

use super::{http_client, http_error};
use crate::audio::{SAMPLE_RATE, decode_wav};
use crate::config::TtsConfig;
use crate::error::{ButlerError, Result};

const SERVICE: &str = "TTS";

#[async_trait]
pub trait TtsClient: Send + Sync {
    /// Synthesize `text` with `voice` (or the configured default) as 48 kHz mono PCM.
    async fn synthesize(&self, text: &str, voice: Option<&str>) -> Result<Vec<i16>>;
    /// Voice ids offered by the service.
    async fn list_voices(&self) -> Result<Vec<String>>;
    async fn health_check(&self) -> Result<()>;
}

/// Remove control characters and surrounding whitespace before sending text to TTS.
#[must_use]
pub fn sanitize_tts_text(text: &str) -> String {
    text.chars()
        .filter(|c| !c.is_control() || *c == ' ')
        .collect::<String>()
        .trim()
        .to_string()
}

/// Extract voice ids from `{"voices": [...]}` or a bare list of strings / `{"voice_id": ..}`.
#[must_use]
pub fn parse_voice_list(body: &Value) -> Vec<String> {
    let items = match body {
        Value::Object(map) => map.get("voices").and_then(Value::as_array),
        Value::Array(items) => Some(items),
        _ => None,
    };
    let mut ids: Vec<String> = items
        .into_iter()
        .flatten()
        .filter_map(|v| match v {
            Value::String(s) => Some(s.clone()),
            Value::Object(o) => o.get("voice_id").and_then(Value::as_str).map(String::from),
            _ => None,
        })
        .collect();
    ids.sort();
    ids.dedup();
    ids
}

#[derive(Serialize)]
struct TtsRequest<'a> {
    text: &'a str,
    voice: &'a str,
    language: &'a str,
    speed: f32,
    num_step: u32,
    guidance_scale: f32,
    response_format: &'a str,
    seed: i64,
}

pub struct HttpTtsClient {
    client: reqwest::Client,
    config: TtsConfig,
}

impl HttpTtsClient {
    pub fn new(config: TtsConfig) -> Result<Self> {
        Ok(Self {
            client: http_client(SERVICE, config.timeout)?,
            config,
        })
    }
}

#[async_trait]
impl TtsClient for HttpTtsClient {
    async fn synthesize(&self, text: &str, voice: Option<&str>) -> Result<Vec<i16>> {
        let text = sanitize_tts_text(text);
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let request = TtsRequest {
            text: &text,
            voice: voice.unwrap_or(&self.config.voice),
            language: &self.config.language,
            speed: self.config.speed,
            num_step: self.config.num_step,
            guidance_scale: self.config.guidance_scale,
            response_format: &self.config.response_format,
            seed: self.config.seed,
        };
        let bytes = self
            .client
            .post(format!("{}/api/v1/tts", self.config.api_url))
            .json(&request)
            .send()
            .await
            .and_then(reqwest::Response::error_for_status)
            .map_err(|e| http_error(SERVICE, e))?
            .bytes()
            .await
            .map_err(|e| http_error(SERVICE, e))?;
        if bytes.is_empty() {
            return Err(ButlerError::service(SERVICE, "empty audio response"));
        }
        if bytes.starts_with(b"RIFF") || self.config.response_format == "wav" {
            let owned = bytes.to_vec();
            return tokio::task::spawn_blocking(move || decode_wav(&owned))
                .await
                .map_err(|e| ButlerError::Audio(format!("WAV decode task: {e}")))?;
        }
        decode_with_ffmpeg(&bytes).await
    }

    async fn list_voices(&self) -> Result<Vec<String>> {
        let body: Value = self
            .client
            .get(format!("{}/api/v1/voices", self.config.api_url))
            .send()
            .await
            .and_then(reqwest::Response::error_for_status)
            .map_err(|e| http_error(SERVICE, e))?
            .json()
            .await
            .map_err(|e| http_error(SERVICE, e))?;
        Ok(parse_voice_list(&body))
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

/// Fallback for non-WAV `TTS_RESPONSE_FORMAT`s: let `ffmpeg` produce 48 kHz mono s16le.
async fn decode_with_ffmpeg(audio: &[u8]) -> Result<Vec<i16>> {
    let rate = SAMPLE_RATE.to_string();
    let mut child = tokio::process::Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-i", "pipe:0"])
        .args(["-f", "s16le", "-ar", &rate, "-ac", "1", "pipe:1"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| ButlerError::Audio(format!("ffmpeg is needed for non-WAV TTS audio: {e}")))?;
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| ButlerError::Audio("ffmpeg stdin unavailable".into()))?;
    let input = audio.to_vec();
    let writer = tokio::spawn(async move {
        let _ = stdin.write_all(&input).await;
    });
    let output = child.wait_with_output().await?;
    let _ = writer.await;
    if !output.status.success() || output.stdout.is_empty() {
        return Err(ButlerError::Audio(format!(
            "ffmpeg conversion failed ({})",
            output.status
        )));
    }
    Ok(output
        .stdout
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| i16::from_le_bytes(*b))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn sanitizes_control_characters() {
        assert_eq!(sanitize_tts_text("  hei\u{0007} maailma\n "), "hei maailma");
        assert_eq!(sanitize_tts_text("\u{0000}"), "");
    }

    #[test]
    fn parses_voice_lists() {
        let body = json!({"voices": [{"voice_id": "b"}, "a", {"name": "x"}, "a"]});
        assert_eq!(parse_voice_list(&body), vec!["a", "b"]);
        assert_eq!(parse_voice_list(&json!(["z"])), vec!["z"]);
        assert!(parse_voice_list(&json!({"other": 1})).is_empty());
    }
}
