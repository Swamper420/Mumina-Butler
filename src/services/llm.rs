//! LLM chat completions via Ollama `/api/chat`: streaming and single-shot, `think` control
//! (with automatic retry without it for models that reject the parameter) and reasoning-tag
//! stripping on everything returned.

use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};

use async_trait::async_trait;
use bytes::Bytes;
use futures::{Stream, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::think::{ThinkingFilter, strip_thinking};
use super::{http_client, http_error};
use crate::config::{LlmConfig, ThinkSetting};
use crate::error::{ButlerError, Result};

const SERVICE: &str = "LLM";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".into(),
            content: content.into(),
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".into(),
            content: content.into(),
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: "assistant".into(),
            content: content.into(),
        }
    }
}

/// One chat completion request. `None` fields fall back to the configured defaults.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ChatRequest {
    pub messages: Vec<ChatMessage>,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    /// Per-call thinking override (e.g. `Disabled` for structured / DJ calls).
    pub think: Option<ThinkSetting>,
    /// Ollama `format`: `"json"` or a JSON schema for structured output.
    pub format: Option<Value>,
    pub stop: Vec<String>,
}

impl ChatRequest {
    #[must_use]
    pub fn new(messages: Vec<ChatMessage>) -> Self {
        Self {
            messages,
            ..Self::default()
        }
    }
}

/// Visible (thinking-free) reply text, chunk by chunk.
pub type TokenStream = Pin<Box<dyn Stream<Item = Result<String>> + Send>>;

#[async_trait]
pub trait LlmClient: Send + Sync {
    /// Stream the reply; reasoning blocks are already filtered out.
    async fn chat_stream(&self, request: ChatRequest) -> Result<TokenStream>;
    /// The complete reply with reasoning blocks stripped.
    async fn chat(&self, request: ChatRequest) -> Result<String>;
    /// `Ok` when the server answers.
    async fn health_check(&self) -> Result<()>;
    /// Whether the default request asks the model not to think.
    fn thinking_disabled(&self) -> bool;
}

pub struct OllamaClient {
    client: reqwest::Client,
    probe: reqwest::Client,
    config: LlmConfig,
    /// Cleared once the model answers HTTP 400 to a request carrying `think`.
    think_supported: AtomicBool,
    /// Cleared once the runner rejects `format` (e.g. llama.cpp grammar sampler failure).
    format_supported: AtomicBool,
}

impl OllamaClient {
    pub fn new(config: LlmConfig) -> Result<Self> {
        Ok(Self {
            client: http_client(SERVICE, config.timeout)?,
            probe: http_client(SERVICE, config.connect_timeout)?,
            config,
            think_supported: AtomicBool::new(true),
            format_supported: AtomicBool::new(true),
        })
    }

    /// Build the `/api/chat` payload (pure; exposed for tests).
    #[must_use]
    pub fn build_payload(&self, request: &ChatRequest, stream: bool) -> Value {
        let c = &self.config;
        let think = request.think.clone().unwrap_or_else(|| c.think.clone());
        let max_tokens = request.max_tokens.unwrap_or(c.max_tokens);
        let num_predict = match think {
            ThinkSetting::Disabled => max_tokens,
            _ => max_tokens + c.think_buffer,
        };
        let mut options = Map::new();
        options.insert("num_predict".into(), json!(num_predict));
        options.insert("num_ctx".into(), json!(c.context_size));
        options.insert(
            "temperature".into(),
            json!(request.temperature.unwrap_or(c.temperature)),
        );
        options.insert("top_k".into(), json!(c.top_k));
        options.insert("top_p".into(), json!(c.top_p));
        options.insert("repeat_penalty".into(), json!(c.repeat_penalty));
        options.insert("repeat_last_n".into(), json!(c.repeat_last_n));
        if !request.stop.is_empty() {
            options.insert("stop".into(), json!(request.stop));
        }
        let mut payload = json!({
            "model": c.model,
            "messages": request.messages,
            "stream": stream,
            "keep_alive": c.keep_alive,
            "options": options,
        });
        // Only send `think` to disable it or pick a level; skip it for models that reject it.
        if self.think_supported.load(Ordering::Relaxed) {
            match think {
                ThinkSetting::Disabled => payload["think"] = json!(false),
                ThinkSetting::Level(level) => payload["think"] = json!(level),
                ThinkSetting::Enabled => {}
            }
        }
        if self.format_supported.load(Ordering::Relaxed)
            && let Some(format) = &request.format
        {
            payload["format"] = format.clone();
        }
        payload
    }

    async fn post(&self, mut payload: Value) -> Result<reqwest::Response> {
        let url = format!("{}/api/chat", self.config.host);
        loop {
            let response = self
                .client
                .post(&url)
                .json(&payload)
                .send()
                .await
                .map_err(|e| http_error(SERVICE, e))?;
            if response.status() != reqwest::StatusCode::BAD_REQUEST {
                return response
                    .error_for_status()
                    .map_err(|e| http_error(SERVICE, e));
            }
            let body = response.text().await.unwrap_or_default();
            let lower = body.to_lowercase();
            let has_format = payload.get("format").is_some();
            let has_think = payload.get("think").is_some();
            let mentions_think = lower.contains("think");
            let mentions_format = lower.contains("sampler")
                || lower.contains("grammar")
                || lower.contains("format")
                || lower.contains("schema");
            if has_format && (mentions_format || !mentions_think) {
                tracing::warn!(
                    error = %body.trim(),
                    "model rejected the `format` parameter; retrying without it"
                );
                self.format_supported.store(false, Ordering::Relaxed);
                if let Some(obj) = payload.as_object_mut() {
                    obj.remove("format");
                }
                continue;
            }
            if has_think {
                tracing::warn!(
                    error = %body.trim(),
                    "model rejected the `think` parameter; retrying without it"
                );
                self.think_supported.store(false, Ordering::Relaxed);
                if let Some(obj) = payload.as_object_mut() {
                    obj.remove("think");
                }
                continue;
            }
            return Err(ButlerError::service(
                SERVICE,
                format!("HTTP 400 Bad Request: {}", body.trim()),
            ));
        }
    }
}

#[derive(Deserialize)]
struct ChatChunk {
    #[serde(default)]
    message: Option<ChunkMessage>,
    #[serde(default)]
    error: Option<String>,
}

#[derive(Deserialize)]
struct ChunkMessage {
    #[serde(default)]
    content: String,
}

/// Parse one NDJSON line of an Ollama stream into its answer text (`message.content`;
/// `message.thinking` is deliberately ignored).
fn parse_stream_line(line: &[u8]) -> Result<Option<String>> {
    let line = std::str::from_utf8(line).unwrap_or_default().trim();
    if line.is_empty() {
        return Ok(None);
    }
    let Ok(chunk) = serde_json::from_str::<ChatChunk>(line) else {
        return Ok(None);
    };
    if let Some(error) = chunk.error {
        return Err(ButlerError::service(SERVICE, error));
    }
    Ok(chunk.message.map(|m| m.content).filter(|c| !c.is_empty()))
}

struct StreamState {
    body: Pin<Box<dyn Stream<Item = reqwest::Result<Bytes>> + Send>>,
    line: Vec<u8>,
    filter: ThinkingFilter,
    pending: VecDeque<Result<String>>,
    done: bool,
}

impl StreamState {
    fn push_line(&mut self, line: &[u8]) {
        match parse_stream_line(line) {
            Ok(Some(token)) => {
                let visible = self.filter.feed(&token);
                if !visible.is_empty() {
                    self.pending.push_back(Ok(visible));
                }
            }
            Ok(None) => {}
            Err(err) => {
                self.pending.push_back(Err(err));
                self.done = true;
            }
        }
    }

    fn push_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            if b == b'\n' {
                let line = std::mem::take(&mut self.line);
                self.push_line(&line);
            } else {
                self.line.push(b);
            }
        }
    }

    fn finish(&mut self) {
        let line = std::mem::take(&mut self.line);
        self.push_line(&line);
        let tail = self.filter.flush();
        if !tail.is_empty() {
            self.pending.push_back(Ok(tail));
        }
        self.done = true;
    }
}

#[async_trait]
impl LlmClient for OllamaClient {
    async fn chat_stream(&self, request: ChatRequest) -> Result<TokenStream> {
        let response = self.post(self.build_payload(&request, true)).await?;
        let body = response.bytes_stream();
        let state = StreamState {
            body: Box::pin(body),
            line: Vec::new(),
            filter: ThinkingFilter::new(),
            pending: VecDeque::new(),
            done: false,
        };
        let stream = futures::stream::unfold(state, |mut st| async move {
            loop {
                if let Some(item) = st.pending.pop_front() {
                    return Some((item, st));
                }
                if st.done {
                    return None;
                }
                match st.body.next().await {
                    Some(Ok(chunk)) => st.push_bytes(&chunk),
                    Some(Err(e)) => {
                        st.done = true;
                        return Some((Err(http_error(SERVICE, e)), st));
                    }
                    None => st.finish(),
                }
            }
        });
        Ok(Box::pin(stream))
    }

    async fn chat(&self, request: ChatRequest) -> Result<String> {
        let response = self.post(self.build_payload(&request, false)).await?;
        let body: Value = response.json().await.map_err(|e| http_error(SERVICE, e))?;
        if let Some(error) = body.get("error").and_then(Value::as_str) {
            return Err(ButlerError::service(SERVICE, error));
        }
        let content = body
            .pointer("/message/content")
            .and_then(Value::as_str)
            .unwrap_or_default();
        Ok(strip_thinking(content))
    }

    async fn health_check(&self) -> Result<()> {
        self.probe
            .get(format!("{}/api/tags", self.config.host))
            .send()
            .await
            .and_then(reqwest::Response::error_for_status)
            .map(|_| ())
            .map_err(|e| http_error(SERVICE, e))
    }

    fn thinking_disabled(&self) -> bool {
        self.config.think == ThinkSetting::Disabled
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn client(think: ThinkSetting) -> OllamaClient {
        let mut config = crate::config::Config::from_lookup(|_| None)
            .expect("defaults")
            .llm;
        config.think = think;
        OllamaClient::new(config).expect("client")
    }

    #[test]
    fn payload_carries_options_and_think_control() {
        let c = client(ThinkSetting::Disabled);
        let mut req = ChatRequest::new(vec![ChatMessage::user("hi")]);
        req.max_tokens = Some(100);
        req.stop = vec!["\n".into()];
        let p = c.build_payload(&req, true);
        assert_eq!(p["think"], json!(false));
        assert_eq!(p["options"]["num_predict"], json!(100));
        assert_eq!(p["options"]["top_k"], json!(50));
        assert_eq!(p["options"]["stop"], json!(["\n"]));
        assert_eq!(p["stream"], json!(true));
        assert_eq!(p["messages"][0]["role"], json!("user"));

        let c = client(ThinkSetting::Enabled);
        let p = c.build_payload(&req, false);
        assert!(p.get("think").is_none());
        assert_eq!(p["options"]["num_predict"], json!(100 + 1024));

        req.think = Some(ThinkSetting::Level("low".into()));
        req.format = Some(json!("json"));
        let p = c.build_payload(&req, false);
        assert_eq!(p["think"], json!("low"));
        assert_eq!(p["format"], json!("json"));
    }

    #[test]
    fn parses_stream_lines() {
        assert_eq!(
            parse_stream_line(br#"{"message":{"role":"assistant","content":"Hi"},"done":false}"#)
                .expect("ok"),
            Some("Hi".into())
        );
        assert_eq!(
            parse_stream_line(br#"{"message":{"content":"","thinking":"hmm"}}"#).expect("ok"),
            None
        );
        assert!(parse_stream_line(br#"{"error":"model not found"}"#).is_err());
        assert_eq!(parse_stream_line(b"garbage").expect("ok"), None);
    }
}
