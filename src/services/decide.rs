//! Decision model client: one short, schema-constrained answer from an OpenAI-compatible
//! server (llama.cpp `POST /v1/chat/completions`).

use async_trait::async_trait;
use serde_json::{Value, json};

use super::{http_client, http_error};
use crate::config::DecisionConfig;
use crate::error::{ButlerError, Result};

const SERVICE: &str = "decision model";

/// Hard cap on the answer. Always sent: the model can repeat itself forever without one.
const MAX_TOKENS: u32 = 200;

#[async_trait]
pub trait DecisionClient: Send + Sync {
    /// The model's JSON answer to `user` under the instructions in `system`, following `schema`.
    /// Keep `system` constant between calls so the server can reuse its prompt cache.
    async fn decide(&self, system: &str, user: &str, schema: &Value) -> Result<String>;
    /// `Ok` when the server answers.
    async fn health_check(&self) -> Result<()>;
}

pub struct HttpDecisionClient {
    client: reqwest::Client,
    url: String,
    model: String,
}

impl HttpDecisionClient {
    /// `None` when no `DECISION_API_URL` is configured.
    pub fn from_config(config: &DecisionConfig) -> Result<Option<Self>> {
        let Some(url) = config.url.clone() else {
            return Ok(None);
        };
        Ok(Some(Self {
            client: http_client(SERVICE, config.timeout)?,
            url,
            model: config.model.clone(),
        }))
    }

    fn payload(&self, system: &str, user: &str, schema: &Value) -> Value {
        json!({
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": false,
            "temperature": 0,
            "max_tokens": MAX_TOKENS,
            "cache_prompt": true,
            "chat_template_kwargs": {"enable_thinking": false},
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "decision", "strict": true, "schema": schema},
            },
        })
    }
}

#[async_trait]
impl DecisionClient for HttpDecisionClient {
    async fn decide(&self, system: &str, user: &str, schema: &Value) -> Result<String> {
        let body: Value = self
            .client
            .post(format!("{}/v1/chat/completions", self.url))
            .json(&self.payload(system, user, schema))
            .send()
            .await
            .and_then(reqwest::Response::error_for_status)
            .map_err(|e| http_error(SERVICE, e))?
            .json()
            .await
            .map_err(|e| http_error(SERVICE, e))?;
        body.pointer("/choices/0/message/content")
            .and_then(Value::as_str)
            .filter(|c| !c.trim().is_empty())
            .map(str::to_string)
            .ok_or_else(|| ButlerError::service(SERVICE, "reply without content"))
    }

    async fn health_check(&self) -> Result<()> {
        self.client
            .get(format!("{}/v1/models", self.url))
            .send()
            .await
            .and_then(reqwest::Response::error_for_status)
            .map(|_| ())
            .map_err(|e| http_error(SERVICE, e))
    }
}
