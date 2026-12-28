//! Decision model settings (`DECISION_*`): the model that maps vague commands to actions.

use std::time::Duration;

use super::env::Env;
use crate::error::{ButlerError, Result};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecisionConfig {
    /// Base URL of an OpenAI-compatible server (without `/v1`); `None` turns the model off.
    pub url: Option<String>,
    pub model: String,
    /// Commands fall back to the built-in classifier when the model takes longer than this.
    pub timeout: Duration,
}

impl DecisionConfig {
    pub(super) fn from_env(env: &Env<'_>) -> Result<Self> {
        let url = env.optional("DECISION_API_URL").map(|u| {
            let u = u.trim_end_matches('/');
            u.strip_suffix("/v1").unwrap_or(u).to_string()
        });
        let timeout = env.seconds("DECISION_TIMEOUT", 6.0)?;
        if timeout.is_zero() {
            return Err(ButlerError::FatalConfig(
                "DECISION_TIMEOUT must be positive".into(),
            ));
        }
        Ok(Self {
            url,
            model: env.string("DECISION_MODEL", "jeffan-q5"),
            timeout,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load(url: &str, timeout: &str) -> Result<DecisionConfig> {
        DecisionConfig::from_env(&Env {
            lookup: &|key| match key {
                "DECISION_API_URL" => Some(url.to_string()),
                "DECISION_TIMEOUT" => Some(timeout.to_string()),
                _ => None,
            },
        })
    }

    #[test]
    fn url_is_optional_and_normalized() {
        assert_eq!(load("", "").expect("off").url, None);
        for url in [
            "http://h:1",
            "http://h:1/",
            "http://h:1/v1",
            "http://h:1/v1/",
        ] {
            assert_eq!(
                load(url, "2").expect("url").url.as_deref(),
                Some("http://h:1")
            );
        }
        assert!(load("http://h", "0").is_err());
    }
}
