//! Typed accessors over environment variables.

use std::path::PathBuf;
use std::str::FromStr;
use std::time::Duration;

use crate::error::{ButlerError, Result};

/// Typed accessors over a key lookup. Empty values count as unset.
pub struct Env<'a> {
    pub lookup: &'a dyn Fn(&str) -> Option<String>,
}

impl Env<'_> {
    pub fn optional(&self, key: &str) -> Option<String> {
        (self.lookup)(key)
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
    }

    pub fn string(&self, key: &str, default: &str) -> String {
        self.optional(key).unwrap_or_else(|| default.to_string())
    }

    pub fn url(&self, key: &str, default: &str) -> String {
        self.string(key, default).trim_end_matches('/').to_string()
    }

    pub fn path(&self, key: &str, default: &str) -> PathBuf {
        PathBuf::from(self.string(key, default))
    }

    pub fn list(&self, key: &str, default: &str, separator: char) -> Vec<String> {
        self.string(key, default)
            .split(separator)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect()
    }

    pub fn parse<T: FromStr>(&self, key: &str, default: T) -> Result<T>
    where
        T::Err: std::fmt::Display,
    {
        match self.optional(key) {
            None => Ok(default),
            Some(raw) => raw
                .parse()
                .map_err(|e| ButlerError::FatalConfig(format!("{key}='{raw}': {e}"))),
        }
    }

    pub fn boolean(&self, key: &str, default: bool) -> Result<bool> {
        match self.optional(key).map(|v| v.to_lowercase()) {
            None => Ok(default),
            Some(v) if matches!(v.as_str(), "true" | "1" | "yes" | "on") => Ok(true),
            Some(v) if matches!(v.as_str(), "false" | "0" | "no" | "off") => Ok(false),
            Some(v) => Err(ButlerError::FatalConfig(format!(
                "{key} must be true or false, got '{v}'"
            ))),
        }
    }

    pub fn seconds(&self, key: &str, default: f64) -> Result<Duration> {
        let secs: f64 = self.parse(key, default)?;
        if !secs.is_finite() || secs < 0.0 {
            return Err(ButlerError::FatalConfig(format!(
                "{key} must be a non-negative number of seconds"
            )));
        }
        Ok(Duration::from_secs_f64(secs))
    }
}
