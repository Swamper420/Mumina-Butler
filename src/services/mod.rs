//! Clients for the external services the butler talks to over HTTP. Each sits behind a trait
//! so bot logic can be tested without any server running.

pub mod decide;
pub mod llm;
pub mod search;
pub mod stt;
pub mod think;
pub mod tts;

use std::time::Duration;

use crate::error::{ButlerError, Result};

/// Generic client name sent to services that ask for one.
pub const USER_AGENT: &str = concat!("MuminaButler/", env!("CARGO_PKG_VERSION"));

/// Build a `reqwest` client on rustls/ring (the same TLS stack Mumina uses).
pub fn http_client(service: &'static str, timeout: Duration) -> Result<reqwest::Client> {
    // Installing twice is harmless: the first provider wins. `ring` (like Mumina itself) builds
    // without the NASM/Perl toolchain `aws-lc-rs` needs; its PQ deprecation note is accepted.
    #[allow(deprecated)]
    let _ = rustls::crypto::ring::default_provider().install_default();
    reqwest::Client::builder()
        .timeout(timeout)
        .user_agent(USER_AGENT)
        .build()
        .map_err(|e| ButlerError::service(service, format!("HTTP client init failed: {e}")))
}

/// Map a `reqwest` failure into a service error.
pub(crate) fn http_error(service: &'static str, err: reqwest::Error) -> ButlerError {
    ButlerError::service(service, err)
}
