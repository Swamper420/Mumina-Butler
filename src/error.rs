//! Domain errors, split into **fatal** (retrying cannot help: exit code 2) and **transient**
//! (log, back off, reconnect / retry later).

use thiserror::Error;

/// Process exit status for fatal errors. `mumina-butler.service` sets
/// `RestartPreventExitStatus=2` so systemd does not restart-loop on bad configuration.
pub const EXIT_FATAL: u8 = 2;

pub type Result<T, E = ButlerError> = std::result::Result<T, E>;

#[derive(Debug, Error)]
pub enum ButlerError {
    /// Invalid or inconsistent configuration (`.env` / environment).
    #[error("invalid configuration: {0}")]
    FatalConfig(String),
    /// The server refused us in a way only a configuration change can fix: no account
    /// or a bad invite, certificate pin mismatch / unknown certificate, unknown target channel.
    #[error("cannot connect to Mumina: {0}")]
    FatalConnection(String),
    /// Network / server trouble that may go away on its own (disconnects, timeouts).
    #[error("transport error: {0}")]
    Transport(String),
    /// An external HTTP service (STT, TTS, Ollama, search, music catalogs) failed.
    #[error("{service} error: {message}")]
    Service {
        service: &'static str,
        message: String,
    },
    #[error("audio error: {0}")]
    Audio(String),
    #[error("wake word error: {0}")]
    WakeWord(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

impl ButlerError {
    /// Shorthand for a [`ButlerError::Service`] error.
    pub fn service(service: &'static str, message: impl std::fmt::Display) -> Self {
        Self::Service {
            service,
            message: message.to_string(),
        }
    }

    /// Whether retrying without a configuration change is pointless.
    #[must_use]
    pub const fn is_fatal(&self) -> bool {
        matches!(self, Self::FatalConfig(_) | Self::FatalConnection(_))
    }

    /// Process exit code for this error when it ends the bot.
    #[must_use]
    pub const fn exit_code(&self) -> u8 {
        if self.is_fatal() { EXIT_FATAL } else { 1 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fatal_errors_map_to_exit_code_two() {
        assert!(ButlerError::FatalConfig("x".into()).is_fatal());
        assert!(ButlerError::FatalConnection("pin".into()).is_fatal());
        assert_eq!(ButlerError::FatalConfig("x".into()).exit_code(), EXIT_FATAL);
        assert!(!ButlerError::Transport("gone".into()).is_fatal());
        assert_eq!(ButlerError::service("stt", "timeout").exit_code(), 1);
    }
}
