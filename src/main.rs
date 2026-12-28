//! Mumina Butler entry point: config, logging, signal handling and exit codes.
//!
//! Exit codes: `0` clean shutdown (SIGINT / SIGTERM), `2` fatal configuration or connection
//! error (systemd `RestartPreventExitStatus=2`), `1` anything else.

use std::process::ExitCode;

use anyhow::Context;
use mumina_butler::bot::setup;
use mumina_butler::config::Config;
use mumina_butler::error::ButlerError;
use tokio_util::sync::CancellationToken;
use tracing::{error, info};
use tracing_subscriber::EnvFilter;

fn init_tracing() {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .init();
}

/// Cancel `token` on SIGINT or SIGTERM.
async fn shutdown_signal(token: CancellationToken) -> anyhow::Result<()> {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let mut term = signal(SignalKind::terminate()).context("installing SIGTERM handler")?;
        tokio::select! {
            r = tokio::signal::ctrl_c() => r.context("waiting for SIGINT")?,
            _ = term.recv() => {}
        }
    }
    #[cfg(not(unix))]
    tokio::signal::ctrl_c()
        .await
        .context("waiting for Ctrl+C")?;
    info!("shutdown requested");
    token.cancel();
    Ok(())
}

async fn run() -> Result<(), ButlerError> {
    let config = Config::from_env()?;
    info!(server = config.mumina.server_address(), user = %config.mumina.username,
          channel = %config.mumina.target_channel, "starting Mumina Butler");
    let cancel = CancellationToken::new();
    let token = cancel.clone();
    let signals = tokio::spawn(async move {
        if let Err(err) = shutdown_signal(token).await {
            error!(err = %format!("{err:#}"), "signal handling unavailable");
        }
    });
    let butler = setup::build(config, cancel.clone()).await?;
    let result = butler.run().await;
    signals.abort();
    result
}

fn main() -> ExitCode {
    init_tracing();
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(err) => {
            error!(%err, "cannot start the async runtime");
            return ExitCode::FAILURE;
        }
    };
    match runtime.block_on(run()) {
        Ok(()) => {
            info!("stopped");
            ExitCode::SUCCESS
        }
        Err(err) => {
            error!(%err, fatal = err.is_fatal(), "exiting");
            ExitCode::from(err.exit_code())
        }
    }
}
