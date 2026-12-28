//! The bot orchestrator: the shared [`Butler`] context every command works on, the reconnect
//! supervisor (transient errors back off and retry, fatal ones end the run for exit code 2)
//! and task supervision (speech worker, audio pipeline, hourly report, reminders) under one
//! cancellation token.

pub mod audio_pipeline;
pub mod fast_audio;
pub mod scheduler;
pub mod setup;
pub mod speech;
pub mod state;

use std::sync::{Arc, LazyLock, Mutex};

use regex::Regex;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tracing::{debug, error, info, warn};

use self::audio_pipeline::PipelineEvent;
use self::speech::Speech;
use self::state::{BotState, format_uptime};
use crate::audio::wakeword::WakeWordDetector;
use crate::brain::Brain;
use crate::commands::intent::{TwoTierClassifier, VoiceIntentClassifier};
use crate::commands::router::{CommandContext, DecisionRouter};
use crate::config::Config;
use crate::error::Result;
use crate::music::MusicCommand;
use crate::music::recommender::{Recommendation, Recommender};
use crate::services::decide::DecisionClient;
use crate::services::llm::LlmClient;
use crate::services::search::WebSearcher;
use crate::services::stt::SttClient;
use crate::services::tts::TtsClient;
use crate::transport::{MuminaTransport, MusicDelivery, TransportEvent, User};
use crate::util::lock;

/// Queue depth between the transport and the audio pipeline.
const PIPELINE_QUEUE: usize = 512;

/// External collaborators of the bot (real clients in production, fakes in tests).
pub struct ButlerDeps {
    pub transport: Arc<dyn MuminaTransport>,
    pub stt: Arc<dyn SttClient>,
    pub tts: Arc<dyn TtsClient>,
    pub llm: Arc<dyn LlmClient>,
    pub searcher: Arc<dyn WebSearcher>,
    pub recommender: Arc<Recommender>,
    /// `None`: transcript `ACTIVATION_KEYWORDS` fallback mode.
    pub detector: Option<Arc<dyn WakeWordDetector>>,
    /// The model that understands vague commands; `None`: only the two-tier classifier.
    pub decision: Option<Arc<dyn DecisionClient>>,
    /// Activation chime, 48 kHz mono.
    pub chime: Option<Vec<i16>>,
}

/// Shared bot context.
pub struct Butler {
    pub config: Arc<Config>,
    pub transport: Arc<dyn MuminaTransport>,
    pub state: Arc<BotState>,
    pub speech: Arc<Speech>,
    pub brain: Arc<Brain>,
    pub stt: Arc<dyn SttClient>,
    pub recommender: Arc<Recommender>,
    pub classifier: Arc<dyn VoiceIntentClassifier>,
    decision: Option<Arc<dyn DecisionClient>>,
    pub detector: Option<Arc<dyn WakeWordDetector>>,
    /// Activation keywords (config + wake word model names), longest first.
    pub keywords: Vec<String>,
    /// Songs to queue, delivered in order by the music worker (searches can take a while).
    music_queue: mpsc::UnboundedSender<MusicCommand>,
    music_rx: Mutex<Option<mpsc::UnboundedReceiver<MusicCommand>>>,
    cancel: CancellationToken,
}

impl Butler {
    #[must_use]
    pub fn new(config: Config, deps: ButlerDeps, cancel: CancellationToken) -> Arc<Self> {
        let state = Arc::new(BotState::new(&config.tts.voice));
        let speech = Arc::new(Speech::new(
            deps.transport.clone(),
            deps.tts,
            state.clone(),
            deps.chime,
        ));
        let brain = Arc::new(Brain::new(
            deps.llm.clone(),
            deps.searcher,
            &config.llm,
            &config.mumina.username,
        ));
        let two_tier: Arc<dyn VoiceIntentClassifier> = Arc::new(TwoTierClassifier::new(
            Some(deps.llm),
            config.voice_intent.clone(),
            config.shutup_keywords.clone(),
        ));
        let classifier = match &deps.decision {
            Some(client) => Arc::new(DecisionRouter::new(
                client.clone(),
                two_tier,
                config.shutup_keywords.clone(),
            )),
            None => two_tier,
        };
        let mut keywords: Vec<String> = config.activation_keywords.clone();
        if let Some(detector) = &deps.detector {
            for k in detector.keywords() {
                if !keywords.contains(&k) {
                    keywords.push(k);
                }
            }
        }
        keywords.sort_by_key(|k| std::cmp::Reverse(k.chars().count()));
        let (music_queue, music_rx) = mpsc::unbounded_channel();
        Arc::new(Self {
            config: Arc::new(config),
            transport: deps.transport,
            state,
            speech,
            brain,
            stt: deps.stt,
            recommender: deps.recommender,
            classifier,
            decision: deps.decision,
            detector: deps.detector,
            keywords,
            music_queue,
            music_rx: Mutex::new(Some(music_rx)),
            cancel,
        })
    }

    #[must_use]
    pub fn cancel_token(&self) -> &CancellationToken {
        &self.cancel
    }

    /// Plain-text chat to the current channel (errors are logged).
    pub async fn send_chat(&self, text: &str) {
        if let Err(err) = self.transport.send_chat(text).await {
            warn!(%err, "cannot send chat message");
        }
    }

    /// Send a `mumina-music-bot` command straight to the music bot (no chat). Songs to queue go
    /// through the ordered music worker so a slow search does not hold up the caller.
    pub async fn music(&self, command: MusicCommand) {
        info!(command = %command, "music command");
        if command.is_slow() {
            if let Err(mpsc::error::SendError(command)) = self.music_queue.send(command) {
                warn!(command = %command, "music worker is gone; dropping music command");
            }
        } else {
            self.deliver_music(&command).await;
        }
    }

    /// Carry out one music command: through the music bot's panel, else (when allowed) as a
    /// chat command. Refusals are reported in chat.
    async fn deliver_music(&self, command: &MusicCommand) {
        match self.transport.send_music(command).await {
            Ok(MusicDelivery::Done(reply)) => {
                debug!(command = %command, reply = reply.as_deref(), "music bot answered");
                if command.is_query()
                    && let Some(text) = reply
                {
                    self.send_chat(&text).await;
                }
            }
            Ok(MusicDelivery::Refused(message)) => {
                warn!(command = %command, %message, "music bot refused a command");
                self.send_chat(&format!("Music bot: {message}")).await;
            }
            Ok(MusicDelivery::Unavailable(reason)) if self.config.mumina.music_chat_fallback => {
                debug!(%reason, "music bot panel unavailable; sending a chat command");
                self.send_chat(&command.to_string()).await;
            }
            Ok(MusicDelivery::Unavailable(reason)) => {
                warn!(command = %command, %reason, "cannot reach the music bot");
            }
            Err(err) => warn!(command = %command, %err, "cannot send music command"),
        }
    }

    /// Deliver queued songs in order until cancelled.
    async fn music_worker(self: Arc<Self>, cancel: CancellationToken) {
        let Some(mut rx) = lock(&self.music_rx).take() else {
            return;
        };
        loop {
            let command = tokio::select! {
                () = cancel.cancelled() => return,
                c = rx.recv() => match c {
                    Some(c) => c,
                    None => return,
                },
            };
            self.deliver_music(&command).await;
        }
    }

    /// Refresh the remembered music volume from the music bot's panel (when reachable).
    pub async fn refresh_volume(&self) -> Option<u8> {
        let volume = self.transport.music_state().await?.volume;
        self.state.set_last_volume(volume);
        Some(volume)
    }

    /// What a new command may refer to: the player's state and the last command.
    pub async fn command_context(&self) -> CommandContext {
        let music = self.transport.music_state().await;
        if let Some(music) = &music {
            self.state.set_last_volume(music.volume);
        }
        CommandContext {
            volume: self.state.last_volume(),
            music,
            last_action: self.state.last_action(),
        }
    }

    /// `!volume`, remembering it for relative changes.
    pub async fn set_volume(&self, level: u8) {
        let level = level.min(100);
        self.state.set_last_volume(level);
        self.music(MusicCommand::Volume(level)).await;
    }

    /// Ask the DJ with the room's recent voice chat as context.
    pub async fn recommend(&self, description: &str, count: usize) -> Recommendation {
        let desc = if description.trim().is_empty() {
            "random music"
        } else {
            description
        };
        self.recommender
            .recommend_songs(desc, &self.state.transcripts(), count)
            .await
    }

    /// Whether `name` is the bot itself or an ignored user.
    #[must_use]
    pub fn is_ignored(&self, name: &str) -> bool {
        name == self.config.mumina.username
            || self.config.mumina.ignored_users.iter().any(|u| u == name)
    }

    /// Component health, in display order.
    pub async fn status(&self) -> Vec<(&'static str, String)> {
        let ok = |r: Result<()>, yes: &str, no: &str| if r.is_ok() { yes } else { no }.to_string();
        let on = |b: bool| if b { "ON" } else { "OFF" }.to_string();
        vec![
            (
                "Mumina",
                if self.transport.is_connected() {
                    "Connected"
                } else {
                    "Disconnected"
                }
                .into(),
            ),
            ("Uptime", format_uptime(self.state.uptime())),
            (
                "LLM",
                ok(self.brain.llm().health_check().await, "Online", "Offline"),
            ),
            (
                "Decision model",
                match &self.decision {
                    Some(d) => ok(d.health_check().await, "Online", "Offline"),
                    None => "Not configured".into(),
                },
            ),
            ("STT", ok(self.stt.health_check().await, "Ready", "Error")),
            (
                "TTS",
                ok(self.speech.tts().health_check().await, "Ready", "Error"),
            ),
            (
                "Wakeword",
                if self.detector.is_some() {
                    "Active"
                } else {
                    "Bypassed"
                }
                .into(),
            ),
            ("Listening", on(self.state.listening())),
            ("Memory", on(self.brain.memory_enabled())),
        ]
    }

    /// Run until cancelled (`Ok`) or a fatal error (`Err`, exit code 2).
    pub async fn run(self: &Arc<Self>) -> Result<()> {
        let cancel = self.cancel.clone();
        let mut tasks = tokio::task::JoinSet::new();
        tasks.spawn(self.speech.clone().run(cancel.clone()));
        tasks.spawn(self.clone().music_worker(cancel.clone()));
        let (pipeline_tx, pipeline_rx) = mpsc::channel(PIPELINE_QUEUE);
        tasks.spawn(audio_pipeline::run(
            self.clone(),
            pipeline_rx,
            cancel.clone(),
        ));
        if self.config.hourly_report_enabled {
            tasks.spawn(scheduler::hourly_report_worker(
                self.clone(),
                cancel.clone(),
            ));
        }
        if self.config.fast_audio.enabled {
            tasks.spawn(scheduler::precache_fast_audio(self.clone()));
        }

        let result = self.connection_loop(&pipeline_tx).await;
        cancel.cancel();
        self.transport.disconnect().await;
        while tasks.join_next().await.is_some() {}
        result
    }

    async fn connection_loop(
        self: &Arc<Self>,
        pipeline: &mpsc::Sender<PipelineEvent>,
    ) -> Result<()> {
        let delay = self.config.mumina.reconnect_delay;
        loop {
            if self.cancel.is_cancelled() {
                return Ok(());
            }
            let connected = tokio::select! {
                () = self.cancel.cancelled() => return Ok(()),
                r = self.transport.connect() => r,
            };
            match connected {
                Ok(events) => {
                    info!("connected to Mumina");
                    self.state.set_connected(true);
                    self.sync_music_volume().await;
                    self.event_loop(events, pipeline).await;
                    self.state.set_connected(false);
                    // Stale partial utterances must not survive a reconnect.
                    let _ = pipeline.send(PipelineEvent::Reset).await;
                }
                Err(err) if err.is_fatal() => {
                    error!(%err, "cannot connect to Mumina");
                    return Err(err);
                }
                Err(err) => warn!(%err, "connection failed"),
            }
            if self.cancel.is_cancelled() {
                return Ok(());
            }
            info!(delay_secs = delay.as_secs_f32(), "reconnecting");
            tokio::select! {
                () = self.cancel.cancelled() => return Ok(()),
                () = tokio::time::sleep(delay) => {}
            }
        }
    }

    async fn event_loop(
        self: &Arc<Self>,
        mut events: mpsc::Receiver<TransportEvent>,
        pipeline: &mpsc::Sender<PipelineEvent>,
    ) {
        loop {
            let event = tokio::select! {
                () = self.cancel.cancelled() => return,
                e = events.recv() => match e {
                    Some(e) => e,
                    None => {
                        warn!("transport event stream ended");
                        return;
                    }
                },
            };
            match event {
                TransportEvent::Voice { user, pcm } => {
                    if self.state.listening()
                        && pipeline
                            .try_send(PipelineEvent::Voice { user, pcm })
                            .is_err()
                    {
                        warn!("audio pipeline is behind; dropping a voice packet");
                    }
                }
                TransportEvent::TextMessage { sender, body } => {
                    if sender.is_bot
                        && sender.name != self.config.mumina.username
                        && let Some(vol) = parse_music_bot_volume(&body)
                    {
                        debug!(volume = vol, sender = %sender.name, "synced volume from music bot");
                        self.state.set_last_volume(vol);
                    }
                    let butler = self.clone();
                    tokio::spawn(async move {
                        crate::commands::text::handle(&butler, &sender, &body).await;
                    });
                }
                TransportEvent::UserMoved { user, .. } => self.welcome(&user).await,
                TransportEvent::UserJoined(_) => {}
                TransportEvent::UserLeft(user) => {
                    let _ = pipeline
                        .send(PipelineEvent::RemoveUser(user.session_id))
                        .await;
                }
                TransportEvent::Disconnected { reason } => {
                    warn!(%reason, "disconnected from Mumina");
                    return;
                }
            }
        }
    }

    /// Query the music bot's current volume on connect so relative adjustments stay accurate.
    async fn sync_music_volume(&self) {
        if let Some(volume) = self.refresh_volume().await {
            debug!(volume, "synced volume from the music bot panel");
            return;
        }
        if !self.config.mumina.music_chat_fallback {
            return;
        }
        let current = self.transport.current_channel().await;
        let has_other_bot = self.transport.users().await.into_iter().any(|u| {
            u.is_bot
                && u.name != self.config.mumina.username
                && (current.is_none() || u.channel_id == current)
        });
        if has_other_bot && let Err(err) = self.transport.send_chat("!volume").await {
            warn!(%err, "failed to query music bot volume");
        }
    }

    /// Greet someone who moved into the bot's channel.
    async fn welcome(&self, user: &User) {
        if self.is_ignored(&user.name) || user.is_bot {
            return;
        }
        let current = self.transport.current_channel().await;
        if current.is_some() && current == user.channel_id {
            self.speech.say(&format!("Tervetuloa {}", user.name));
        }
    }
}

static VOLUME_REPLY: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\bvolume(?:\s+set\s+to|\s*:)\s*(\d{1,3})%")
        .unwrap_or_else(|_| unreachable!("static regex is valid"))
});

/// Parse `mumina-music-bot`'s `"Volume: 50%"` or `"Volume set to 80%."` reply.
#[must_use]
pub fn parse_music_bot_volume(body: &str) -> Option<u8> {
    let cap = VOLUME_REPLY.captures(body)?.get(1)?.as_str();
    let vol: u8 = cap.parse().ok()?;
    (vol <= 100).then_some(vol)
}

#[cfg(test)]
mod tests {
    use super::parse_music_bot_volume;

    #[test]
    fn parses_music_bot_volume_replies() {
        assert_eq!(parse_music_bot_volume("Volume: 50%"), Some(50));
        assert_eq!(parse_music_bot_volume("Volume set to 80%."), Some(80));
        assert_eq!(
            parse_music_bot_volume("Now playing: Track | Volume: 15%"),
            Some(15)
        );
        assert_eq!(parse_music_bot_volume("Volume: 150%"), None);
        assert_eq!(parse_music_bot_volume("hello world"), None);
    }
}
