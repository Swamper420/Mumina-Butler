//! [`MuminaTransport`] over the in-process `mumina-bot` crate (QUIC, Opus, Ed25519 identity,
//! TOFU certificate pinning in `MUMINA_DATA_DIR/known_servers.txt`).

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use async_trait::async_trait;
use mumina_bot::{
    Bot, BotConfig, BotError, BotEvent, BotPanel, BotPanelRequest, BotPanelResponse, PeerInfo,
    ServerTarget,
};
use mumina_protocol::{MusicRequest, MusicResponse};
use mumina_session::{
    BotPanels, BotPanelsStatus, ClientError, PANEL_REQUEST_TIMEOUT, PANEL_SLOW_REQUEST_TIMEOUT,
};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tracing::{debug, info, warn};

use super::music_panel::{self, Candidate, Plan};
use super::{
    ChannelId, MuminaTransport, MusicDelivery, MusicState, SessionId, TransportEvent, User,
    prepare_chat,
};
use crate::audio::{f32_to_i16, i16_to_f32};
use crate::config::{MuminaConfig, redact_link};
use crate::error::{ButlerError, Result};
use crate::music::MusicCommand;
use crate::util::lock;

/// How long a music command waits for the server's first panel snapshot after connecting.
const PANEL_SNAPSHOT_WAIT: Duration = Duration::from_secs(3);

type Peers = Arc<Mutex<HashMap<SessionId, User>>>;

pub struct NativeTransport {
    config: MuminaConfig,
    bot: RwLock<Option<Arc<Bot>>>,
    /// Bot panel stream, used to send music commands without chat (`None` until connected).
    panels: RwLock<Option<Arc<BotPanels>>>,
    peers: Peers,
    pump: Mutex<Option<JoinHandle<()>>>,
    connected: Arc<AtomicBool>,
}

impl NativeTransport {
    /// Validate the server address / invite link up front (a bad one is a fatal config error).
    pub fn new(config: MuminaConfig) -> Result<Self> {
        if !config.server.trim().is_empty() {
            parse_link("MUMINA_SERVER", &config.server)?;
        }
        if let Some(invite) = &config.invite {
            parse_link("MUMINA_BOT_INVITE", invite)?;
        }
        Ok(Self {
            config,
            bot: RwLock::new(None),
            panels: RwLock::new(None),
            peers: Arc::new(Mutex::new(HashMap::new())),
            pump: Mutex::new(None),
            connected: Arc::new(AtomicBool::new(false)),
        })
    }

    fn bot(&self) -> Option<Arc<Bot>> {
        self.bot
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn panels(&self) -> Option<Arc<BotPanels>> {
        self.panels
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn set_panels(&self, panels: Option<Arc<BotPanels>>) {
        *self
            .panels
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = panels;
    }

    /// The music bot to control and its panel stream, or why there is none.
    async fn music_bot(&self) -> std::result::Result<(Arc<BotPanels>, Candidate), String> {
        let panels = self
            .panels()
            .ok_or_else(|| "not connected to Mumina".to_string())?;
        let ready = wait_for_snapshot(&panels).await;
        match ready {
            BotPanelsStatus::Ready => {}
            BotPanelsStatus::Loading => return Err("the bot panel snapshot is late".into()),
            BotPanelsStatus::Failed(why) => return Err(format!("bot panel stream closed: {why}")),
        }
        let roster = lock(&self.peers).clone();
        let candidates: Vec<Candidate> = panels
            .panels()
            .into_iter()
            .map(|live| {
                let age = live.age();
                let BotPanel::Music(panel) = live.panel;
                let user = roster.get(&live.bot_session_id);
                Candidate {
                    session_id: live.bot_session_id,
                    name: user.map(|u| u.name.clone()),
                    channel_id: user.and_then(|u| u.channel_id),
                    panel,
                    age,
                }
            })
            .collect();
        let own_channel = match self.bot() {
            Some(bot) => bot.current_channel().await,
            None => None,
        };
        let preferred = self.config.music_bot.as_deref();
        music_panel::pick(&candidates, preferred, own_channel)
            .cloned()
            .map(|c| (panels, c))
            .ok_or_else(|| match preferred {
                Some(name) => format!("no music bot named '{name}' publishes a player panel"),
                None => "no music bot publishes a player panel".into(),
            })
    }

    fn require_bot(&self) -> Result<Arc<Bot>> {
        self.bot()
            .ok_or_else(|| ButlerError::Transport("not connected to Mumina".into()))
    }

    fn bot_config(&self) -> BotConfig {
        let c = &self.config;
        let mut bot = BotConfig::new(&c.server, &c.username, c.data_dir.clone());
        bot.invite_uri.clone_from(&c.invite);
        bot.fingerprint.clone_from(&c.fingerprint);
        bot.trust_on_first_use = c.trust_on_first_use;
        bot.receive_voice = true;
        bot.voice_bitrate_kbps = c.bitrate_kbps;
        bot
    }
}

/// Wait (briefly) until the server's first panel snapshot arrived; returns the status then.
async fn wait_for_snapshot(panels: &BotPanels) -> BotPanelsStatus {
    let mut revision = panels.revision();
    let deadline = tokio::time::Instant::now() + PANEL_SNAPSHOT_WAIT;
    loop {
        let status = panels.status();
        if status != BotPanelsStatus::Loading {
            return status;
        }
        match tokio::time::timeout_at(deadline, revision.changed()).await {
            Ok(Ok(())) => {}
            Ok(Err(_)) | Err(_) => return panels.status(),
        }
    }
}

/// Send one music request; a `Failed` answer or a timeout becomes [`MusicDelivery::Refused`].
async fn music_request(
    panels: &BotPanels,
    bot: SessionId,
    request: MusicRequest,
    timeout: Duration,
) -> Result<std::result::Result<BotPanelResponse, String>> {
    match panels
        .request(bot, BotPanelRequest::Music(request), timeout)
        .await
    {
        Ok(response) => Ok(Ok(response)),
        Err(ClientError::BotPanel(message)) => Ok(Err(message)),
        Err(err) => Err(ButlerError::Transport(format!("music bot request: {err}"))),
    }
}

/// Parse the `host[:port]` or `mumina://host:port[?invite=...][#sha256:...]` link in setting
/// `key`. Errors never show the invite token.
pub fn parse_link(key: &str, link: &str) -> Result<ServerTarget> {
    ServerTarget::parse(link)
        .map_err(|e| ButlerError::FatalConfig(format!("{key} '{}': {e}", redact_link(link))))
}

/// Classify a `mumina-bot` connect failure: a missing account / bad invite / certificate / setup
/// is fatal, network trouble (and a full or rate-limiting server) is transient.
#[must_use]
pub fn map_connect_error(err: BotError) -> ButlerError {
    let fatal = match &err {
        // Upstream's advice names its own command line flag.
        BotError::NoAccount => {
            return ButlerError::FatalConnection(
                "the Butler has no account on this server: ask an admin for a bot invite link \
                 (`mumina-server invite create --role bot`) and set it as MUMINA_BOT_INVITE"
                    .into(),
            );
        }
        BotError::Client(ClientError::ProtocolMismatch { .. }) => true,
        // `mumina-bot` reports some network failures (timeouts, DNS) as `Config` errors:
        // those can resolve themselves, everything else under `Config` cannot.
        BotError::Config(detail) => !is_transient_config_detail(detail),
        _ => err.is_fatal(),
    };
    let message = err.to_string();
    if fatal {
        ButlerError::FatalConnection(message)
    } else {
        ButlerError::Transport(message)
    }
}

fn is_transient_config_detail(detail: &str) -> bool {
    const TRANSIENT: [&str; 5] = [
        "timed out",
        "cannot resolve",
        "has no address",
        "connection failed",
        "did not move the bot",
    ];
    TRANSIENT.iter().any(|t| detail.contains(t))
}

fn user_from(peer: &PeerInfo) -> User {
    User {
        session_id: peer.session_id,
        name: peer.display_name.clone(),
        channel_id: peer.channel_id,
        is_bot: peer.is_bot,
    }
}

fn unknown_user(session_id: SessionId) -> User {
    User {
        session_id,
        name: format!("session-{session_id}"),
        channel_id: None,
        is_bot: false,
    }
}

#[async_trait]
impl MuminaTransport for NativeTransport {
    async fn connect(&self) -> Result<mpsc::Receiver<TransportEvent>> {
        self.disconnect().await;
        let bot = Bot::connect(self.bot_config())
            .await
            .map_err(map_connect_error)?;
        let channel = bot
            .find_channel(&self.config.target_channel)
            .await
            .ok_or_else(|| {
                ButlerError::FatalConnection(format!(
                    "the server has no channel named '{}'",
                    self.config.target_channel
                ))
            })?;
        bot.join_channel(Some(channel.id))
            .await
            .map_err(map_connect_error)?;
        info!(
            channel = %channel.name,
            server = bot.server_name(),
            identity = bot.identity_fingerprint(),
            "joined Mumina channel"
        );

        let roster: HashMap<SessionId, User> = bot
            .peers()
            .await
            .iter()
            .map(|p| (p.session_id, user_from(p)))
            .collect();
        *lock(&self.peers) = roster;
        let panels = match bot.session().open_bot_panels().await {
            Ok(panels) => Some(Arc::new(panels)),
            Err(err) => {
                warn!(%err, "cannot open the bot panel stream; music commands will use chat");
                None
            }
        };
        self.set_panels(panels);
        let bot = Arc::new(bot);
        let (tx, rx) = mpsc::channel(1024);
        let pump = tokio::spawn(pump_events(
            Arc::clone(&bot),
            Arc::clone(&self.peers),
            Arc::clone(&self.connected),
            tx,
        ));
        *self
            .bot
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(bot);
        *lock(&self.pump) = Some(pump);
        self.connected.store(true, Ordering::SeqCst);
        Ok(rx)
    }

    async fn disconnect(&self) {
        self.connected.store(false, Ordering::SeqCst);
        if let Some(pump) = lock(&self.pump).take() {
            pump.abort();
        }
        self.set_panels(None);
        let bot = self
            .bot
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(bot) = bot {
            match Arc::try_unwrap(bot) {
                Ok(bot) => bot.disconnect().await,
                Err(shared) => shared.session().close(),
            }
        }
    }

    async fn send_chat(&self, text: &str) -> Result<()> {
        let body = prepare_chat(text);
        if body.is_empty() {
            return Ok(());
        }
        self.require_bot()?
            .send_message(body)
            .await
            .map_err(|e| ButlerError::Transport(format!("send chat: {e}")))
    }

    async fn send_music(&self, command: &MusicCommand) -> Result<MusicDelivery> {
        let (panels, music_bot) = match self.music_bot().await {
            Ok(found) => found,
            Err(reason) => return Ok(MusicDelivery::Unavailable(reason)),
        };
        let bot = music_bot.session_id;
        let (request, timeout) = match music_panel::plan(command, &music_bot.panel, music_bot.age) {
            Plan::Reply(text) => return Ok(MusicDelivery::Done(Some(text))),
            Plan::Request { request, slow } => {
                let timeout = if slow {
                    PANEL_SLOW_REQUEST_TIMEOUT
                } else {
                    PANEL_REQUEST_TIMEOUT
                };
                (request, timeout)
            }
            Plan::Local(query) => {
                let lookup = music_panel::library_lookup(&query);
                let found = match music_request(&panels, bot, lookup, PANEL_REQUEST_TIMEOUT).await?
                {
                    Ok(BotPanelResponse::Music(MusicResponse::Library { entries, .. })) => {
                        entries.first().map(|e| e.id)
                    }
                    Ok(_) => None,
                    Err(message) => return Ok(MusicDelivery::Refused(message)),
                };
                match found {
                    Some(id) => (music_panel::enqueue_library(id), PANEL_SLOW_REQUEST_TIMEOUT),
                    None => {
                        return Ok(MusicDelivery::Refused(format!(
                            "no saved song matches '{query}'"
                        )));
                    }
                }
            }
        };
        debug!(?request, bot, "music panel request");
        let mut answer = music_request(&panels, bot, request.clone(), timeout).await?;
        if answer.is_err() && music_panel::is_revision_bound(&request) {
            // The queue changed after the panel we planned from (a song finished or was
            // queued meanwhile): plan once more against the fresh panel.
            if let Ok((panels, fresh)) = self.music_bot().await
                && let Plan::Request { request, .. } =
                    music_panel::plan(command, &fresh.panel, fresh.age)
            {
                debug!(?request, bot = fresh.session_id, "music panel retry");
                answer = music_request(&panels, fresh.session_id, request, timeout).await?;
            }
        }
        Ok(match answer {
            Ok(BotPanelResponse::Done { message }) => MusicDelivery::Done(message),
            Ok(_) => MusicDelivery::Done(None),
            Err(message) => MusicDelivery::Refused(message),
        })
    }

    async fn music_state(&self) -> Option<MusicState> {
        let (_, bot) = self.music_bot().await.ok()?;
        Some(music_panel::state(&bot.panel))
    }

    async fn upload_attachment(&self, path: &Path, caption: &str) -> Result<()> {
        let bot = self.require_bot()?;
        let channel = bot
            .current_channel()
            .await
            .ok_or_else(|| ButlerError::Transport("the bot is not in a channel".into()))?;
        bot.send_file(channel, path, prepare_chat(caption))
            .await
            .map(|_| ())
            .map_err(|e| ButlerError::Transport(format!("upload attachment: {e}")))
    }

    fn send_audio(&self, pcm: &[i16]) -> Result<()> {
        self.require_bot()?.speak(i16_to_f32(pcm));
        Ok(())
    }

    fn stop_speaking(&self) {
        if let Some(bot) = self.bot() {
            bot.stop_speaking();
        }
    }

    async fn users(&self) -> Vec<User> {
        let own = self.bot().map(|b| b.session_id());
        lock(&self.peers)
            .values()
            .filter(|u| Some(u.session_id) != own)
            .cloned()
            .collect()
    }

    async fn current_channel(&self) -> Option<ChannelId> {
        match self.bot() {
            Some(bot) => bot.current_channel().await,
            None => None,
        }
    }

    fn is_connected(&self) -> bool {
        self.connected.load(Ordering::SeqCst)
    }
}

/// Translate `BotEvent`s into [`TransportEvent`]s, keeping the peer roster current.
async fn pump_events(
    bot: Arc<Bot>,
    peers: Peers,
    connected: Arc<AtomicBool>,
    tx: mpsc::Sender<TransportEvent>,
) {
    let own_session = bot.session_id();
    let own_account = bot.account_id();
    let mut reason = String::from("session closed");
    while let Some(event) = bot.next_event().await {
        let out = match event {
            BotEvent::Voice(chunk) => {
                let user = lock(&peers)
                    .get(&chunk.session_id)
                    .cloned()
                    .unwrap_or_else(|| unknown_user(chunk.session_id));
                TransportEvent::Voice {
                    user,
                    pcm: f32_to_i16(&chunk.samples),
                }
            }
            BotEvent::Chat(msg) => {
                if msg.sender_pubkey == own_account
                    || bot.current_channel().await != Some(msg.channel_id)
                {
                    continue;
                }
                // Display names are not unique: find the sender by account (any of its devices).
                let sender = bot
                    .peers()
                    .await
                    .iter()
                    .find(|p| p.account_id == msg.sender_pubkey)
                    .map(user_from)
                    .unwrap_or_else(|| User {
                        name: msg.sender_nickname.clone(),
                        ..unknown_user(0)
                    });
                TransportEvent::TextMessage {
                    sender,
                    body: msg.body,
                }
            }
            BotEvent::PeerJoined(peer) => {
                let user = user_from(&peer);
                lock(&peers).insert(user.session_id, user.clone());
                TransportEvent::UserJoined(user)
            }
            BotEvent::PeerUpdated(peer) => {
                let user = user_from(&peer);
                let previous = lock(&peers).insert(user.session_id, user.clone());
                let from = previous.and_then(|p| p.channel_id);
                if peer.session_id == own_session || from == user.channel_id {
                    continue;
                }
                TransportEvent::UserMoved { user, from }
            }
            BotEvent::PeerLeft { session_id } => match lock(&peers).remove(&session_id) {
                Some(user) => TransportEvent::UserLeft(user),
                None => continue,
            },
            BotEvent::Error(message) => {
                warn!(%message, "Mumina server refused a request");
                continue;
            }
            BotEvent::Disconnected { reason: why } => {
                reason = why;
                break;
            }
            _ => continue,
        };
        if tx.send(out).await.is_err() {
            return;
        }
    }
    connected.store(false, Ordering::SeqCst);
    let _ = tx.send(TransportEvent::Disconnected { reason }).await;
}

#[cfg(test)]
mod tests {
    use super::*;
    use mumina_session::AuthErrorCode;

    fn auth_error(code: AuthErrorCode) -> BotError {
        BotError::Client(ClientError::Auth {
            code,
            reason: "refused".into(),
        })
    }

    #[test]
    fn parses_hosts_and_invite_uris() {
        let parse_server = |link: &str| parse_link("MUMINA_SERVER", link);
        let t = parse_server("example.org").expect("host");
        assert_eq!((t.host.as_str(), t.port), ("example.org", 7474));
        let t = parse_server("10.0.0.2:9000").expect("host:port");
        assert_eq!((t.host.as_str(), t.port), ("10.0.0.2", 9000));
        let fp = format!("sha256:{}", "ab".repeat(32));
        let t = parse_server(&format!("mumina://chat.example:7475#{fp}")).expect("invite");
        assert_eq!((t.host.as_str(), t.port), ("chat.example", 7475));
        assert_eq!(t.fingerprint, Some([0xab; 32]));
        let t = parse_server(&format!("mumina://chat.example?invite=abc123#{fp}")).expect("bot");
        assert_eq!((t.host.as_str(), t.port), ("chat.example", 7474));
        let err = parse_server("host:notaport").expect_err("bad port");
        assert!(err.is_fatal());
        let err = parse_server("mumina://host:notaport?invite=s3cret").expect_err("bad port");
        assert!(!err.to_string().contains("s3cret"), "{err}");
    }

    #[test]
    fn classifies_connect_errors() {
        let fatal = [
            BotError::UnknownFingerprint {
                observed: "sha256:00".into(),
            },
            BotError::FingerprintMismatch {
                expected: "a".into(),
                actual: "b".into(),
            },
            BotError::NoAccount,
            auth_error(AuthErrorCode::InvalidInvite),
            auth_error(AuthErrorCode::AccountDisabled),
            BotError::Client(ClientError::ProtocolMismatch {
                server: 9,
                client: 10,
            }),
            BotError::Config("no channel named 'x'".into()),
        ];
        for err in fatal {
            assert!(map_connect_error(err).is_fatal());
        }
        let transient = [
            BotError::Config("timed out connecting to 1.2.3.4:7474".into()),
            BotError::Config("cannot resolve example.org: nope".into()),
            auth_error(AuthErrorCode::ServerFull),
            auth_error(AuthErrorCode::TooManyAttempts),
            BotError::Client(ClientError::ChannelClosed),
            BotError::Io(std::io::Error::other("reset")),
        ];
        for err in transient {
            assert!(!map_connect_error(err).is_fatal());
        }
    }

    #[test]
    fn rejects_invalid_server_at_construction() {
        let mut config = crate::config::Config::from_lookup(|_| None)
            .expect("defaults")
            .mumina;
        config.server = "host:notaport".into();
        assert!(NativeTransport::new(config.clone()).is_err_and(|e| e.is_fatal()));
        config.server = String::new();
        config.invite = Some("mumina://example.org?invite=not/valid".into());
        assert!(NativeTransport::new(config.clone()).is_err_and(|e| e.is_fatal()));
        config.invite = Some("mumina://example.org?invite=abc123".into());
        assert!(NativeTransport::new(config).is_ok());
    }
}
