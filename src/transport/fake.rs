//! In-memory [`MuminaTransport`] for tests: scripted connect results, recorded chat / audio /
//! attachments, and injectable events.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use async_trait::async_trait;
use tokio::sync::mpsc;

use super::{
    ChannelId, MuminaTransport, MusicDelivery, MusicState, Playback, TransportEvent, User,
    prepare_chat,
};
use crate::error::{ButlerError, Result};
use crate::music::{MusicCommand, RepeatMode};
use crate::util::lock;

/// An attachment "uploaded" through the fake.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FakeAttachment {
    pub path: PathBuf,
    pub caption: String,
    pub bytes: Vec<u8>,
}

/// A simulated music bot reachable through its player panel.
#[derive(Debug, Clone, Default)]
struct FakeMusicBot {
    volume: u8,
    commands: Vec<MusicCommand>,
    /// Refuse every command with this message.
    refuse: Option<String>,
    /// The current song and the ones after it (empty: nothing plays).
    songs: Vec<String>,
}

#[derive(Default)]
struct State {
    /// `None`: no music bot panel (commands fall back to chat).
    music: Option<FakeMusicBot>,
    connect_script: VecDeque<ButlerError>,
    events: Option<mpsc::Sender<TransportEvent>>,
    chats: Vec<String>,
    audio: Vec<Vec<i16>>,
    attachments: Vec<FakeAttachment>,
    users: Vec<User>,
}

pub struct FakeTransport {
    state: Mutex<State>,
    channel: ChannelId,
    connected: AtomicBool,
    connects: AtomicUsize,
    stops: AtomicUsize,
    /// Signalled on every recorded chat / audio / attachment so tests can await activity.
    activity: tokio::sync::Notify,
}

impl Default for FakeTransport {
    fn default() -> Self {
        Self::new()
    }
}

impl FakeTransport {
    /// A fake whose bot sits in channel `1`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: Mutex::new(State::default()),
            channel: 1,
            connected: AtomicBool::new(false),
            connects: AtomicUsize::new(0),
            stops: AtomicUsize::new(0),
            activity: tokio::sync::Notify::new(),
        }
    }

    /// The channel the fake bot sits in.
    #[must_use]
    pub const fn channel(&self) -> ChannelId {
        self.channel
    }

    /// Make the next `connect` calls fail with these errors, in order.
    pub fn script_connect_errors(&self, errors: impl IntoIterator<Item = ButlerError>) {
        lock(&self.state).connect_script.extend(errors);
    }

    /// Simulate a music bot publishing a player panel at `volume`.
    pub fn enable_music_panel(&self, volume: u8) {
        lock(&self.state).music = Some(FakeMusicBot {
            volume,
            ..FakeMusicBot::default()
        });
    }

    /// Make the simulated music bot play the first of `songs`, with the rest queued.
    pub fn play_songs(&self, songs: &[&str]) {
        if let Some(music) = lock(&self.state).music.as_mut() {
            music.songs = songs.iter().map(|s| (*s).to_string()).collect();
        }
    }

    /// Make the simulated music bot refuse every command with `message`.
    pub fn refuse_music(&self, message: &str) {
        if let Some(music) = lock(&self.state).music.as_mut() {
            music.refuse = Some(message.to_string());
        }
    }

    /// Commands the simulated music bot received through its panel.
    #[must_use]
    pub fn music_commands(&self) -> Vec<MusicCommand> {
        lock(&self.state)
            .music
            .as_ref()
            .map(|m| m.commands.clone())
            .unwrap_or_default()
    }

    pub fn set_users(&self, users: Vec<User>) {
        lock(&self.state).users = users;
    }

    /// Deliver an event on the current session's stream. Returns `false` when not connected.
    pub async fn emit(&self, event: TransportEvent) -> bool {
        let tx = lock(&self.state).events.clone();
        match tx {
            Some(tx) => tx.send(event).await.is_ok(),
            None => false,
        }
    }

    /// Simulate the server dropping the connection.
    pub async fn drop_connection(&self, reason: &str) {
        self.emit(TransportEvent::Disconnected {
            reason: reason.into(),
        })
        .await;
        lock(&self.state).events = None;
        self.connected.store(false, Ordering::SeqCst);
    }

    #[must_use]
    pub fn connect_count(&self) -> usize {
        self.connects.load(Ordering::SeqCst)
    }

    #[must_use]
    pub fn chats(&self) -> Vec<String> {
        lock(&self.state).chats.clone()
    }

    #[must_use]
    pub fn audio(&self) -> Vec<Vec<i16>> {
        lock(&self.state).audio.clone()
    }

    #[must_use]
    pub fn attachments(&self) -> Vec<FakeAttachment> {
        lock(&self.state).attachments.clone()
    }

    #[must_use]
    pub fn stop_count(&self) -> usize {
        self.stops.load(Ordering::SeqCst)
    }

    /// Wait until `predicate` holds (checked after every recorded action), up to `timeout`.
    pub async fn wait_for(
        &self,
        timeout: std::time::Duration,
        predicate: impl Fn(&Self) -> bool,
    ) -> bool {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            let notified = self.activity.notified();
            if predicate(self) {
                return true;
            }
            if tokio::time::timeout_at(deadline, notified).await.is_err() {
                return predicate(self);
            }
        }
    }

    fn record(&self, f: impl FnOnce(&mut State)) {
        f(&mut lock(&self.state));
        self.activity.notify_waiters();
    }
}

#[async_trait]
impl MuminaTransport for FakeTransport {
    async fn connect(&self) -> Result<mpsc::Receiver<TransportEvent>> {
        self.connects.fetch_add(1, Ordering::SeqCst);
        let mut state = lock(&self.state);
        if let Some(err) = state.connect_script.pop_front() {
            return Err(err);
        }
        let (tx, rx) = mpsc::channel(256);
        state.events = Some(tx);
        self.connected.store(true, Ordering::SeqCst);
        drop(state);
        self.activity.notify_waiters();
        Ok(rx)
    }

    async fn disconnect(&self) {
        lock(&self.state).events = None;
        self.connected.store(false, Ordering::SeqCst);
    }

    async fn send_chat(&self, text: &str) -> Result<()> {
        if !self.is_connected() {
            return Err(ButlerError::Transport("not connected".into()));
        }
        let body = prepare_chat(text);
        self.record(|s| s.chats.push(body));
        Ok(())
    }

    async fn send_music(&self, command: &MusicCommand) -> Result<MusicDelivery> {
        if !self.is_connected() {
            return Err(ButlerError::Transport("not connected".into()));
        }
        let mut delivery = MusicDelivery::Unavailable("no music bot panel".into());
        self.record(|s| {
            let Some(music) = s.music.as_mut() else {
                return;
            };
            music.commands.push(command.clone());
            delivery = match (&music.refuse, command) {
                (Some(message), _) => MusicDelivery::Refused(message.clone()),
                (None, MusicCommand::Volume(v)) => {
                    music.volume = *v;
                    MusicDelivery::Done(Some(format!("Volume set to {v}%.")))
                }
                (None, MusicCommand::NowPlaying) => {
                    MusicDelivery::Done(Some("Nothing is playing.".into()))
                }
                (None, MusicCommand::Queue) => {
                    MusicDelivery::Done(Some("The queue is empty.".into()))
                }
                (None, _) => MusicDelivery::Done(None),
            };
        });
        Ok(delivery)
    }

    async fn music_state(&self) -> Option<MusicState> {
        lock(&self.state).music.as_ref().map(|m| MusicState {
            volume: m.volume,
            playback: if m.songs.is_empty() {
                Playback::Idle
            } else {
                Playback::Playing
            },
            repeat: RepeatMode::Off,
            current: m.songs.first().cloned(),
            upcoming: m.songs.iter().skip(1).cloned().collect(),
        })
    }

    async fn upload_attachment(&self, path: &Path, caption: &str) -> Result<()> {
        let bytes = tokio::fs::read(path).await?;
        let attachment = FakeAttachment {
            path: path.to_path_buf(),
            caption: caption.to_string(),
            bytes,
        };
        self.record(|s| s.attachments.push(attachment));
        Ok(())
    }

    fn send_audio(&self, pcm: &[i16]) -> Result<()> {
        let pcm = pcm.to_vec();
        self.record(|s| s.audio.push(pcm));
        Ok(())
    }

    fn stop_speaking(&self) {
        self.stops.fetch_add(1, Ordering::SeqCst);
        self.activity.notify_waiters();
    }

    async fn users(&self) -> Vec<User> {
        lock(&self.state).users.clone()
    }

    async fn current_channel(&self) -> Option<ChannelId> {
        self.is_connected().then_some(self.channel)
    }

    fn is_connected(&self) -> bool {
        self.connected.load(Ordering::SeqCst)
    }
}
