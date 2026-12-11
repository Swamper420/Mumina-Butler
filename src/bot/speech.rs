//! Speech output: a TTS queue worker with generation-based interruption (`shut up`, wake-word
//! barge-in), the activation chime / fast precached acknowledgements, and LLM reply streaming
//! sentence by sentence.

use std::sync::{Arc, Mutex, RwLock};

use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, warn};

use super::fast_audio::{FastAudio, Pcm};
use super::state::BotState;
use crate::brain::Brain;
use crate::error::Result;
use crate::services::tts::TtsClient;
use crate::transport::MuminaTransport;
use crate::util::{clean_spoken_text, collapse_whitespace, lock};

#[derive(Debug, Clone)]
enum Item {
    Text(String),
    Pcm(Pcm),
}

#[derive(Debug)]
struct Queued {
    generation: u64,
    item: Item,
}

pub struct Speech {
    transport: Arc<dyn MuminaTransport>,
    tts: Arc<dyn TtsClient>,
    state: Arc<BotState>,
    chime: Option<Pcm>,
    fast: RwLock<Option<FastAudio>>,
    tx: mpsc::UnboundedSender<Queued>,
    rx: Mutex<Option<mpsc::UnboundedReceiver<Queued>>>,
}

impl Speech {
    #[must_use]
    pub fn new(
        transport: Arc<dyn MuminaTransport>,
        tts: Arc<dyn TtsClient>,
        state: Arc<BotState>,
        chime: Option<Vec<i16>>,
    ) -> Self {
        let (tx, rx) = mpsc::unbounded_channel();
        Self {
            transport,
            tts,
            state,
            chime: chime.filter(|c| !c.is_empty()).map(Arc::new),
            fast: RwLock::new(None),
            tx,
            rx: Mutex::new(Some(rx)),
        }
    }

    #[must_use]
    pub fn tts(&self) -> &Arc<dyn TtsClient> {
        &self.tts
    }

    /// Install precached fast responses (enables wake acks and action confirmations).
    pub fn set_fast_audio(&self, fast: FastAudio) {
        match self.fast.write() {
            Ok(mut f) => *f = Some(fast),
            Err(e) => *e.into_inner() = Some(fast),
        }
    }

    fn fast<T>(&self, f: impl FnOnce(&FastAudio) -> Option<T>) -> Option<T> {
        let guard = self
            .fast
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.as_ref().and_then(f)
    }

    fn enqueue(&self, generation: u64, item: Item) {
        if self.tx.send(Queued { generation, item }).is_err() {
            warn!("speech worker is gone; dropping speech");
        }
    }

    /// Speak `text` (cleaned of literal `\n` / `/t` codes) after anything already queued.
    pub fn say(&self, text: &str) {
        let cleaned = collapse_whitespace(&clean_spoken_text(text));
        if !cleaned.is_empty() {
            self.enqueue(self.state.speech_generation(), Item::Text(cleaned));
        }
    }

    /// Queue ready-made 48 kHz mono PCM.
    pub fn play_pcm(&self, pcm: Pcm) {
        self.enqueue(self.state.speech_generation(), Item::Pcm(pcm));
    }

    /// The activation chime (if loaded).
    pub fn chime(&self) {
        if let Some(chime) = &self.chime {
            self.play_pcm(chime.clone());
        }
    }

    /// Wake acknowledgement: a random fast response for the active voice, else the chime.
    pub fn ack(&self) {
        let voice = self.state.voice_id();
        match self.fast(|f| f.wake(&voice)) {
            Some(pcm) => self.play_pcm(pcm),
            None => self.chime(),
        }
    }

    /// Instant action confirmation (`MUSIC`, `VOLUME` + level, ...) when fast audio is on.
    pub fn confirm(&self, category: &str, level: Option<u8>) {
        let voice = self.state.voice_id();
        if let Some(pcm) = self.fast(|f| f.action(&voice, category, level)) {
            self.play_pcm(pcm);
        }
    }

    /// Drop everything queued or playing.
    pub fn interrupt(&self) {
        let generation = self.state.next_speech_generation();
        self.transport.stop_speaking();
        debug!(generation, "speech interrupted");
    }

    /// Synthesize with the active voice (no playback).
    pub async fn synthesize(&self, text: &str) -> Result<Vec<i16>> {
        let voice = self.state.voice_id();
        self.tts.synthesize(text, Some(&voice)).await
    }

    /// Stream an LLM reply into the queue sentence by sentence; stops (and cancels the
    /// generation) as soon as speech is interrupted.
    pub fn say_stream(
        self: &Arc<Self>,
        brain: &Arc<Brain>,
        prompt: String,
        dynamic_prompt: Option<String>,
        search_context: Option<String>,
    ) -> tokio::task::JoinHandle<()> {
        let generation = self.state.speech_generation();
        let mut sentences = brain.respond_stream(prompt, dynamic_prompt, search_context);
        let speech = Arc::clone(self);
        tokio::spawn(async move {
            while let Some(sentence) = sentences.recv().await {
                if speech.state.speech_generation() != generation {
                    return; // dropping the receiver cancels the LLM stream
                }
                speech.enqueue(generation, Item::Text(sentence));
            }
        })
    }

    /// The queue worker; runs until cancelled. Only one worker may run.
    pub async fn run(self: Arc<Self>, cancel: CancellationToken) {
        let Some(mut rx) = lock(&self.rx).take() else {
            warn!("speech worker already running");
            return;
        };
        loop {
            let queued = tokio::select! {
                () = cancel.cancelled() => return,
                q = rx.recv() => match q {
                    Some(q) => q,
                    None => return,
                },
            };
            if queued.generation != self.state.speech_generation() {
                continue;
            }
            let pcm = match queued.item {
                Item::Pcm(pcm) => pcm,
                Item::Text(text) => {
                    let result = tokio::select! {
                        () = cancel.cancelled() => return,
                        r = self.synthesize(&text) => r,
                    };
                    match result {
                        Ok(pcm) if !pcm.is_empty() => {
                            info!(text = %text, "speaking");
                            Arc::new(pcm)
                        }
                        Ok(_) => {
                            warn!(text = %text, "TTS returned no audio");
                            continue;
                        }
                        Err(err) => {
                            warn!(%err, "TTS failed");
                            continue;
                        }
                    }
                }
            };
            // Interrupted while synthesizing?
            if queued.generation != self.state.speech_generation() {
                continue;
            }
            if let Err(err) = self.transport.send_audio(&pcm) {
                warn!(%err, "cannot send audio");
            }
        }
    }
}
