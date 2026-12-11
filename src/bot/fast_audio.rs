//! Precached fast audio responses (`FAST_AUDIO_RESPONSES_ENABLED`): wake acknowledgements,
//! action confirmations and spoken volume levels per TTS voice, cached on disk as raw 48 kHz
//! mono s16le so they play instantly instead of waiting for TTS.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rand::seq::SliceRandom;
use sha2::{Digest, Sha256};
use tracing::{info, warn};

use crate::config::FastAudioConfig;
use crate::services::tts::TtsClient;

pub type Pcm = Arc<Vec<i16>>;

#[derive(Debug, Default, Clone)]
pub struct VoicePack {
    pub wake: Vec<Pcm>,
    pub actions: HashMap<String, Pcm>,
    pub volume: HashMap<u8, Pcm>,
}

/// Per-voice packs; lookups fall back to any cached voice.
#[derive(Debug, Default, Clone)]
pub struct FastAudio {
    packs: HashMap<String, VoicePack>,
}

fn pcm_to_bytes(pcm: &[i16]) -> Vec<u8> {
    pcm.iter().flat_map(|s| s.to_le_bytes()).collect()
}

fn bytes_to_pcm(bytes: &[u8]) -> Vec<i16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| i16::from_le_bytes(*b))
        .collect()
}

fn phrase_key(phrase: &str) -> String {
    let digest = Sha256::digest(phrase.as_bytes());
    digest.iter().take(6).map(|b| format!("{b:02x}")).collect()
}

/// Cached PCM at `path`, else synthesize `phrase` and cache it.
async fn load_or_generate(
    path: &Path,
    phrase: &str,
    voice: &str,
    tts: &dyn TtsClient,
) -> Option<Pcm> {
    if let Ok(bytes) = tokio::fs::read(path).await
        && bytes.len() >= 2
    {
        return Some(Arc::new(bytes_to_pcm(&bytes)));
    }
    match tts.synthesize(phrase, Some(voice)).await {
        Ok(pcm) if !pcm.is_empty() => {
            if let Some(dir) = path.parent()
                && let Err(err) = tokio::fs::create_dir_all(dir).await
            {
                warn!(dir = %dir.display(), %err, "cannot create fast audio cache dir");
            }
            if let Err(err) = tokio::fs::write(path, pcm_to_bytes(&pcm)).await {
                warn!(path = %path.display(), %err, "cannot cache fast audio");
            }
            Some(Arc::new(pcm))
        }
        Ok(_) => None,
        Err(err) => {
            warn!(phrase, voice, %err, "fast audio synthesis failed");
            None
        }
    }
}

impl FastAudio {
    /// Load or synthesize every response for every voice.
    pub async fn precache(
        config: &FastAudioConfig,
        tts: &dyn TtsClient,
        voices: &[String],
    ) -> Self {
        let mut packs = HashMap::new();
        for voice in voices {
            let base: PathBuf = config.cache_dir.join(voice);
            let mut pack = VoicePack::default();
            for phrase in &config.wakeword_responses {
                let path = base
                    .join("wakewords")
                    .join(format!("{}.pcm", phrase_key(phrase)));
                if let Some(pcm) = load_or_generate(&path, phrase, voice, tts).await {
                    pack.wake.push(pcm);
                }
            }
            for (category, phrase) in &config.actions {
                let path = base.join("actions").join(format!("{category}.pcm"));
                if let Some(pcm) = load_or_generate(&path, phrase, voice, tts).await {
                    pack.actions.insert(category.clone(), pcm);
                }
            }
            for level in 0..=100u8 {
                let path = base.join("volume").join(format!("{level}.pcm"));
                let phrase = format!("Äänenvoimakkuus {level}");
                if let Some(pcm) = load_or_generate(&path, &phrase, voice, tts).await {
                    pack.volume.insert(level, pcm);
                }
            }
            info!(
                voice,
                wake = pack.wake.len(),
                actions = pack.actions.len(),
                volume = pack.volume.len(),
                "fast audio responses cached"
            );
            packs.insert(voice.clone(), pack);
        }
        Self { packs }
    }

    /// Build directly from packs (tests).
    #[must_use]
    pub fn from_packs(packs: HashMap<String, VoicePack>) -> Self {
        Self { packs }
    }

    fn pack(&self, voice: &str) -> Option<&VoicePack> {
        self.packs.get(voice).or_else(|| {
            let mut keys: Vec<&String> = self.packs.keys().collect();
            keys.sort();
            keys.first().and_then(|k| self.packs.get(*k))
        })
    }

    /// A random wake acknowledgement.
    #[must_use]
    pub fn wake(&self, voice: &str) -> Option<Pcm> {
        self.pack(voice)?
            .wake
            .choose(&mut rand::thread_rng())
            .cloned()
    }

    /// The confirmation for `category`; for `VOLUME` with a level, the spoken level first.
    #[must_use]
    pub fn action(&self, voice: &str, category: &str, level: Option<u8>) -> Option<Pcm> {
        let pack = self.pack(voice)?;
        if category == "VOLUME"
            && let Some(pcm) = level.and_then(|l| pack.volume.get(&l))
        {
            return Some(pcm.clone());
        }
        pack.actions.get(category).cloned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookups_fall_back_across_voices() {
        let mut pack = VoicePack::default();
        pack.wake.push(Arc::new(vec![1]));
        pack.actions.insert("VOLUME".into(), Arc::new(vec![2]));
        pack.volume.insert(30, Arc::new(vec![3]));
        let fast = FastAudio::from_packs(HashMap::from([("a".to_string(), pack)]));
        assert_eq!(fast.wake("missing").as_deref(), Some(&vec![1]));
        assert_eq!(
            fast.action("a", "VOLUME", Some(30)).as_deref(),
            Some(&vec![3])
        );
        assert_eq!(
            fast.action("a", "VOLUME", Some(31)).as_deref(),
            Some(&vec![2])
        );
        assert_eq!(fast.action("a", "MUSIC", None), None);
        assert!(FastAudio::default().wake("a").is_none());
        assert_eq!(bytes_to_pcm(&pcm_to_bytes(&[-2, 7])), vec![-2, 7]);
    }
}
