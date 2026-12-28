//! Wake word detection on per-speaker 48 kHz streams.
//!
//! [`StreamingDetector`] owns the generic logic (48 kHz -> 16 kHz down-sampling, 80 ms framing,
//! threshold + consecutive-hit triggering, per-stream isolation); the actual model is a
//! [`FrameScorer`] ([`super::oww::OwwScorer`] for openWakeWord ONNX models).

use std::collections::HashMap;
use std::sync::Mutex;

use crate::error::Result;
use crate::util::lock;

/// openWakeWord frame: 80 ms at 16 kHz.
pub const FRAME_SAMPLES: usize = 1280;
/// 48 kHz -> 16 kHz.
const DECIMATION: usize = 3;

/// Result of feeding audio to a detector.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct WakeDetection {
    /// Highest model score among the frames processed by this call.
    pub score: f32,
    /// The wake word fired (threshold reached on enough consecutive frames).
    pub triggered: bool,
}

pub trait WakeWordDetector: Send + Sync {
    /// Feed 48 kHz mono PCM of one speaker's stream. CPU-bound: call from `spawn_blocking`.
    fn feed(&self, stream: &str, pcm_48k: &[i16]) -> Result<WakeDetection>;
    /// Forget a stream's audio context and hit count (after each utterance).
    fn reset(&self, stream: &str);
    /// Drop a stream entirely (its speaker left).
    fn remove(&self, stream: &str);
    /// Drop every stream (reconnect).
    fn clear(&self);
    /// Spoken forms of the loaded models (e.g. `hey jarvis`), stripped from transcripts.
    fn keywords(&self) -> Vec<String>;
}

/// Scores 16 kHz frames for one stream (one instance per speaker).
pub trait FrameScorer: Send {
    /// Score one [`FRAME_SAMPLES`]-sample frame: the best score over all wake word models.
    fn score(&mut self, frame: &[i16]) -> Result<f32>;
    fn reset(&mut self);
}

type ScorerFactory = Box<dyn Fn() -> Result<Box<dyn FrameScorer>> + Send + Sync>;

struct StreamState {
    scorer: Box<dyn FrameScorer>,
    /// 48 kHz samples not yet forming a full decimation group.
    leftover: Vec<i16>,
    /// 16 kHz samples not yet forming a full frame.
    pending: Vec<i16>,
    hits: u32,
}

pub struct StreamingDetector {
    factory: ScorerFactory,
    threshold: f32,
    consecutive_hits: u32,
    keywords: Vec<String>,
    streams: Mutex<HashMap<String, StreamState>>,
}

impl StreamingDetector {
    /// `factory` creates an isolated scorer for each new stream.
    pub fn new(
        factory: impl Fn() -> Result<Box<dyn FrameScorer>> + Send + Sync + 'static,
        threshold: f32,
        consecutive_hits: u32,
        model_names: &[String],
    ) -> Self {
        Self {
            factory: Box::new(factory),
            threshold,
            consecutive_hits: consecutive_hits.max(1),
            keywords: keywords_for_models(model_names),
            streams: Mutex::new(HashMap::new()),
        }
    }
}

/// `hey_jarvis` -> `["hey jarvis", "heyjarvis"]`.
#[must_use]
pub fn keywords_for_models(names: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for name in names {
        let lower = name.to_lowercase();
        let spaced = lower.replace('_', " ").trim().to_string();
        if !spaced.is_empty() && !out.contains(&spaced) {
            out.push(spaced);
        }
        if lower.contains('_') {
            let collapsed = lower.replace('_', "");
            if !out.contains(&collapsed) {
                out.push(collapsed);
            }
        }
    }
    out
}

/// Box-filter decimation 48 kHz -> 16 kHz; returns the leftover (< 3) input samples.
fn decimate_into(input: &[i16], out: &mut Vec<i16>) -> Vec<i16> {
    let (chunks, rest) = input.as_chunks::<DECIMATION>();
    out.extend(chunks.iter().map(|c| {
        let sum: i32 = c.iter().map(|&s| i32::from(s)).sum();
        (sum / DECIMATION as i32) as i16
    }));
    rest.to_vec()
}

impl WakeWordDetector for StreamingDetector {
    fn feed(&self, stream: &str, pcm_48k: &[i16]) -> Result<WakeDetection> {
        let mut streams = lock(&self.streams);
        if !streams.contains_key(stream) {
            let state = StreamState {
                scorer: (self.factory)()?,
                leftover: Vec::new(),
                pending: Vec::new(),
                hits: 0,
            };
            streams.insert(stream.to_string(), state);
        }
        let Some(state) = streams.get_mut(stream) else {
            return Ok(WakeDetection::default());
        };

        let mut input = std::mem::take(&mut state.leftover);
        input.extend_from_slice(pcm_48k);
        state.leftover = decimate_into(&input, &mut state.pending);

        let mut detection = WakeDetection::default();
        let mut offset = 0;
        while state.pending.len() - offset >= FRAME_SAMPLES {
            let frame = &state.pending[offset..offset + FRAME_SAMPLES];
            offset += FRAME_SAMPLES;
            let score = state.scorer.score(frame)?;
            detection.score = detection.score.max(score);
            if score >= self.threshold {
                state.hits += 1;
            } else {
                state.hits = 0;
            }
            if state.hits >= self.consecutive_hits {
                detection.triggered = true;
                state.hits = 0;
                offset = state.pending.len(); // the rest of this utterance is the command
                break;
            }
        }
        state.pending.drain(..offset);
        Ok(detection)
    }

    fn reset(&self, stream: &str) {
        if let Some(state) = lock(&self.streams).get_mut(stream) {
            state.scorer.reset();
            state.leftover.clear();
            state.pending.clear();
            state.hits = 0;
        }
    }

    fn remove(&self, stream: &str) {
        lock(&self.streams).remove(stream);
    }

    fn clear(&self) {
        lock(&self.streams).clear();
    }

    fn keywords(&self) -> Vec<String> {
        self.keywords.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Scores each frame with its first sample / 1000 (so tests control scores via audio).
    struct LevelScorer {
        resets: Arc<AtomicUsize>,
    }

    impl FrameScorer for LevelScorer {
        fn score(&mut self, frame: &[i16]) -> Result<f32> {
            assert_eq!(frame.len(), FRAME_SAMPLES);
            Ok(f32::from(frame[0]) / 1000.0)
        }
        fn reset(&mut self) {
            self.resets.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn detector(hits: u32) -> (StreamingDetector, Arc<AtomicUsize>) {
        let resets = Arc::new(AtomicUsize::new(0));
        let r = Arc::clone(&resets);
        let det = StreamingDetector::new(
            move || {
                Ok(Box::new(LevelScorer {
                    resets: Arc::clone(&r),
                }) as Box<dyn FrameScorer>)
            },
            0.5,
            hits,
            &["hey_jarvis".into()],
        );
        (det, resets)
    }

    /// One 80 ms frame of 48 kHz audio whose 16 kHz frame scores `level / 1000`.
    fn frame48(level: i16) -> Vec<i16> {
        vec![level; FRAME_SAMPLES * DECIMATION]
    }

    #[test]
    fn requires_consecutive_hits() {
        let (det, _) = detector(2);
        let hit = det.feed("a", &frame48(900)).expect("feed");
        assert!(!hit.triggered);
        assert!((hit.score - 0.9).abs() < 1e-6);
        // A miss resets the streak.
        assert!(!det.feed("a", &frame48(100)).expect("feed").triggered);
        assert!(!det.feed("a", &frame48(900)).expect("feed").triggered);
        assert!(det.feed("a", &frame48(900)).expect("feed").triggered);
    }

    #[test]
    fn buffers_partial_frames_across_packets() {
        let (det, _) = detector(1);
        let audio = frame48(800);
        // 20 ms packets (960 samples) do not align with 80 ms frames or the 3:1 ratio.
        let mut triggered = false;
        for packet in audio.chunks(961) {
            triggered |= det.feed("a", packet).expect("feed").triggered;
        }
        assert!(triggered);
    }

    #[test]
    fn streams_are_isolated_and_resettable() {
        let (det, resets) = detector(2);
        det.feed("alice", &frame48(900)).expect("feed");
        // Bob's miss must not break Alice's streak.
        det.feed("bob", &frame48(0)).expect("feed");
        assert!(det.feed("alice", &frame48(900)).expect("feed").triggered);

        det.feed("bob", &frame48(900)).expect("feed");
        det.reset("bob");
        assert_eq!(resets.load(Ordering::SeqCst), 1);
        assert!(!det.feed("bob", &frame48(900)).expect("feed").triggered);
        det.reset("nobody");

        // Removed and cleared streams start over with a fresh scorer.
        det.remove("bob");
        assert!(!det.feed("bob", &frame48(900)).expect("feed").triggered);
        det.clear();
        assert!(!det.feed("bob", &frame48(900)).expect("feed").triggered);
        assert_eq!(lock(&det.streams).len(), 1);
    }

    #[test]
    fn derives_transcript_keywords_from_model_names() {
        assert_eq!(
            keywords_for_models(&["hey_jarvis".into(), "obama".into(), "Hey_Jarvis".into()]),
            vec!["hey jarvis", "heyjarvis", "obama"]
        );
    }
}
