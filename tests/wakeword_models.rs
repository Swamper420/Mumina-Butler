//! Real openWakeWord ONNX models through the native pipeline. Needs ONNX Runtime and the
//! models, so it only runs when `MUMINA_BUTLER_OWW_DIR` points at a directory holding
//! `melspectrogram.onnx`, `embedding_model.onnx` and `hey_jarvis_v0.1.onnx`:
//!
//! ```bash
//! MUMINA_BUTLER_OWW_DIR=data/wakeword cargo test --test wakeword_models -- --nocapture
//! ```
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::PathBuf;

use mumina_butler::audio::oww::load_detector;
use mumina_butler::audio::wakeword::WakeWordDetector;
use mumina_butler::audio::{decode_wav, samples_for};
use mumina_butler::config::Config;

fn fixture(name: &str) -> Vec<i16> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name);
    decode_wav(&std::fs::read(path).unwrap()).unwrap()
}

/// Feed `pcm` in 20 ms packets like Mumina delivers it; returns (max score, triggered).
fn run(detector: &dyn WakeWordDetector, stream: &str, pcm: &[i16]) -> (f32, bool) {
    let mut best = 0.0f32;
    let mut triggered = false;
    for packet in pcm.chunks(960) {
        let d = detector.feed(stream, packet).unwrap();
        best = best.max(d.score);
        triggered |= d.triggered;
    }
    (best, triggered)
}

#[tokio::test]
async fn hey_jarvis_triggers_and_other_speech_does_not() {
    let Some(dir) = std::env::var_os("MUMINA_BUTLER_OWW_DIR") else {
        eprintln!("skipped: set MUMINA_BUTLER_OWW_DIR to run against real models");
        return;
    };
    let mut cfg = Config::from_lookup(|_| None).unwrap().wakeword;
    cfg.model_dir = PathBuf::from(dir);
    cfg.auto_download = false;
    let detector = load_detector(&cfg).await.unwrap();
    assert!(detector.keywords().contains(&"hey jarvis".to_string()));

    let jarvis = fixture("hey_jarvis_espeak.wav");
    let other = fixture("weather_espeak.wav");
    let (score, triggered) = run(&detector, "alice", &jarvis);
    eprintln!("hey jarvis: max score {score:.4}");
    assert!(triggered && score > 0.9, "score {score}");

    let (score, triggered) = run(&detector, "bob", &other);
    eprintln!("weather phrase: max score {score:.4}");
    assert!(!triggered && score < 0.1, "score {score}");

    // After a reset the same stream detects again from a clean state.
    detector.reset("alice");
    let silence = vec![0i16; samples_for(std::time::Duration::from_secs(1))];
    assert!(!run(&detector, "alice", &silence).1);
    detector.reset("alice");
    assert!(run(&detector, "alice", &jarvis).1);
}
