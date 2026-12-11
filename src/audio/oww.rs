//! openWakeWord on ONNX Runtime (`ort`, loaded dynamically): melspectrogram model ->
//! speech-embedding model -> wake word classifiers, streaming exactly like the reference
//! `openwakeword` package (80 ms frames, 76-frame embedding windows, 16-embedding classifier
//! input, first 5 predictions of a stream suppressed).

use std::fmt::Display;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use ort::session::Session;
use ort::value::{TensorRef, ValueType};
use rand::{Rng, SeedableRng};
use tracing::{info, warn};

use super::wakeword::{FRAME_SAMPLES, FrameScorer, StreamingDetector};
use crate::config::WakeWordConfig;
use crate::error::{ButlerError, Result};
use crate::util::lock;

pub const MELSPEC_FILE: &str = "melspectrogram.onnx";
pub const EMBEDDING_FILE: &str = "embedding_model.onnx";
const RELEASE_URL: &str = "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1";
/// Builtin openWakeWord models and their release file names.
const BUILTIN_FILES: &[(&str, &str)] = &[
    ("alexa", "alexa_v0.1.onnx"),
    ("hey_jarvis", "hey_jarvis_v0.1.onnx"),
    ("hey_mycroft", "hey_mycroft_v0.1.onnx"),
    ("hey_rhasspy", "hey_rhasspy_v0.1.onnx"),
    ("timer", "timer_v0.1.onnx"),
    ("weather", "weather_v0.1.onnx"),
];

const MEL_BINS: usize = 32;
const EMBEDDING_DIM: usize = 96;
const EMBEDDING_WINDOW: usize = 76;
const EMBEDDING_STEP: usize = 8;
/// Extra 16 kHz context fed to the melspectrogram model before each new frame.
const MEL_CONTEXT: usize = 160 * 3;
const MAX_MEL_ROWS: usize = 10 * 97;
const MAX_FEATURE_ROWS: usize = 120;
/// openWakeWord zeroes the first predictions of a stream while its buffers settle.
const WARMUP_PREDICTIONS: usize = 5;

fn ort_err(context: &str, err: impl Display) -> ButlerError {
    ButlerError::WakeWord(format!("{context}: {err}"))
}

/// The model files one detector needs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelFiles {
    pub melspec: PathBuf,
    pub embedding: PathBuf,
    pub wakewords: Vec<PathBuf>,
}

/// `hey_jarvis_v0.1.onnx` -> `hey_jarvis`.
#[must_use]
pub fn model_name(path: &Path) -> String {
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_string();
    match stem.rfind("_v") {
        Some(idx)
            if stem[idx + 2..]
                .chars()
                .all(|c| c.is_ascii_digit() || c == '.')
                && idx + 2 < stem.len() =>
        {
            stem[..idx].to_string()
        }
        _ => stem,
    }
}

/// Find a builtin model (`hey_jarvis` / `hey jarvis`) in `dir`: `<name>.onnx` or `<name>_v*.onnx`.
fn find_builtin(dir: &Path, name: &str) -> Option<PathBuf> {
    let name = name.trim().replace(' ', "_").to_lowercase();
    let exact = dir.join(format!("{name}.onnx"));
    if exact.is_file() {
        return Some(exact);
    }
    let mut matches: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.extension().is_some_and(|e| e == "onnx")
                && p.file_name()
                    .and_then(|f| f.to_str())
                    .is_some_and(|f| f.to_lowercase().starts_with(&format!("{name}_v")))
        })
        .collect();
    matches.sort();
    matches.pop()
}

/// Resolve every configured model to an existing file (blocking filesystem checks).
pub fn resolve_model_files(config: &WakeWordConfig) -> Result<ModelFiles> {
    let dir = &config.model_dir;
    let require = |p: PathBuf| {
        if p.is_file() {
            Ok(p)
        } else {
            Err(ButlerError::WakeWord(format!(
                "missing model file {}",
                p.display()
            )))
        }
    };
    let melspec = require(dir.join(MELSPEC_FILE))?;
    let embedding = require(dir.join(EMBEDDING_FILE))?;
    let mut wakewords = Vec::new();
    for name in &config.builtin_models {
        wakewords.push(find_builtin(dir, name).ok_or_else(|| {
            ButlerError::WakeWord(format!(
                "builtin wake word model '{name}' not found in {}",
                dir.display()
            ))
        })?);
    }
    for path in &config.model_paths {
        wakewords.push(require(path.clone())?);
    }
    if wakewords.is_empty() {
        return Err(ButlerError::WakeWord(
            "no wake word models configured".into(),
        ));
    }
    Ok(ModelFiles {
        melspec,
        embedding,
        wakewords,
    })
}

/// Download the base models and any missing builtin models from the openWakeWord release.
pub async fn download_missing_models(config: &WakeWordConfig) -> Result<()> {
    let dir = config.model_dir.clone();
    tokio::fs::create_dir_all(&dir).await?;
    let mut wanted: Vec<String> = vec![MELSPEC_FILE.into(), EMBEDDING_FILE.into()];
    for name in &config.builtin_models {
        let key = name.trim().replace(' ', "_").to_lowercase();
        let dir2 = dir.clone();
        let present = tokio::task::spawn_blocking(move || find_builtin(&dir2, &key).is_some())
            .await
            .unwrap_or(false);
        if present {
            continue;
        }
        match BUILTIN_FILES
            .iter()
            .find(|(n, _)| *n == name.trim().replace(' ', "_"))
        {
            Some((_, file)) => wanted.push((*file).to_string()),
            None => warn!(model = %name, "unknown builtin wake word model; cannot download it"),
        }
    }
    let client =
        crate::services::http_client("wake word download", std::time::Duration::from_secs(120))?;
    for file in wanted {
        let target = dir.join(&file);
        if tokio::fs::try_exists(&target).await.unwrap_or(false) {
            continue;
        }
        info!(%file, "downloading openWakeWord model");
        let bytes = client
            .get(format!("{RELEASE_URL}/{file}"))
            .send()
            .await
            .and_then(reqwest::Response::error_for_status)
            .map_err(|e| ort_err("model download", e))?
            .bytes()
            .await
            .map_err(|e| ort_err("model download", e))?;
        let partial = dir.join(format!("{file}.part"));
        tokio::fs::write(&partial, &bytes).await?;
        tokio::fs::rename(&partial, &target).await?;
    }
    Ok(())
}

/// Build the ordered list of ONNX Runtime shared library candidates.
fn onnxruntime_candidates(explicit: Option<&Path>, search_dirs: &[&Path]) -> Vec<PathBuf> {
    let mut candidates: Vec<PathBuf> = explicit.map(Path::to_path_buf).into_iter().collect();
    for fixed in [
        "/usr/lib/libonnxruntime.so",
        "/usr/local/lib/libonnxruntime.so",
        "/usr/lib/x86_64-linux-gnu/libonnxruntime.so.1",
        "/usr/lib/aarch64-linux-gnu/libonnxruntime.so.1",
    ] {
        let p = PathBuf::from(fixed);
        if !candidates.contains(&p) {
            candidates.push(p);
        }
    }

    let mut versioned: Vec<PathBuf> = Vec::new();
    for dir in search_dirs {
        let Ok(entries) = std::fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(name) = name.to_str() else {
                continue;
            };
            if name.starts_with("libonnxruntime.so.") && entry.path().is_file() {
                versioned.push(entry.path());
            }
        }
    }
    versioned.sort();
    versioned.reverse();
    for p in versioned {
        if !candidates.contains(&p) {
            candidates.push(p);
        }
    }

    for bare in ["libonnxruntime.so.1", "libonnxruntime.so"] {
        candidates.push(PathBuf::from(bare));
    }
    candidates
}

/// Load the ONNX Runtime shared library once per process (C library initialization; the
/// stored outcome is immutable).
pub fn init_onnxruntime(explicit: Option<&Path>) -> Result<()> {
    static INIT: OnceLock<std::result::Result<(), String>> = OnceLock::new();
    INIT.get_or_init(|| {
        let search_dirs = [
            Path::new("/usr/lib"),
            Path::new("/usr/local/lib"),
            Path::new("/usr/lib/x86_64-linux-gnu"),
            Path::new("/usr/lib/aarch64-linux-gnu"),
        ];
        let candidates = onnxruntime_candidates(explicit, &search_dirs);
        let mut last = String::from("ONNX Runtime shared library not found");
        for path in candidates {
            if path.is_absolute() && !path.is_file() {
                continue;
            }
            match ort::init_from(&path) {
                Ok(builder) => {
                    let _ = builder
                        .with_name("mumina-butler")
                        .with_telemetry(false)
                        .commit();
                    info!(library = %path.display(), "ONNX Runtime loaded");
                    return Ok(());
                }
                Err(e) => last = format!("{}: {e}", path.display()),
            }
        }
        Err(last)
    })
    .clone()
    .map_err(ButlerError::WakeWord)
}

fn load_session(path: &Path) -> Result<Session> {
    let mut builder = Session::builder()
        .map_err(|e| ort_err("session builder", e))?
        .with_intra_threads(1)
        .map_err(|e| ort_err("session threads", e))?;
    builder
        .commit_from_file(path)
        .map_err(|e| ort_err(&format!("load {}", path.display()), e))
}

struct Classifier {
    name: String,
    session: Mutex<Session>,
    /// Embeddings per prediction (the model's input dimension 1, usually 16).
    frames: usize,
}

/// Shared, stateless ONNX sessions plus the stream-start feature buffer.
pub struct OwwModels {
    melspec: Mutex<Session>,
    embedding: Mutex<Session>,
    classifiers: Vec<Classifier>,
    initial_features: Vec<[f32; EMBEDDING_DIM]>,
}

impl OwwModels {
    /// Load every model (blocking: call from `spawn_blocking`).
    pub fn load(files: &ModelFiles) -> Result<Arc<Self>> {
        let mut classifiers = Vec::new();
        for path in &files.wakewords {
            let session = load_session(path)?;
            let frames = session
                .inputs()
                .first()
                .and_then(|i| match i.dtype() {
                    ValueType::Tensor { shape, .. } => shape.get(1).copied(),
                    _ => None,
                })
                .filter(|&d| d > 0)
                .map_or(16, |d| d as usize);
            classifiers.push(Classifier {
                name: model_name(path),
                session: Mutex::new(session),
                frames,
            });
        }
        let mut models = Self {
            melspec: Mutex::new(load_session(&files.melspec)?),
            embedding: Mutex::new(load_session(&files.embedding)?),
            classifiers,
            initial_features: Vec::new(),
        };
        // openWakeWord seeds each stream's features with 4 s of low-level noise.
        let mut rng = rand::rngs::StdRng::seed_from_u64(0x0077_7700);
        let noise: Vec<i16> = (0..16_000 * 4)
            .map(|_| rng.gen_range(-1000..1000))
            .collect();
        let mel = models.melspectrogram(&noise)?;
        let mut features = Vec::new();
        let mut start = 0;
        while start + EMBEDDING_WINDOW <= mel.len() {
            features.push(models.embed(&mel[start..start + EMBEDDING_WINDOW])?);
            start += EMBEDDING_STEP;
        }
        models.initial_features = features;
        Ok(Arc::new(models))
    }

    #[must_use]
    pub fn names(&self) -> Vec<String> {
        self.classifiers.iter().map(|c| c.name.clone()).collect()
    }

    /// Mel frames (`x / 10 + 2` transformed) for 16 kHz samples.
    fn melspectrogram(&self, samples: &[i16]) -> Result<Vec<[f32; MEL_BINS]>> {
        let input: Vec<f32> = samples.iter().map(|&s| f32::from(s)).collect();
        let tensor = TensorRef::from_array_view(([1usize, input.len()], input.as_slice()))
            .map_err(|e| ort_err("melspectrogram input", e))?;
        let mut session = lock(&self.melspec);
        let outputs = session
            .run(ort::inputs![tensor])
            .map_err(|e| ort_err("melspectrogram", e))?;
        let (_, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| ort_err("melspectrogram output", e))?;
        Ok(data
            .as_chunks::<MEL_BINS>()
            .0
            .iter()
            .map(|row| {
                let mut out = [0.0; MEL_BINS];
                for (o, v) in out.iter_mut().zip(row) {
                    *o = v / 10.0 + 2.0;
                }
                out
            })
            .collect())
    }

    /// One 96-d speech embedding from a 76-frame mel window.
    fn embed(&self, window: &[[f32; MEL_BINS]]) -> Result<[f32; EMBEDDING_DIM]> {
        let input: Vec<f32> = window.iter().flatten().copied().collect();
        let tensor =
            TensorRef::from_array_view(([1usize, EMBEDDING_WINDOW, MEL_BINS, 1], input.as_slice()))
                .map_err(|e| ort_err("embedding input", e))?;
        let mut session = lock(&self.embedding);
        let outputs = session
            .run(ort::inputs![tensor])
            .map_err(|e| ort_err("embedding", e))?;
        let (_, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| ort_err("embedding output", e))?;
        let mut out = [0.0; EMBEDDING_DIM];
        if data.len() < EMBEDDING_DIM {
            return Err(ButlerError::WakeWord(format!(
                "embedding output has {} values, expected {EMBEDDING_DIM}",
                data.len()
            )));
        }
        out.copy_from_slice(&data[..EMBEDDING_DIM]);
        Ok(out)
    }

    /// Best wake word score for the newest features.
    fn classify(&self, features: &[[f32; EMBEDDING_DIM]]) -> Result<f32> {
        let mut best = 0.0f32;
        for c in &self.classifiers {
            if features.len() < c.frames {
                continue;
            }
            let input: Vec<f32> = features[features.len() - c.frames..]
                .iter()
                .flatten()
                .copied()
                .collect();
            let tensor =
                TensorRef::from_array_view(([1usize, c.frames, EMBEDDING_DIM], input.as_slice()))
                    .map_err(|e| ort_err("classifier input", e))?;
            let mut session = lock(&c.session);
            let outputs = session
                .run(ort::inputs![tensor])
                .map_err(|e| ort_err(&c.name, e))?;
            let (_, data) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| ort_err("classifier output", e))?;
            best = best.max(data.first().copied().unwrap_or(0.0));
        }
        Ok(best)
    }
}

/// Per-stream openWakeWord state over shared [`OwwModels`].
pub struct OwwScorer {
    models: Arc<OwwModels>,
    raw: Vec<i16>,
    mel: Vec<[f32; MEL_BINS]>,
    features: Vec<[f32; EMBEDDING_DIM]>,
    predictions: usize,
}

impl OwwScorer {
    #[must_use]
    pub fn new(models: Arc<OwwModels>) -> Self {
        let mut scorer = Self {
            models,
            raw: Vec::new(),
            mel: Vec::new(),
            features: Vec::new(),
            predictions: 0,
        };
        scorer.reset();
        scorer
    }
}

impl FrameScorer for OwwScorer {
    fn score(&mut self, frame: &[i16]) -> Result<f32> {
        self.raw.extend_from_slice(frame);
        let keep = FRAME_SAMPLES + MEL_CONTEXT;
        if self.raw.len() > keep {
            self.raw.drain(..self.raw.len() - keep);
        }
        let mel = self.models.melspectrogram(&self.raw)?;
        self.mel.extend(mel);
        if self.mel.len() > MAX_MEL_ROWS {
            self.mel.drain(..self.mel.len() - MAX_MEL_ROWS);
        }
        if self.mel.len() >= EMBEDDING_WINDOW {
            let window = &self.mel[self.mel.len() - EMBEDDING_WINDOW..];
            self.features.push(self.models.embed(window)?);
            if self.features.len() > MAX_FEATURE_ROWS {
                self.features
                    .drain(..self.features.len() - MAX_FEATURE_ROWS);
            }
        }
        let score = self.models.classify(&self.features)?;
        self.predictions += 1;
        Ok(if self.predictions <= WARMUP_PREDICTIONS {
            0.0
        } else {
            score
        })
    }

    fn reset(&mut self) {
        self.raw.clear();
        self.mel = vec![[1.0; MEL_BINS]; EMBEDDING_WINDOW];
        self.features.clone_from(&self.models.initial_features);
        self.predictions = 0;
    }
}

/// Download (if enabled) and load the configured openWakeWord models into a ready detector.
pub async fn load_detector(config: &WakeWordConfig) -> Result<StreamingDetector> {
    if config.auto_download
        && let Err(err) = download_missing_models(config).await
    {
        warn!(%err, "could not download openWakeWord models");
    }
    let cfg = config.clone();
    let models = tokio::task::spawn_blocking(move || {
        init_onnxruntime(cfg.onnxruntime_path.as_deref())?;
        let files = resolve_model_files(&cfg)?;
        OwwModels::load(&files)
    })
    .await
    .map_err(|e| ButlerError::WakeWord(format!("model loading task: {e}")))??;
    let names = models.names();
    info!(models = ?names, "openWakeWord models loaded");
    Ok(StreamingDetector::new(
        move || Ok(Box::new(OwwScorer::new(Arc::clone(&models))) as Box<dyn FrameScorer>),
        config.threshold,
        config.consecutive_hits,
        &names,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_names_drop_version_suffix() {
        assert_eq!(
            model_name(Path::new("/m/hey_jarvis_v0.1.onnx")),
            "hey_jarvis"
        );
        assert_eq!(model_name(Path::new("obama.onnx")), "obama");
        assert_eq!(model_name(Path::new("my_voice_vx.onnx")), "my_voice_vx");
        assert_eq!(model_name(Path::new("x_v.onnx")), "x_v");
    }

    #[test]
    fn resolves_builtin_and_reports_missing_models() {
        let dir = tempfile::tempdir().expect("dir");
        let mut cfg = crate::config::Config::from_lookup(|_| None)
            .expect("defaults")
            .wakeword;
        cfg.model_dir = dir.path().to_path_buf();
        assert!(resolve_model_files(&cfg).is_err());
        for f in [MELSPEC_FILE, EMBEDDING_FILE, "hey_jarvis_v0.1.onnx"] {
            std::fs::write(dir.path().join(f), b"x").expect("write");
        }
        let files = resolve_model_files(&cfg).expect("resolved");
        assert_eq!(
            files.wakewords,
            vec![dir.path().join("hey_jarvis_v0.1.onnx")]
        );
        cfg.builtin_models = vec!["hey mycroft".into()];
        assert!(resolve_model_files(&cfg).is_err());
    }

    #[test]
    fn discovers_versioned_onnxruntime_libraries() {
        let dir = tempfile::tempdir().expect("dir");
        std::fs::write(dir.path().join("libonnxruntime.so.1.23"), b"x").expect("write");
        std::fs::write(dir.path().join("libonnxruntime.so.1.23.2"), b"x").expect("write");
        std::fs::write(dir.path().join("libonnxruntime_providers_shared.so"), b"x").expect("write");

        let explicit = Path::new("/custom/libonnxruntime.so");
        let candidates = onnxruntime_candidates(Some(explicit), &[dir.path()]);

        assert_eq!(candidates[0], explicit);
        let pos_23_2 = candidates
            .iter()
            .position(|p| p == &dir.path().join("libonnxruntime.so.1.23.2"))
            .expect("1.23.2 present");
        let pos_23 = candidates
            .iter()
            .position(|p| p == &dir.path().join("libonnxruntime.so.1.23"))
            .expect("1.23 present");
        assert!(pos_23_2 < pos_23);
        assert!(
            !candidates
                .iter()
                .any(|p| p.file_name().and_then(|n| n.to_str())
                    == Some("libonnxruntime_providers_shared.so"))
        );
    }
}
