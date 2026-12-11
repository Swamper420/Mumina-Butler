//! Audio primitives. The canonical format everywhere is **48 kHz mono signed 16-bit PCM**
//! (`Vec<i16>`); other rates only exist at the edges (TTS responses, the wake word model).

pub mod buffer;
pub mod manager;
pub mod oww;
pub mod wakeword;

use std::io::Cursor;
use std::path::Path;
use std::time::Duration;

use crate::error::{ButlerError, Result};

/// Sample rate of all PCM the bot hears, buffers and speaks.
pub const SAMPLE_RATE: u32 = 48_000;
/// Input rate of the openWakeWord models.
pub const WAKEWORD_SAMPLE_RATE: u32 = 16_000;

/// Number of 48 kHz samples in `duration`.
#[must_use]
pub fn samples_for(duration: Duration) -> usize {
    (duration.as_secs_f64() * f64::from(SAMPLE_RATE)).round() as usize
}

/// Playback length of `samples` 48 kHz samples.
#[must_use]
pub fn duration_of(samples: usize) -> Duration {
    Duration::from_secs_f64(samples as f64 / f64::from(SAMPLE_RATE))
}

/// Convert normalized `f32` samples (`-1.0..=1.0`) to `i16`, clamping out-of-range values.
#[must_use]
pub fn f32_to_i16(samples: &[f32]) -> Vec<i16> {
    samples
        .iter()
        .map(|s| (s.clamp(-1.0, 1.0) * f32::from(i16::MAX)).round() as i16)
        .collect()
}

/// Convert `i16` samples to normalized `f32` (`-1.0..=1.0`).
#[must_use]
pub fn i16_to_f32(samples: &[i16]) -> Vec<f32> {
    samples
        .iter()
        .map(|&s| f32::from(s) / f32::from(i16::MAX))
        .collect()
}

/// Linear-interpolation resampler (`from` Hz -> `to` Hz). Integer down-sampling ratios use a
/// box-filter average instead, which suppresses most aliasing at no extra cost.
#[must_use]
pub fn resample(samples: &[i16], from: u32, to: u32) -> Vec<i16> {
    if from == to || samples.is_empty() || from == 0 || to == 0 {
        return samples.to_vec();
    }
    if from > to && from.is_multiple_of(to) {
        let factor = (from / to) as usize;
        return samples
            .chunks(factor)
            .map(|chunk| {
                let sum: i32 = chunk.iter().map(|&s| i32::from(s)).sum();
                (sum / chunk.len() as i32) as i16
            })
            .collect();
    }
    let out_len = ((samples.len() as u64 * u64::from(to)) / u64::from(from)).max(1) as usize;
    if out_len == 1 || samples.len() == 1 {
        return vec![samples[0]; out_len];
    }
    // Map the output grid onto [0, len-1] like numpy.interp(linspace(0, len-1, out_len)).
    let step = (samples.len() - 1) as f64 / (out_len - 1) as f64;
    (0..out_len)
        .map(|i| {
            let pos = i as f64 * step;
            let idx = pos.floor() as usize;
            let frac = pos - idx as f64;
            let a = f64::from(samples[idx]);
            let b = f64::from(samples[(idx + 1).min(samples.len() - 1)]);
            (a + (b - a) * frac).round() as i16
        })
        .collect()
}

/// Encode mono `i16` PCM as a 16-bit WAV file in memory.
pub fn encode_wav(samples: &[i16], sample_rate: u32) -> Result<Vec<u8>> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut cursor = Cursor::new(Vec::with_capacity(44 + samples.len() * 2));
    {
        let mut writer = hound::WavWriter::new(&mut cursor, spec)
            .map_err(|e| ButlerError::Audio(format!("WAV encode: {e}")))?;
        let mut sample_writer = writer.get_i16_writer(samples.len() as u32);
        for &s in samples {
            sample_writer.write_sample(s);
        }
        sample_writer
            .flush()
            .map_err(|e| ButlerError::Audio(format!("WAV encode: {e}")))?;
        writer
            .finalize()
            .map_err(|e| ButlerError::Audio(format!("WAV encode: {e}")))?;
    }
    Ok(cursor.into_inner())
}

/// Decode a WAV file (8/16/24/32-bit integer or 32-bit float, any channel count, any rate)
/// into canonical 48 kHz mono `i16` PCM.
pub fn decode_wav(bytes: &[u8]) -> Result<Vec<i16>> {
    let mut reader = hound::WavReader::new(Cursor::new(bytes))
        .map_err(|e| ButlerError::Audio(format!("WAV decode: {e}")))?;
    let spec = reader.spec();
    let interleaved: Vec<i16> = match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Float, _) => reader
            .samples::<f32>()
            .map(|s| s.map(|v| (v.clamp(-1.0, 1.0) * f32::from(i16::MAX)) as i16))
            .collect::<std::result::Result<_, _>>(),
        (hound::SampleFormat::Int, bits) if bits <= 16 => {
            let shift = 16 - u32::from(bits);
            reader
                .samples::<i16>()
                .map(|s| s.map(|v| v << shift))
                .collect::<std::result::Result<_, _>>()
        }
        (hound::SampleFormat::Int, bits) => {
            let shift = u32::from(bits) - 16;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| (v >> shift) as i16))
                .collect::<std::result::Result<_, _>>()
        }
    }
    .map_err(|e| ButlerError::Audio(format!("WAV decode: {e}")))?;

    let channels = usize::from(spec.channels.max(1));
    let mono: Vec<i16> = if channels == 1 {
        interleaved
    } else {
        interleaved
            .chunks(channels)
            .map(|frame| {
                let sum: i32 = frame.iter().map(|&s| i32::from(s)).sum();
                (sum / frame.len() as i32) as i16
            })
            .collect()
    };
    Ok(resample(&mono, spec.sample_rate, SAMPLE_RATE))
}

/// Read and decode a WAV file from disk (blocking: call from `spawn_blocking`).
pub fn load_wav_file(path: &Path) -> Result<Vec<i16>> {
    let bytes = std::fs::read(path)?;
    decode_wav(&bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_round_trip_preserves_samples() {
        let samples: Vec<i16> = (0..4800)
            .map(|i| ((i % 200) * 100 - 10_000) as i16)
            .collect();
        let wav = encode_wav(&samples, SAMPLE_RATE).expect("encode");
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(decode_wav(&wav).expect("decode"), samples);
    }

    #[test]
    fn decode_downmixes_stereo_and_resamples_to_48k() {
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: 24_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut cursor = Cursor::new(Vec::new());
        {
            let mut w = hound::WavWriter::new(&mut cursor, spec).expect("writer");
            for _ in 0..2400 {
                w.write_sample(1000i16).expect("l");
                w.write_sample(3000i16).expect("r");
            }
            w.finalize().expect("finalize");
        }
        let out = decode_wav(&cursor.into_inner()).expect("decode");
        assert_eq!(out.len(), 4800);
        assert!(out.iter().all(|&s| s == 2000));
    }

    #[test]
    fn decode_rejects_garbage() {
        assert!(decode_wav(b"definitely not a wav").is_err());
    }

    #[test]
    fn resample_handles_ratios() {
        let ramp: Vec<i16> = (0..48).map(|i| i * 10).collect();
        let down = resample(&ramp, 48_000, 16_000);
        assert_eq!(down.len(), 16);
        assert_eq!(down[0], 10); // average of 0, 10, 20
        let up = resample(&[0, 100], 24_000, 48_000);
        assert_eq!(up, vec![0, 33, 67, 100]);
        assert_eq!(resample(&ramp, 48_000, 48_000), ramp);
        assert!(resample(&[], 22_050, 48_000).is_empty());
        assert_eq!(resample(&ramp, 22_050, 48_000).len(), 104);
    }

    #[test]
    fn sample_conversions_clamp() {
        assert_eq!(f32_to_i16(&[0.0, 1.0, -2.0]), vec![0, 32767, -32767]);
        let back = i16_to_f32(&[32767, 0]);
        assert!((back[0] - 1.0).abs() < 1e-6 && back[1] == 0.0);
        assert_eq!(samples_for(Duration::from_millis(500)), 24_000);
        assert_eq!(duration_of(48_000), Duration::from_secs(1));
    }
}
