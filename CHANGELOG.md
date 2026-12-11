# Changelog

All notable changes to this project will be documented in this file.

## [0.1.1] - 2026-12-11

### Fixed
- Auto-detect versioned `libonnxruntime.so.*` shared libraries (e.g. Debian/Ubuntu's `/usr/lib/x86_64-linux-gnu/libonnxruntime.so.1.23`) when unversioned `libonnxruntime.so` or `libonnxruntime.so.1` symlinks are absent.

## [0.1.0] - 2026-12-11

First Rust-only, Mumina-only release of Mumina Butler.

### Highlights
- **Native Mumina transport**: Embeds `mumina-bot` in-process over QUIC with Ed25519 bot identity, TOFU certificate pinning, Opus voice, plain-text chat (16 KiB limit), and attachment uploads (`?saysave`).
- **Native wake word engine**: Runs `openWakeWord` ONNX models (`melspectrogram`, `embedding_model`, `hey_jarvis_v0.1` by default) via `ort` with per-speaker streams, consecutive-hit gating, wake-word barge-in, and transcript `ACTIVATION_KEYWORDS` fallback.
- **Voice & text pipelines**: External REST STT and TTS integration, Ollama `/api/chat` streaming with `think` control and `<think>` stripping, sentence-chunked TTS playback, and optional precached fast audio responses.
- **Bilingual voice & chat commands**: Deterministic English/Finnish voice triggers, gated Tier-2 LLM recovery for misheard or natural/relative commands, `?` text commands, spoken reminders, hourly room status reports, and DuckDuckGo web search injection.
- **Music & DJ recommender**: Direct `mumina-music-bot` control (`!yplay`, `!url`, `!local`, playback/queue/volume/repeat/shuffle), curated `data/music_catalog.toml`, iTunes/Deezer track verification and discovery, artist cooldown, and dislike/history persistence.
- **Packaging & ops**: Typed `.env` configuration with fatal exit code `2` mapping for `mumina-butler.service`.
