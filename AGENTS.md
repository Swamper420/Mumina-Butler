# AGENTS.md — Mumina Butler (Rust-Only, Mumina-Only)

This repository is being rewritten agentically from a Python Mumble/Mumina fork into a **pure Rust, Mumina-only** voice-activated AI butler.

This document is the authoritative architectural contract and operating manual for all coding agents working in this repo. Follow it strictly so the rewrite succeeds cleanly and the resulting codebase remains small, testable, and maintainable by agents.

---

## 1. Mission & Non-Negotiable Constraints

1. **Rust-only**: No Python runtime, no `.py` files, no `pyproject.toml`, no `uv`, no `mumina-bot-bridge` subprocess.
2. **Mumina-only**: No Mumble, `pymumble`, `VOICE_BACKEND`, `MUMBLE_*` env fallbacks, `botamusique`, or HTML chat formatting. All chat output is **plain text** (UTF-8, capped at Mumina's 16 KiB limit).
3. **Native Mumina transport**: Embed Mumina's Rust `mumina-bot` crate (`https://github.com/Swamper420/Mumina`) directly in-process behind a `MuminaTransport` trait. No JSON-over-stdio bridge or base64 PCM marshaling.
4. **Native ONNX wake word**: Run `openWakeWord` ONNX models directly in Rust via `ort` behind a `WakeWordDetector` trait, with transcript-level `ACTIVATION_KEYWORDS` fallback.
5. **Clean-slate migration**: Remove all Python files first (Phase 0) and rely on `git` history for behavioral reference (`git show <pre-wipe-commit>:<file>`). Do **not** port Python anti-patterns (global mutable config, HTML chat replies, `patch_ssl()`, mixed `threading`/`asyncio`, or `botamusique` command translation).
6. **Agent maintainability first**: Small focused files (target ≤ 600 LOC per file), explicit types, trait-isolated I/O, deterministic offline tests, and zero hidden global state.

---

## 2. Target Architecture

### 2.1 Repository Layout

Use a single Cargo package with clean internal modules (promote to a Cargo workspace only if build times or reusable crates genuinely warrant it):

```text
Mumina-Butler/
├── AGENTS.md
├── Cargo.toml
├── Cargo.lock
├── .env.example
├── mumina-butler.service        # Updated to run the compiled Rust binary
├── chime.wav                    # Activation chime asset
├── data/
│   ├── music_catalog.toml       # Externalized curated catalog (artists/genres/seeds)
│   ├── music_history.json       # Runtime recommendation history (gitignored or template)
│   ├── music_dislikes.json      # Runtime disliked tracks
│   ├── mumina/                  # Ed25519 identity.key + known_servers.txt
│   ├── precached_audio/         # Optional fast precached PCM responses
│   └── saysaves/                # Saved ?saysave WAV/OGG attachments
├── src/
│   ├── main.rs                  # CLI/env bootstrap, tracing init, exit code mapping, signal handling
│   ├── lib.rs                   # Module exports for integration tests
│   ├── config.rs                # Typed, validated Config loaded once from env/.env
│   ├── config/env.rs            # Typed env variable accessors used by config.rs
│   ├── config/decision.rs       # DECISION_* settings
│   ├── error.rs                 # Domain error enum (distinguishing Fatal vs Transient)
│   ├── util.rs                  # Poison-tolerant locking, whitespace / spoken-text cleanup
│   ├── bot/
│   │   ├── mod.rs               # Bot orchestrator, reconnect loop, task supervision
│   │   ├── state.rs             # Shared runtime state (listening, voice_id, speech_gen, transcripts)
│   │   ├── speech.rs            # TTS queue worker, chime / fast acks, interruption, reply streaming
│   │   ├── fast_audio.rs        # Precached fast audio responses (disk cache per TTS voice)
│   │   ├── scheduler.rs         # Reminders, hourly room status reports, fast-audio precaching
│   │   ├── audio_pipeline.rs    # Incoming PCM -> AudioManager -> WakeWord -> STT -> VoiceRouter
│   │   └── setup.rs             # Production wiring of real clients from Config
│   ├── transport/
│   │   ├── mod.rs               # MuminaTransport trait, TransportEvent, User/Channel types
│   │   ├── native.rs            # In-process `mumina-bot` crate implementation
│   │   ├── music_panel.rs       # Pure MusicCommand -> `mumina-music-bot` panel request mapping, `?now`/`?queue` text
│   │   └── fake.rs              # In-memory fake transport for tests (cfg(any(test, feature = "test-utils")))
│   ├── audio/
│   │   ├── mod.rs               # PCM constants (48 kHz mono i16), WAV encode/decode, resampling
│   │   ├── buffer.rs            # Per-user ring/clip buffer with max-length cap
│   │   ├── manager.rs           # VAD / silence-threshold segmentation & bot-audio filtering
│   │   ├── wakeword.rs          # WakeWordDetector trait + StreamingDetector (48k->16k, hit gating)
│   │   └── oww.rs               # `ort` openWakeWord models (melspec -> embedding -> classifier), downloads
│   ├── services/
│   │   ├── mod.rs
│   │   ├── stt.rs               # SttClient trait + HTTP multipart client (`POST /api/v1/transcribe`)
│   │   ├── tts.rs               # TtsClient trait + HTTP client (`POST /api/v1/tts`, `GET /api/v1/voices`)
│   │   ├── llm.rs               # LlmClient trait + Ollama streaming client (think control + tag stripping)
│   │   ├── decide.rs            # DecisionClient trait + OpenAI-compatible client (JSON schema, capped tokens)
│   │   ├── think.rs             # Pure <think> stripping, reply cleanup, sentence chunking
│   │   └── search.rs            # WebSearcher trait + DuckDuckGo HTML client + search heuristic
│   ├── brain/
│   │   ├── mod.rs               # Conversation memory, system prompt, prompt/response orchestration
│   │   └── memory.rs            # Bounded conversation history, undo, reset, toggle
│   ├── music/
│   │   ├── mod.rs               # Direct `mumina-music-bot` command builder (`!yplay`, `!url`, `!local`, etc.)
│   │   ├── track.rs             # Track type + pure normalization / matching / junk filtering
│   │   ├── catalog.rs           # Loads & queries `data/music_catalog.toml`
│   │   ├── verifier.rs          # TrackVerifier trait + iTunes & Deezer clients with TTL cache
│   │   ├── discovery.rs         # TrackDiscovery trait: Deezer playlists, related artists, search
│   │   ├── history.rs           # HistoryStore trait + JSON persistence (history, dislikes, artist cooldown)
│   │   ├── dj.rs                # Pure LLM DJ prompt building + tolerant reply parsing
│   │   ├── select.rs            # Diversity-aware selection (tiers, weighted shuffle, unique artists)
│   │   └── recommender.rs       # DJ recommendation coordinator (Catalog + DjLlm + Verifier + HistoryStore)
│   └── commands/
│       ├── mod.rs               # Shared bilingual EN/FI music-intent classification & command context
│       ├── intent.rs            # VoiceIntent enum & 2-tier VoiceIntentClassifier (deterministic + gated LLM recovery)
│       ├── router.rs            # DecisionRouter: exact commands -> decision model -> 2-tier fallback
│       ├── router_prompt.txt    # Constant decision model instructions (server prompt cache)
│       ├── text.rs              # `?help`, `?status`, `?say`, `?saysave`, `?voice`, `?play`, `?recommend`, etc.
│       └── voice.rs             # Wake-word stripping, shut-up fast path, bilingual voice command routing
└── tests/
    ├── common/mod.rs            # Shared fakes (LLM, STT, TTS, search, verifier, discovery, wake scorer) + bot harness
    ├── command_routing.rs       # End-to-end text & voice command tests over FakeTransport
    ├── audio_pipeline.rs        # VAD, bot-audio ignore, wakeword -> STT -> TTS flow
    ├── recommender.rs           # Catalog, cooldown, dislike, iTunes/Deezer mock verification
    ├── music_commands.rs        # Direct mumina-music-bot command formatting tests
    ├── services.rs              # wiremock STT / TTS / Ollama / DuckDuckGo / Brain tests
    ├── vague_commands.rs        # Decision model routing, context, fallback, free text in chat
    ├── live_decision.rs         # Live EN/FI accuracy (only with MUMINA_BUTLER_LIVE_DECISION)
    ├── wakeword_models.rs       # Real openWakeWord ONNX parity test (only with MUMINA_BUTLER_OWW_DIR)
    └── fixtures/                # Wake word speech, labelled vague commands (intents.tsv)
```

### 2.2 Concurrency & Lifecycle Model

- **Single async runtime**: `tokio` (multi-threaded).
- **No blocking on async workers**: Run ONNX inference (`ort`), WAV/resampling heavy loops, and synchronous file I/O inside `tokio::task::spawn_blocking` (or async `tokio::fs`).
- **Typed channels & cancellation**:
  - `tokio::sync::mpsc` for inbound transport events, completed voice clips, and outbound TTS/audio chunks.
  - `AtomicU64` (`speech_generation`) for instant interruption (`shut up` / `hiljaa`, and **barge-in on wake word**): incrementing the generation immediately drops queued TTS items and calls `transport.stop_speaking()`.
  - `tokio_util::sync::CancellationToken` for clean `SIGINT`/`SIGTERM` shutdown of all background tasks (reconnect loop, audio worker, TTS worker, reminders, hourly report).
- **Fatal vs. Transient exit codes**:
  - Transient network/server disconnects: log error, back off by `MUMINA_RECONNECT_DELAY`, reconnect.
  - Fatal errors (invalid config, no account / bad invite, certificate pin mismatch, unknown target channel): exit with **code `2`**. This preserves compatibility with `mumina-butler.service` (`RestartPreventExitStatus=2`).

### 2.3 Trait Boundaries (Mandatory for Testability)

Every external side effect MUST live behind an `async_trait` (or native async trait) so business logic is 100% testable without network, Ollama, STT/TTS servers, or a live Mumina server:

- `MuminaTransport`: connect, join channel, send plain-text chat, upload chat attachment (for `?saysave`), send 48 kHz mono `i16` PCM, stop speaking, subscribe to `TransportEvent` (`Voice`, `TextMessage`, `UserJoined`, `UserLeft`, `Disconnected`).
- `WakeWordDetector`: feed PCM frames per user stream, return detection score/trigger, reset stream state.
- `SttClient`: `transcribe(&[i16]) -> Result<String>`, `health_check()`.
- `TtsClient`: `synthesize(&str, Option<&str>) -> Result<Vec<i16>>`, `list_voices()`, `health_check()`.
- `LlmClient`: streaming chat completion (`Stream<Item = Result<String>>`), single-shot completion (for DJ/hourly report), `health_check()`.
- `WebSearcher`: `should_search(&str) -> bool`, `search(&str, usize) -> Result<Vec<SearchResult>>`.
- `TrackVerifier`: verify/resolve candidate tracks via iTunes/Deezer with bounded TTL cache.
- `HistoryStore`: load/save played history and dislikes with artist cooldown checks.
- `DecisionClient`: one schema-constrained JSON answer from the decision model. Always cap `max_tokens` (the model can repeat itself forever) and keep the system prompt constant.
- `DecisionRouter` (the `VoiceIntentClassifier` used when `DECISION_API_URL` is set): `shut up` and exact commands stay deterministic; everything else goes to the decision model with the `CommandContext` (volume, playback, song, last command) and may yield several intents; invalid answers, errors and timeouts fall back to the 2-tier classifier. After changing `router_prompt.txt`, run `tests/live_decision.rs`, and add new cases to `tests/fixtures/intents.tsv` rather than new trigger words.
- `VoiceIntentClassifier`: 2-tier voice command routing — Tier 1 deterministic EN/FI trigger fast path (0 ms; `shut up` interruption is always deterministic), Tier 2 gated structured-JSON LLM recovery (`think: false`, `temperature: 0.0`) for short unmatched utterances. Recovers both STT typos (e.g. `"volumj 15"` -> `VoiceIntent::Volume(15)`) and natural/relative EN+FI phrasing (e.g. `"a bit quieter"` / `"hiljemmalle"` -> `VoiceIntent::VolumeDelta(-5)` clamped against tracked `last_volume` in `BotState`, `"louder"` / `"kovemmalle"` -> `VoiceIntent::VolumeDelta(5)`, `"remind me in half an hour"` / `"muistuta puolen tunnin päästä"` -> normalized `VoiceIntent::Remind { seconds, message }`), validated against a strict Rust enum + confidence threshold + argument validation before falling back to free-form chat.

### 2.4 Audio Format Standard

- Internal canonical audio format everywhere: **48,000 Hz, mono, signed 16-bit PCM (`Vec<i16>`)**.
- Resample to 16,000 Hz only at the `WakeWordDetector` (`openWakeWord` ONNX input) boundary.
- Decode WAV responses from TTS and `chime.wav` natively in Rust (`hound` + resampler). Keep `ffmpeg` strictly as an optional fallback only if `TTS_RESPONSE_FORMAT` is non-WAV.

### 2.5 Configuration Contract (`src/config.rs`)

- Load `.env` via `dotenvy` (optional if file is absent) and parse into a strongly typed `Config` struct once at startup.
- **No `MUMBLE_*` env variables, no `VOICE_BACKEND`, no `MUSIC_BOT`, no `MUMINA_BRIDGE_PATH`.**
- Preserve existing `MUMINA_*`, `OLLAMA_*`, `LLM_*`, `STT_*`, `TTS_*`, `WAKEWORD_*`, `ACTIVATION_KEYWORDS`, `SHUTUP_KEYWORDS`, `FAST_AUDIO_*`, `SILENCE_THRESHOLD`, `MIN_AUDIO_LENGTH`, `MAX_AUDIO_BUFFER_SECONDS`, `HOURLY_REPORT_ENABLED`, `SAYSAVE_SAVE_DIR`, `WEB_SEARCH_*`, and `RECOMMENDER_*` variable names and defaults where they still apply, plus `WAKEWORD_BARGE_IN` (default `true`) for wake-word interruption and `VOICE_INTENT_LLM_ENABLED`, `VOICE_INTENT_LLM_MAX_WORDS`, and `VOICE_INTENT_LLM_MIN_CONFIDENCE` for Tier 2 misheard/natural-command recovery.
- Rust-rewrite additions: `WAKEWORD_MODEL_DIR` (ONNX model directory, default `data/wakeword`), `WAKEWORD_AUTO_DOWNLOAD` (fetch missing openWakeWord models on startup, default `true`), `WAKEWORD_LIBRARY=none` (keyword-only mode), `ONNXRUNTIME_LIB_PATH` (explicit `libonnxruntime.so`; ONNX Runtime is loaded dynamically), `MUSIC_CATALOG_FILE` (default `data/music_catalog.toml`), `MUSIC_DISLIKES_FILE`, `RECOMMENDER_ARTIST_COOLDOWN`, `RECOMMENDER_USE_DEEZER`, `RECOMMENDER_VERIFY_CACHE_SIZE`, `DECISION_API_URL` / `DECISION_MODEL` / `DECISION_TIMEOUT` (decision model; no URL turns it off), `MUMINA_BOT_INVITE` (bot invite link, secret: never log it, use `MuminaConfig::server_address`), `MUMINA_MUSIC_BOT` (music bot nickname to control, default: the one in our channel), `MUMINA_MUSIC_CHAT_FALLBACK` (post `!` chat commands when no music-bot panel is reachable, default `true`).
- Validate invariants in `Config::from_env()` (e.g., bitrate range 16..=128, non-empty server/username, positive timeouts) and return `ButlerError::FatalConfig` (exit code 2) on invalid config.
- Never mutate global config at runtime. Runtime-mutable settings (active TTS voice, listening toggle, memory toggle, dynamic system prompt) live in `BotState` (`Arc<RwLock<...>>` or atomics).

### 2.6 Music Integration (Mumina-Native)

Target `mumina-music-bot` directly—do **not** build a `botamusique` intermediate command format, and drop legacy commands that `mumina-music-bot` does not support (no `!radio`, no `autoplay` mode).

**Primary path: bot panel requests (no chat).** Mumina's `StreamKind::BotPanel` stream (ADR 0012; Mumina v10.0+, wire protocol v10). `MuminaTransport::send_music` maps each `MusicCommand` to a typed `MusicRequest` (`src/transport/music_panel.rs`), and the server relays it to the music bot with our authenticated session. This works across hosts and posts nothing in chat. `!np` / `!queue` are answered from the published `MusicPanel`, and the volume is read from it too (on connect and before relative changes). Songs to queue (`Search`/`Url`/`Local`) may wait on yt-dlp for up to 330 s (`PANEL_SLOW_REQUEST_TIMEOUT`), so `Butler::music` hands them to an ordered background worker. Queue edits (`ClearQueue`) carry the panel's `queue_revision`; when the music bot refuses a stale revision, the request is re-planned once against the fresh panel. Refusals are reported in chat. `MUMINA_MUSIC_BOT` picks the bot by nickname; otherwise the one in our channel is used.

**Fallback: chat commands.** When no music bot publishes a panel (or the panel stream closed), the `Display` form of `MusicCommand` is posted in chat, unless `MUMINA_MUSIC_CHAT_FALLBACK=false`:
- Search / play query: `!yplay <query>`
- Direct URL / stream URL: `!url <url>`
- Local cached file: `!local <name>`
- Controls: `!play`, `!pause`, `!stop`, `!skip`, `!clear`, `!volume <0-100>`, `!np`, `!queue`
- Repeat: `!repeat off` (0) / `!repeat one` (n > 0) / `!repeat all`
- Shuffle: `!shuffle`

---

## 3. Recommended Crate Stack

Prefer well-maintained, mainstream crates and avoid unnecessary bloat:

| Concern | Recommended Crates |
|---|---|
| Async runtime & utilities | `tokio` (`full`), `tokio-util`, `futures`, `async-trait` |
| Mumina client | `mumina-bot` (git dependency from `https://github.com/Swamper420/Mumina`, inspect its Cargo.toml first to pin exact crate/features/rev) |
| HTTP & serialization | `reqwest` (`json`, `multipart`, `stream`, `rustls-tls`), `serde`, `serde_json`, `toml` |
| Wake word (ONNX) | `ort` (ONNX Runtime) + `rustfft` / mel-spectrogram preprocessing matching openWakeWord |
| Audio | `hound` (WAV), `rubato` (or clean linear/sinc resampler for 48k↔16k and TTS rates) |
| Errors & logging | `thiserror`, `anyhow` (binary boundary only), `tracing`, `tracing-subscriber` (`env-filter`) |
| Config & text | `dotenvy`, `regex`, `chrono`, `rand`, `scraper` (or lightweight HTML parsing for DuckDuckGo) |
| Testing | `tokio::test`, `wiremock` (HTTP service mocks), `tempfile` |

> **Finding (Phase 2)**: `mumina-bot` exposes a library target (`mumina_bot::Bot`, tokio-based, Ed25519 identity + TOFU `known_servers.txt` handled by the crate). It is pinned by git `rev` (v10.0.0, wire protocol v10) in `Cargo.toml` together with `mumina-session` (for `ClientError` classification and the `BotPanels` stream) and `mumina-protocol` (typed `MusicRequest`/`MusicPanel`); `ort` and `reqwest` versions are unified with Mumina's.
>
> **Note on `mumina-bot` crate**: Before writing `src/transport/native.rs`, inspect the upstream `mumina-bot` repository/crate API (Cargo features, public types, async runtime expectations, Ed25519 identity & TOFU storage). If `mumina-bot` does not expose a library target yet or requires a specific feature flag, document the exact finding and surface it cleanly rather than hacking around it.

---

## 4. Phased Rewrite Plan

Execute phases in order. **Do not start the next phase until the current phase's verification gate passes.**

### Phase 0: Clean Slate & Reference Checkpoint
- Record the current `HEAD` commit hash in your working notes (this is the Python reference snapshot; use `git show <hash>:<path>` whenever checking legacy behavior, prompts, Finnish/English triggers, or music catalog entries).
- Remove all Python source/test/packaging files: `*.py`, `handlers/`, `modules/`, `tests/`, `pyproject.toml`, `requirements.txt`, `.python-version`.
- Keep non-Python assets: `chime.wav`, `data/`, `.env.example`, `mumina-butler.service`, `README.md`, `.gitignore`, `AGENTS.md`.
- Scaffold `Cargo.toml`, `src/main.rs`, `src/lib.rs`, `src/config.rs`, `src/error.rs`, and update `.gitignore` for `/target`.
- **Gate**: `cargo check && cargo test` passes.

### Phase 1: Core Infrastructure (Config, Errors, Audio Primitives, Transport Trait)
- Implement `src/config.rs` (Mumina-only env parsing & validation) and update `.env.example`.
- Implement `src/error.rs` with explicit `Fatal` (exit code 2) vs `Transient` classification.
- Implement `src/audio/{mod,buffer,manager}.rs`:
  - WAV encode/decode, 48 kHz mono `i16` conversion, resampling, `chime.wav` loading.
  - Per-user audio buffering with `SILENCE_THRESHOLD`, `MIN_AUDIO_LENGTH`, `MAX_AUDIO_BUFFER_SECONDS`.
  - `IGNORE_BOT_AUDIO` and `IGNORED_USERS` filtering.
- Implement `src/transport/mod.rs` and `src/transport/fake.rs`.
- **Gate**: Unit tests for config validation, WAV/resampling, VAD segmentation, and bot-audio ignoring pass.

### Phase 2: Native Mumina Transport (`src/transport/native.rs`)
- Integrate `mumina-bot` crate into `Cargo.toml` and implement `MuminaTransport`.
- Wire Ed25519 identity persistence (`MUMINA_DATA_DIR/identity.key`), TOFU / fingerprint pinning (`known_servers.txt`), invite link parsing (`mumina://host:port?invite=...#sha256:...`; Mumina has no server password, `MUMINA_BOT_INVITE` is redeemed once to create the bot's account), channel join, plain-text chat (with 16 KiB UTF-8 safe truncation), attachment upload (`?saysave`), and 48 kHz mono PCM voice send/receive.
- Map auth/pin/channel errors to `ButlerError::Fatal`.
- **Gate**: `cargo build` succeeds with native `mumina-bot`; unit tests cover URI parsing, UTF-8 truncation, and fatal error mapping.

### Phase 3: External AI & Web Services (`src/services/` & `src/brain/`)
- Implement `SttClient` (`POST /api/v1/transcribe` multipart WAV + `GET /health`).
- Implement `TtsClient` (`POST /api/v1/tts` -> 48 kHz mono PCM + `GET /api/v1/voices` + `GET /health`).
- Implement `LlmClient` (Ollama `/api/chat` streaming, `think` parameter control, `<think>...</think>` stripping, sampling options, sentence-level chunking for low-latency TTS).
- Implement `WebSearcher` (bilingual EN/FI `should_search` heuristic + DuckDuckGo HTML scraping).
- Implement `Brain` + `Memory` (system prompt, bounded history, undo, reset, toggle, context injection).
- **Gate**: `wiremock` integration tests cover STT, TTS, Ollama streaming + think-tag stripping, and DuckDuckGo parsing; unit tests cover `should_search` and `Memory`.

### Phase 4: Native Wake Word Engine (`src/audio/wakeword.rs`)
- Implement `WakeWordDetector` trait and `ort`-based `openWakeWord` pipeline (48 kHz -> 16 kHz resampling, melspectrogram ONNX -> embedding ONNX -> wakeword classifier ONNX, `WAKEWORD_THRESHOLD`, `WAKEWORD_CONSECUTIVE_HITS`, per-user stream state).
- Support graceful fallback to transcript-level `ACTIVATION_KEYWORDS` when wakeword models are not configured/disabled.
- **Gate**: Unit tests with fake detector + integration tests verifying consecutive-hit threshold logic, stream isolation, and fallback mode.

### Phase 5: Music Catalog, Verifier & Recommender (`src/music/`)
- Extract the curated music catalog from git history (`modules/music_catalog.py`) into `data/music_catalog.toml` and implement `src/music/catalog.rs` (validated by a test that loads the real file).
- Implement `src/music/mod.rs` (direct `mumina-music-bot` command builders).
- Implement `src/music/verifier.rs` (iTunes + Deezer search/verification + bounded TTL cache).
- Implement `src/music/history.rs` (JSON load/save for history & dislikes, artist cooldown).
- Implement `src/music/recommender.rs` (DJ recommendation pipeline combining catalog, LLM DJ candidates, verifier, shuffle, dedup, cooldown, and dislikes).
- **Gate**: Comprehensive offline tests with mocked HTTP verifiers/LLM covering mood/genre routing, Finnish/English discovery, artist cooldown, dislikes, and catalog integrity.

### Phase 6: Command Routers & Bot Orchestrator (`src/commands/` & `src/bot/`)
- Implement `src/commands/text.rs` (plain-text replies for all `?` commands: `?help`, `?status`, `?search`, `?say`, `?saysave`, `?voice`, `?prompt`, `?memory`, `?forget`, `?undo`, `?listen`, `?play`, `?stop`, `?pause`, `?resume`, `?skip`, `?clear`, `?queue`, `?now`, `?volume`, `?repeat`, `?mode`, `?recommend`, `?surprise`, `?history`, `?dislike`, `?remind`, `?ping`).
- Implement `src/commands/intent.rs` and `src/commands/voice.rs` (wake-word stripping, `shut up` / Finnish shut-up immediate deterministic interruption, Tier 1 bilingual EN/FI voice triggers, Tier 2 gated LLM misheard & natural/relative command recovery — including `VolumeDelta` and natural EN/FI reminders — with strict enum + confidence + arg validation, vague/genre music vs concrete track routing, reminders, free-form LLM fallback).
- Implement `src/bot/{mod,state,speech,scheduler,audio_pipeline}.rs`:
  - Reconnect supervisor loop with fatal exit code 2 handling.
  - TTS worker with speech-generation interruption (on `shut up` and wake-word barge-in), chime playback, and optional `FAST_AUDIO_RESPONSES_ENABLED` precaching.
  - Natural-language spoken reminders and hourly room status report worker.
- **Gate**: End-to-end integration tests over `FakeTransport` covering voice commands (Tier 1 + Tier 2 misheard/relative recovery), text commands, `?saysave` attachment upload, `shut up` & wake-word barge-in interruption, and reconnect/fatal exit behavior.

### Phase 7: Packaging, Docs & Final Verification
- Update `mumina-butler.service` to execute the compiled Rust release binary (remove `.venv/bin/python` and `PYTHONUNBUFFERED`).
- Rewrite `README.md` for the Rust-only, Mumina-only bot (build, config, commands, systemd deployment, testing).
- Verify no stray Python/Mumble/botamusique/bridge references remain anywhere in the repo.
- **Gate**:
  ```bash
  cargo fmt --all -- --check
  cargo clippy --all-targets --all-features -- -D warnings
  cargo test --all-targets
  cargo build --release
  ```

---

## 5. Coding Standards for Agent Maintainability

1. **File size discipline**: Keep modules concise (≤ 600 lines). If a file grows beyond ~600 lines, split it by responsibility before adding more features.
2. **Error handling**:
   - No `.unwrap()` or `.expect()` in non-test production code (use `?`, explicit fallback, or `tracing::warn!`).
   - Use `thiserror` for structured domain errors; reserve `anyhow` for `main.rs` only.
3. **Logging**: Use `tracing` (`info!`, `warn!`, `error!`, `debug!`) with structured fields. Never use `println!` / `eprintln!` in library or bot code.
4. **Pure logic separated from I/O**: Command parsing, trigger matching, `should_search`, `<think>` stripping, UTF-8 truncation, and music command formatting must be pure functions with fast unit tests.
5. **No hidden state**: Pass dependencies explicitly via constructor structs or `Arc<dyn Trait>`. Avoid `OnceLock` / `lazy_static` for mutable runtime state (immutable compiled `Regex` via `std::sync::LazyLock` is fine).
6. **Bilingual parity**: Preserve both English and Finnish (`fi`) voice triggers, shut-up keywords, search heuristics, and music genre/mood words from the original Python implementation (check git history when porting).
7. **Clippy & formatting**: Every PR/commit must pass `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, and `cargo test`.
8. **Keep docs truthful**: Whenever you add/rename a config variable, command, or module, update `.env.example`, `README.md`, and `AGENTS.md` in the same change.

---

## 6. Quick Reference: Inspecting Legacy Python Behavior

After Phase 0 removes the Python files, inspect the original implementation via git history (using the commit immediately preceding Phase 0):

```bash
# Find the last Python commit
git log --oneline -n 10

# Read a specific legacy file
git show <py-commit>:handlers/voice.py
git show <py-commit>:modules/brain.py
git show <py-commit>:modules/recommender.py
git show <py-commit>:modules/music_catalog.py
```

Treat the legacy Python code as a **behavioral specification**, not a structural blueprint: preserve user-facing features, triggers, and API contracts while writing clean, idiomatic Rust.
