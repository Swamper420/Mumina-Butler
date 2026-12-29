# Mumina Butler 🎩

A voice-activated AI butler for [Mumina](https://github.com/Swamper420/Mumina), written in Rust.
It listens for a wake word, transcribes speech, answers with a local LLM, speaks back through TTS,
and runs the room's music, all on your own hardware.

It is a single binary. Mumina's `mumina-bot` crate runs in-process (QUIC, Ed25519 bot identity,
TOFU certificate pinning, Opus voice), and openWakeWord's ONNX models run natively through
ONNX Runtime, without any helper process.

## Features

| | |
|---|---|
| 🔔 **Wake word** | openWakeWord ONNX models (`hey_jarvis` by default, custom models supported), per-speaker streams, consecutive-hit gating, **barge-in**: say the wake word while the bot talks to interrupt it. Without models, transcript `ACTIVATION_KEYWORDS` are used instead. |
| 🎙️ **Speech-to-text** | External REST STT (`POST /api/v1/transcribe`, e.g. faster-whisper / CTranslate2 models) |
| 🧠 **LLM** | Ollama `/api/chat` streaming with `think` control and `<think>` stripping; replies are spoken sentence by sentence for low latency |
| 🗣️ **Text-to-speech** | External TTS (`POST /api/v1/tts`, `GET /api/v1/voices`), switchable voices, optional precached instant responses |
| 🗺️ **Voice commands** | Instant bilingual (English/Finnish) triggers, plus LLM recovery of misheard or natural phrasing ("volumj 15", "a bit quieter", "muistuta puolen tunnin päästä …") |
| 🎵 **Music** | Drives [`mumina-music-bot`](https://github.com/Swamper420/Mumina/blob/main/docs/BOTS.md) directly; LLM DJ whose picks are verified against iTunes / Deezer, a curated catalog, live Deezer discovery, artist cooldown and dislikes |
| 🌐 **Web search** | DuckDuckGo results injected into answers that need live information |
| ⏰ **Reminders & reports** | Spoken reminders; an hourly room status report |
| 💬 **Chat** | Full `?` command set in Mumina text chat (plain text, attachments for `?saysave`) |

## Requirements

- Rust 1.91 or newer (`cargo`)
- [ONNX Runtime](https://onnxruntime.ai) shared library (`libonnxruntime.so`) for the wake word.
  On Arch: `pacman -S onnxruntime`; elsewhere point `ONNXRUNTIME_LIB_PATH` at the library. Without
  it the bot still runs, in activation-keyword mode.
- A Mumina server v10.0 or newer (wire protocol v10) with bots allowed (`allow_bots = true`, the
  default). Older servers refuse the connection with a protocol mismatch (exit code 2).
- Ollama, an STT server and a TTS server reachable over HTTP
- Optional: `mumina-music-bot` (Mumina v10.0 or newer) on the same server
  for music; `ffmpeg` only if
  `TTS_RESPONSE_FORMAT` is not `wav`

## Quick start

```bash
cp .env.example .env     # set MUMINA_BOT_INVITE, service URLs
ollama pull gemma4-e2b   # or any model; set OLLAMA_MODEL
cargo build --release
./target/release/mumina-butler
```

### Joining a server

Mumina has no server password: a new Butler joins with a **bot invite**. Make one on the server
and set the printed link as `MUMINA_BOT_INVITE`:

```bash
mumina-server invite create --role bot --config /var/lib/mumina/mumina-server.toml
```

The link names the server and pins its certificate, so `MUMINA_SERVER` can stay empty. The invite is
used once, to create the Butler's account. After that the Butler signs in with its key in
`data/mumina/identity.key`. Keep that file: without it the Butler needs a new invite. If you remove
the invite from `.env` afterwards, set `MUMINA_SERVER` to the server's address; the certificate pin
is saved in `data/mumina/known_servers.txt`.

**Upgrading from Mumina v9:** update the server, the music bot and the Butler together. Nothing in
`.env` changes, and the Butler keeps its account.

**Upgrading from Mumina v8:** the server turns every known identity into an account, so a Butler
that keeps its `data/mumina/` needs no invite. Keep `MUMINA_SERVER` as it is and remove
`MUMINA_PASSWORD`, which is ignored.

Without an invite link, the first connection needs the certificate from a
`mumina://host:7474#sha256:...` link in `MUMINA_SERVER`, from `MUMINA_FINGERPRINT`, or from setting
`MUMINA_TRUST_ON_FIRST_USE=True` once.

The wake word models (`melspectrogram.onnx`, `embedding_model.onnx`, `hey_jarvis_v0.1.onnx`) are
downloaded into `data/wakeword/` on first start (`WAKEWORD_AUTO_DOWNLOAD=True`). Set
`WAKEWORD_LIBRARY=none` to rely on activation keywords in transcripts only.

Logging uses `RUST_LOG` (default `info`; e.g. `RUST_LOG=mumina_butler=debug`).

### Exit codes

| Code | Meaning |
|---|---|
| `0` | Clean shutdown (SIGINT / SIGTERM) |
| `2` | Fatal: invalid configuration, no account on the server, invalid invite, certificate pin mismatch, Mumina protocol mismatch, unknown target channel. Retrying cannot help. |
| `1` | Any other error |

Transient disconnects never exit: the bot waits `MUMINA_RECONNECT_DELAY` seconds and reconnects.

### systemd

`mumina-butler.service` runs the release binary from `/home/kone/mumina-butler` and sets
`RestartPreventExitStatus=2`, so systemd restarts the bot after crashes but not after fatal errors.

```bash
cargo build --release
sudo cp mumina-butler.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now mumina-butler
journalctl -u mumina-butler -f
```

## Commands

### Voice

With wake word models, say the wake word ("hey jarvis") and then the command. In keyword mode,
start the sentence with an activation keyword ("Obama, …"). Finnish works everywhere English does.

| Say | Does |
|---|---|
| `<anything>` | Free-form LLM conversation (with web search when it needs live info) |
| `play <song>` / `soita <kappale>` | Queue a concrete track (`!yplay`, or `!url` for links) |
| `play something chill` / `soita jazzia` / `music` | Mood, genre or open requests go to the DJ |
| `recommend <vibe>` / `suosittele …` | DJ pick |
| `more like this` / `samanlaista` · `surprise me` / `yllätä` | Similar to the last track · random pick |
| `stop` · `pause` · `resume` / `jatka` · `skip` / `seuraava` | Playback |
| `volume 40` / `äänenvoimakkuus 40` · `louder` / `kovemmalle` · `quieter` / `hiljemmalle` | Volume (relative steps of 5) |
| `repeat <n>` / `toista` · `mode one-shot / repeat / random` | Repeat and playback mode |
| `file <name>` / `tiedosto` | Play from the music bot's local cache (`!local`) |
| `remind me in 10 minutes to …` / `muistuta minua 10 minuutin kuluttua …` | Spoken reminder |
| `what song is this` / `mikä soi` | Says the current song |
| `forget` / `unohda` · `status` / `tilanne` · `ping` / `oletko siellä` | Memory, status, ping |
| `shut up` / `ole hiljaa` | Stop speaking immediately (never sent to the LLM) |

#### Just say what you want

With a decision model (`DECISION_API_URL`), commands need no fixed wording. Hints, complaints,
misheard words and several requests at once all work, in English and Finnish:

| Say | Does |
|---|---|
| "my ears hurt" / "mun korvat särkee" | Turns the music down |
| "a bit more" / "vielä vähän" · "whoa, too much" | Continues / reverses the last change |
| "I'm so sick of this one" / "en jaksa enää tätä biisiä" | Skips |
| "never play this garbage again" / "älä ikinä soita tätä enää" | Dislikes and skips the current song |
| "who sings this" / "kuka tän esittää" · "what comes after this" | Says the current / next songs |
| "play another one from this band" | Knows which song is playing |
| "vaihda tää ja laita vähän kovempaa" | Both, in order |
| "poke me in twenty minutes, the laundry is done" | Reminder |
| "when does the next train leave" | Conversation, although it contains "next" |

Exact commands (`skip`, `volume 40`, `ole hiljaa`) still run instantly without the model;
everything else takes about two seconds. If the model fails or takes longer than `DECISION_TIMEOUT`,
the built-in classifier takes over and the model is retried after 30 seconds. The model is sent
the transcript, the current song, the volume and the last command.

#### Built-in classifier

Without a decision model, trigger words anywhere in the sentence select the command.
Short utterances that match no trigger (at most `VOICE_INTENT_LLM_MAX_WORDS` words) are classified
by the LLM into one of the commands above, using structured JSON output. The result is accepted
only if it clears `VOICE_INTENT_LLM_MIN_CONFIDENCE` and its arguments validate. Otherwise the
utterance is answered as conversation.

### Text chat

| Command | Does |
|---|---|
| `? <anything>` | Understood like speech: `? a bit quieter`, `? vaihda biisi`. Loose arguments such as `?volume a bit lower` need the decision model |
| `?help` · `?status` · `?ping` | Command list · component health · pong |
| `?search <query>` | Web search, summarized aloud |
| `?say <text>` · `?saysave <text>` | Speak text · speak it and post it as a WAV attachment |
| `?voice [name]` | List voices / switch the TTS voice |
| `?prompt [text\|reset]` | Show / set / reset the system prompt |
| `?memory` · `?forget` · `?undo` | Toggle memory · wipe it · drop the last exchange |
| `?listen` | Toggle voice listening |
| `?remind [in] <n> <seconds\|minutes\|hours> [about] <message>` | Spoken reminder |
| `?play <query\|url>` | Queue a track (moods and genres go to the DJ) |
| `?recommend [vibe] [2-5]` · `?surprise` | DJ picks |
| `?history` · `?dislike` | Recently played · skip and never recommend the current track again |
| `?stop` `?pause` `?resume` `?skip` `?seek <1:30\|+15\|-10>` `?clear` `?queue` `?now` | Playback |
| `?volume <0-100>` · `?repeat <n>` · `?mode <one-shot\|repeat\|random>` | Playback settings |

## Music

The Butler controls `mumina-music-bot` through the bot's player panel. Its
commands travel through the Mumina server as typed requests, the same way the desktop
music player sends them. Nothing is posted in chat, and it works wherever the two bots run.
`?now` and `?queue` are answered from the panel's published state. If the music bot refuses a
command (no search results, a bad link), the Butler says so in chat. Set `MUMINA_MUSIC_BOT`
when several music bots are online; otherwise the one in the Butler's channel is used.

The music bot still posts its own "now playing" announcements unless it runs with
`--no-chat-announce`.

If no music bot publishes a player panel (or the panel stream closed), the Butler falls back to chat commands
(turn this off with `MUMINA_MUSIC_CHAT_FALLBACK=False`):

| Action | Command |
|---|---|
| Search and play / play a URL | `!yplay <query>` / `!url <url>` |
| Local cached file | `!local <name>` |
| Resume, pause, stop, skip, clear | `!play` `!pause` `!stop` `!skip` `!clear` |
| Volume, now playing, queue | `!volume <0-100>` `!np` `!queue` |
| Repeat off / one / all, shuffle | `!repeat off` `!repeat one` `!repeat all` `!shuffle` |

Recommendations never invent songs. LLM suggestions are kept only if iTunes or Deezer confirms
them. They are mixed with live Deezer discovery (curated playlists and related artists) and the
curated catalog in `data/music_catalog.toml`, which you can edit. Picks avoid recent tracks, recent
artists (`RECOMMENDER_ARTIST_COOLDOWN`) and disliked tracks. History lives in
`data/music_history.json` and dislikes in `data/music_dislikes.json`.

## Configuration

Everything is read once at startup from the environment and `.env`; invalid values exit with
code 2. [`.env.example`](.env.example) lists every variable with its default and a short
explanation. The groups are:

| Group | Variables |
|---|---|
| Mumina | `MUMINA_SERVER`, `MUMINA_BOT_INVITE`, `MUMINA_FINGERPRINT`, `MUMINA_TRUST_ON_FIRST_USE`, `MUMINA_DATA_DIR`, `MUMINA_BOT_USERNAME`, `MUMINA_TARGET_CHANNEL`, `MUMINA_IGNORED_USERS`, `MUMINA_BITRATE_KBPS`, `MUMINA_RECONNECT_DELAY`, `MUMINA_MUSIC_BOT`, `MUMINA_MUSIC_CHAT_FALLBACK`, `IGNORE_BOT_AUDIO` |
| LLM | `OLLAMA_HOST`, `OLLAMA_MODEL`, `LLM_DISABLE_THINKING`, `OLLAMA_THINK`, `OLLAMA_THINK_BUFFER`, `LLM_TEMPERATURE`, `LLM_TOP_K`, `LLM_TOP_P`, `LLM_REPEAT_PENALTY`, `LLM_REPEAT_LAST_N`, `LLM_MAX_TOKENS`, `LLM_CONTEXT_SIZE`, `LLM_MAX_HISTORY`, `OLLAMA_KEEP_ALIVE`, `OLLAMA_TIMEOUT`, `OLLAMA_CONNECT_TIMEOUT`, `MEMORY_ENABLED`, `SYSTEM_PROMPT` |
| Web search | `WEB_SEARCH_ENABLED`, `WEB_SEARCH_MAX_RESULTS` |
| STT | `STT_API_URL`, `STT_BEAM_SIZE`, `STT_VAD_FILTER`, `STT_WORD_TIMESTAMPS`, `STT_INITIAL_PROMPT`, `STT_TIMEOUT` |
| TTS | `TTS_API_URL`, `TTS_VOICE`, `TTS_LANGUAGE`, `TTS_SPEED`, `TTS_NUM_STEP`, `TTS_GUIDANCE_SCALE`, `TTS_RESPONSE_FORMAT`, `TTS_SEED`, `TTS_TIMEOUT` |
| Wake word | `WAKEWORD_LIBRARY`, `WAKEWORD_MODEL_DIR`, `WAKEWORD_BUILTIN_MODELS`, `WAKEWORD_MODEL_PATHS`, `WAKEWORD_AUTO_DOWNLOAD`, `WAKEWORD_THRESHOLD`, `WAKEWORD_CONSECUTIVE_HITS`, `WAKEWORD_BARGE_IN`, `ONNXRUNTIME_LIB_PATH`, `ACTIVATION_KEYWORDS`, `SHUTUP_KEYWORDS` |
| Decision model | `DECISION_API_URL`, `DECISION_MODEL`, `DECISION_TIMEOUT` |
| Voice intents | `VOICE_INTENT_LLM_ENABLED`, `VOICE_INTENT_LLM_MAX_WORDS`, `VOICE_INTENT_LLM_MIN_CONFIDENCE` |
| Audio | `SILENCE_THRESHOLD`, `MIN_AUDIO_LENGTH`, `MAX_AUDIO_BUFFER_SECONDS`, `POLL_RATE`, `CHIME_FILE` |
| Fast audio | `FAST_AUDIO_RESPONSES_ENABLED`, `FAST_AUDIO_CACHE_DIR`, `FAST_WAKEWORD_RESPONSES`, `FAST_ACTION_<CATEGORY>` |
| Misc | `HOURLY_REPORT_ENABLED`, `SAYSAVE_SAVE_DIR` |
| Music | `MUSIC_CATALOG_FILE`, `MUSIC_HISTORY_FILE`, `MUSIC_DISLIKES_FILE`, `RECOMMENDER_MAX_HISTORY`, `RECOMMENDER_ARTIST_COOLDOWN`, `RECOMMENDER_ITUNES_LIMIT`, `RECOMMENDER_ITUNES_TIMEOUT`, `RECOMMENDER_USE_DEEZER`, `RECOMMENDER_NUM_CANDIDATES`, `RECOMMENDER_LLM_TOKENS`, `RECOMMENDER_LLM_TEMPERATURE`, `RECOMMENDER_SHUFFLE`, `RECOMMENDER_CACHE_TTL`, `RECOMMENDER_VERIFY_CACHE_SIZE`, `RECOMMENDER_FALLBACK_TRACKS` |

## Architecture

```text
main.rs            config, tracing, SIGINT/SIGTERM, exit codes
bot/               Butler context, reconnect supervisor, speech queue (interruption),
                   audio pipeline, reminders and hourly report, production wiring
transport/         MuminaTransport trait; native mumina-bot implementation; music-bot panel
                   requests; test fake
audio/             48 kHz PCM, WAV, resampling, VAD buffering, openWakeWord (ONNX)
services/          STT, TTS, Ollama LLM, decision model, DuckDuckGo search (each behind a trait)
brain/             system prompt, bounded conversation memory, reply streaming
music/             mumina-music-bot commands, catalog, verifier, discovery, history, DJ
commands/          text commands, voice routing, decision model router, two-tier classifier
```

Every external side effect sits behind a trait (`MuminaTransport`, `SttClient`, `TtsClient`,
`LlmClient`, `DecisionClient`, `WebSearcher`, `WakeWordDetector`, `TrackVerifier`, `TrackDiscovery`, `HistoryStore`,
`VoiceIntentClassifier`), so all behaviour is tested offline. [AGENTS.md](AGENTS.md) is the
architectural contract.

## Development

```bash
cargo fmt --all -- --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test --all-targets
cargo build --release
```

The tests need no network or servers. HTTP services are mocked with `wiremock`, and the bot is
exercised end to end over an in-memory `FakeTransport`. One extra test checks the real
openWakeWord models against recorded speech and runs only when `MUMINA_BUTLER_OWW_DIR` points at a
directory containing the models. Another measures how well the decision model understands the
English and Finnish phrases in `tests/fixtures/intents.tsv` and needs its server:

```bash
MUMINA_BUTLER_LIVE_DECISION=https://host cargo test --test live_decision -- --nocapture
```
