# Changelog

All notable changes to this project will be documented in this file.

## [0.1.10] - 2026-12-30

### Changed
- **Mumina protocol v10**: Bumped the pinned `mumina-bot` / `mumina-session` / `mumina-protocol` revision to the Mumina v10.0.0 release (wire protocol v10). Protocol v10 is not backward compatible: the Butler now needs a Mumina v10.0+ server (and a v10 `mumina-music-bot` for chat-free music control), and a v9 server is refused with a protocol mismatch (fatal, exit code 2).
- Voice uses its own connection to the server and carries redundant audio, so lost packets cut fewer words out of what the Butler hears and says. This comes with `mumina-bot`; if that connection fails, voice falls back to the main one.
- Queueing a song waits up to 330 seconds for the music bot instead of 120, because v10 music bots add playlist links whole instead of stopping at 100 songs.
- Building needs Rust 1.91 or newer.

### Upgrading
- Upgrade the server, the music bot and the Butler together. No settings change, and the Butler keeps its account as long as it keeps `data/mumina/identity.key`.

## [0.1.9] - 2026-12-28

### Added
- **Say it your way**: with a decision model (`DECISION_API_URL`, any OpenAI-compatible server such as llama.cpp), voice commands need no fixed wording. Hints, complaints, misheard words and several requests at once are understood in English and Finnish: "my ears hurt", "en jaksa enää tätä biisiä", "vaihda tää ja laita vähän kovempaa". The model knows the volume, the current song and the last command, so "a bit more", "too much" and "another one from this band" work too.
- Voice commands for what is playing, what comes next, clearing the queue and disliking the current song.
- Free text in chat: `? a bit quieter`. With a decision model, `?volume`, `?seek`, `?repeat`, `?mode` and `?remind` also accept loose wording (`?volume a bit lower`).
- `DECISION_API_URL`, `DECISION_MODEL` and `DECISION_TIMEOUT`. `?status` shows the decision model.

### Changed
- With a decision model, a command word inside a sentence no longer triggers the command ("when does the next train leave" is a question, not a skip). Exact commands such as `skip` or `volume 40` still run instantly, and the built-in classifier takes over when the model is slow or unavailable.
- An unknown `?` command gets a hint instead of silence.
- "stop talking" is a default `SHUTUP_KEYWORDS` entry.

### Fixed
- Disliking, or asking for more like this, now refers to the song that is playing instead of the last one queued.
- "laita musiikki hiljaa" is about the music volume and no longer silences the Butler.

### Upgrading
- Vague commands stay off until `DECISION_API_URL` is set. That server is then sent what people say to the Butler (except exact commands), the current song, the volume and the last command.

## [0.1.8] - 2026-12-28

### Changed
- **Mumina protocol v9**: Bumped the pinned `mumina-bot` / `mumina-protocol` revision to the Mumina v9.0.0 release (wire protocol v9), and replaced `mumina-client-core` with the smaller `mumina-session`. Protocol v9 is not backward compatible: the Butler now needs a Mumina v9.0+ server (and a v9 `mumina-music-bot` for chat-free music control), and a v8 server is refused with a protocol mismatch (fatal, exit code 2).
- **Invites replace the server password**: a new Butler joins with a bot invite link in `MUMINA_BOT_INVITE` (`mumina-server invite create --role bot`). The link also names the server and pins its certificate, so `MUMINA_SERVER` can stay empty. The invite is used once; later starts sign in with `data/mumina/identity.key`.
- A missing account or an invalid invite is fatal (exit code 2). A full or rate-limiting server is retried after `MUMINA_RECONNECT_DELAY`.

### Removed
- `MUMINA_PASSWORD`. If it is still set, it is ignored with a warning.

### Fixed
- Someone talking from two devices of one account (new in v9) is heard as two separate voice streams instead of one garbled one, and is named once in the hourly report.

### Upgrading
- Upgrade the server, the music bot and the Butler together. A Butler that was already on the server keeps its account as long as it keeps `data/mumina/identity.key`; it needs no invite.

## [0.1.7] - 2026-12-20

### Changed
- **Mumina protocol v8**: Bumped the pinned `mumina-bot` / `mumina-client-core` / `mumina-protocol` revision to the Mumina v8.0.0 release (wire protocol v8). Protocol v8 is not backward compatible: the Butler now needs a Mumina v8.0+ server (and a v8 `mumina-music-bot` for chat-free music control), and a v7 server is refused with a protocol mismatch (fatal, exit code 2).
- The bot-panel music types (`MusicRequest` / `MusicPanel`) are unchanged in v8, so music control behaves exactly as before.

## [0.1.6] - 2026-12-16

### Changed
- **Mumina protocol v7**: Bumped the pinned `mumina-bot` / `mumina-client-core` / `mumina-protocol` revision to the Mumina v7.0.0 release (wire protocol v7). Protocol v7 is not backward compatible: the Butler now needs a Mumina v7.0+ server (and a v7 `mumina-music-bot` for chat-free music control), and a v6 server is refused with a protocol mismatch (fatal, exit code 2).
- If a server admin kicks the Butler (a v7 moderation feature), the session ends like any other disconnect, and the Butler rejoins after `MUMINA_RECONNECT_DELAY`.

## [0.1.5] - 2026-12-13

### Changed
- **Mumina protocol v6**: Bumped the pinned `mumina-bot` / `mumina-client-core` / `mumina-protocol` revision to the Mumina v6.12.0 release (wire protocol v6). Protocol v6 is not backward compatible: the Butler now needs a Mumina v6.12+ server, and a v5 server is refused with a protocol mismatch (fatal, exit code 2).
- `?clear` / voice "clear the queue" sends the music bot's current `queue_revision` with `ClearQueue`, as protocol v6 requires. If the queue changed in the meantime (a song finished or was queued), the request is retried once against the fresh panel.
- The chat-command fallback (`MUMINA_MUSIC_CHAT_FALLBACK`) now covers a missing music-bot panel or a closed panel stream; every protocol v6 server supports bot panels.

## [0.1.4] - 2026-12-11

### Changed
- **Chat-free music control**: Music commands now go straight to `mumina-music-bot` through its player panel (Mumina v6.8+ `BotPanel` stream) instead of `!` chat commands, so nothing is posted in chat. This works when the bots run on different hosts. `?now` / `?queue` are answered from the published panel. The volume is read from the panel on connect and before relative changes. Songs to queue are delivered in order by a background worker, and music-bot refusals are reported in chat.
- **Mumina v6.9.0**: Bumped the pinned `mumina-bot` / `mumina-client-core` revision to the v6.9.0 release and added `mumina-protocol` for typed music requests.

### Added
- `MUMINA_MUSIC_BOT`: nickname of the music bot to control (default: the one in the Butler's channel, else any).
- `MUMINA_MUSIC_CHAT_FALLBACK` (default `True`): post `!` chat commands when the server or music bot predates player panels.

## [0.1.3] - 2026-12-11

### Changed
- **Shorter LLM answers**: Strengthened `DEFAULT_SYSTEM_PROMPT` to keep replies to 1–2 short sentences (under ~35 words, no lists/markdown) and lowered default `LLM_MAX_TOKENS` from `1024` to `256`.

### Fixed
- **Volume sync across restarts**: Queries `!volume` on connect when a music bot is present in the channel and syncs `last_volume` from `Volume: <n>%` / `Volume set to <n>%.` chat messages.

## [0.1.2] - 2026-12-11

### Added
- **Seek command**: Added `seek` voice commands (Tier 1 bilingual EN/FI like `"fast forward 30 seconds"`, `"rewind"`, `"seek to 1:30"`, `"kelaa 10 sekuntia taaksepäin"`, plus Tier 2 LLM recovery) and `?seek <1:30|+15|-10>` chat command targeting `mumina-music-bot`'s `!seek`.

### Changed
- **Volume step**: Reduced relative voice volume adjustment step (`VOLUME_STEP`) from `15` to `5` (`±15` for `"much"`/`"paljon"`).

### Fixed
- **Topicless voice reminders**: Spoken reminders without a topic (e.g. `"remind me in 20 minutes"`, `"muistuta minua 20 minuutin kuluttua"`) now schedule directly in Tier 1 with `"time is up"` / `"aika on täysi"`.
- **Repeat negation/off**: Phrases like `"don't repeat"`, `"älä toista"`, `"remove repeat"`, `"poista toisto"`, and `"repeat off"` now map to `!repeat off` instead of `!repeat one`.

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
