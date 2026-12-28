//! Typed, validated configuration loaded once at startup from the environment (and `.env`).
//!
//! Nothing here is mutated at runtime: runtime-mutable settings (active TTS voice, listening
//! toggle, dynamic system prompt, ...) live in `bot::state::BotState`.

mod decision;
mod env;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Duration;

pub use self::decision::DecisionConfig;
use self::env::Env;
use crate::error::{ButlerError, Result};

pub const DEFAULT_SYSTEM_PROMPT: &str = "You are 'Obama', a smooth and savvy digital butler from \
the 2000s. Always respond in English, very briefly and naturally for spoken voice chat: 1 to 2 \
short sentences (under 35 words) unless the user explicitly asks for more detail. Never use \
markdown, bullet points, or lists.";

const DEFAULT_SHUTUP: &str =
    "shut up,shutup,be quiet,stop talking,turpa kiinni,ole hiljaa,tuki turpasi,hiljaa,vaienna";
const DEFAULT_FAST_WAKE: &str = "Kyllä?, [naurahdus], Kuuntelen..., Niin?, Herra?, Nii";

/// Spoken action confirmations (`FAST_ACTION_<CATEGORY>`), used when fast audio is enabled.
pub const FAST_ACTION_DEFAULTS: &[(&str, &str)] = &[
    ("MUSIC", "Haetaan musiikkia..."),
    ("SEARCH", "Haetaan ajantasaista tietoa..."),
    ("THINK", "Hetkinen..."),
    ("MEMORY", "Tyhjennetään muistia..."),
    ("STOP", "Pysäytetään..."),
    ("VOLUME", "Säädetään äänenvoimakkuutta..."),
    ("MODE", "Vaihdetaan tilaa..."),
    ("SKIP", "Ohitetaan..."),
    ("RESUME", "Jatketaan..."),
    ("FILE", "Toistetaan tiedostoa..."),
    ("REPEAT", "Asetetaan toisto..."),
    ("REMIND", "Asetetaan muistutus..."),
    ("STATUS", "Tarkistetaan tilaa..."),
    ("PING", "Tarkistetaan yhteyttä..."),
];

#[derive(Debug, Clone)]
pub struct MuminaConfig {
    /// `host[:port]` or a `mumina://host:port#sha256:...` link. Empty when only `invite` is set.
    /// May carry an invite token: log [`Self::server_address`] instead.
    pub server: String,
    /// Bot invite link (`mumina://...?invite=...`), redeemed when the server does not know the
    /// bot's identity yet. Secret.
    pub invite: Option<String>,
    pub fingerprint: Option<String>,
    pub trust_on_first_use: bool,
    pub data_dir: PathBuf,
    pub bitrate_kbps: u16,
    pub username: String,
    pub target_channel: String,
    pub ignored_users: Vec<String>,
    pub reconnect_delay: Duration,
    /// Nickname of the `mumina-music-bot` to control (`None`: the one in our channel, else any).
    pub music_bot: Option<String>,
    /// Post `!` chat commands when the music bot cannot be reached through its player panel
    /// (no music bot publishes a panel, or the panel stream closed).
    pub music_chat_fallback: bool,
}

impl MuminaConfig {
    /// Where the bot connects, without the invite token a link may carry (safe to log).
    #[must_use]
    pub fn server_address(&self) -> &str {
        let link = match self.server.trim() {
            "" => self.invite.as_deref().unwrap_or_default(),
            server => server,
        };
        redact_link(link)
    }
}

/// A server link without its query and fragment, which may hold an invite token.
#[must_use]
pub fn redact_link(link: &str) -> &str {
    link.split(['?', '#']).next().unwrap_or_default().trim()
}

#[derive(Debug, Clone)]
pub struct AudioConfig {
    /// Silence after the last packet that ends an utterance.
    pub silence_threshold: Duration,
    /// Shortest utterance worth transcribing.
    pub min_audio_length: Duration,
    /// Longest utterance kept per speaker (older audio is dropped).
    pub max_buffer: Duration,
    pub poll_rate: Duration,
    pub ignore_bot_audio: bool,
    pub chime_file: PathBuf,
}

#[derive(Debug, Clone)]
pub struct WakeWordConfig {
    /// `false` when `WAKEWORD_LIBRARY` is `none`/`off`: transcript keywords only.
    pub enabled: bool,
    pub model_dir: PathBuf,
    pub model_paths: Vec<PathBuf>,
    pub builtin_models: Vec<String>,
    pub threshold: f32,
    pub consecutive_hits: u32,
    pub barge_in: bool,
    pub auto_download: bool,
    /// Explicit ONNX Runtime shared library (`libonnxruntime.so`); system paths otherwise.
    pub onnxruntime_path: Option<PathBuf>,
}

/// The Ollama `think` request parameter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ThinkSetting {
    Enabled,
    Disabled,
    /// `low` / `medium` / `high` / `max`.
    Level(String),
}

#[derive(Debug, Clone)]
pub struct LlmConfig {
    pub host: String,
    pub model: String,
    pub keep_alive: String,
    pub timeout: Duration,
    pub connect_timeout: Duration,
    pub think: ThinkSetting,
    pub think_buffer: u32,
    pub max_tokens: u32,
    pub context_size: u32,
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub repeat_penalty: f32,
    pub repeat_last_n: i32,
    pub max_history: usize,
    pub memory_enabled: bool,
    pub system_prompt: String,
}

#[derive(Debug, Clone)]
pub struct SttConfig {
    pub api_url: String,
    pub beam_size: u32,
    pub vad_filter: bool,
    pub word_timestamps: bool,
    pub initial_prompt: Option<String>,
    pub timeout: Duration,
}

#[derive(Debug, Clone)]
pub struct TtsConfig {
    pub api_url: String,
    pub voice: String,
    pub language: String,
    pub speed: f32,
    pub num_step: u32,
    pub guidance_scale: f32,
    pub response_format: String,
    pub seed: i64,
    pub timeout: Duration,
}

#[derive(Debug, Clone)]
pub struct SearchConfig {
    pub enabled: bool,
    pub max_results: usize,
}

#[derive(Debug, Clone)]
pub struct FastAudioConfig {
    pub enabled: bool,
    pub cache_dir: PathBuf,
    pub wakeword_responses: Vec<String>,
    /// Category (`MUSIC`, `SEARCH`, ...) -> spoken phrase.
    pub actions: BTreeMap<String, String>,
}

#[derive(Debug, Clone)]
pub struct RecommenderConfig {
    pub catalog_file: PathBuf,
    pub history_file: PathBuf,
    pub dislikes_file: PathBuf,
    pub max_history: usize,
    pub artist_cooldown: usize,
    pub itunes_limit: u32,
    pub http_timeout: Duration,
    pub use_deezer: bool,
    pub num_candidates: usize,
    pub llm_tokens: u32,
    pub llm_temperature: f32,
    pub shuffle: bool,
    pub cache_ttl: Duration,
    pub verify_cache_size: usize,
    /// Optional override of the curated fallback pool (`RECOMMENDER_FALLBACK_TRACKS`, `||`-separated).
    pub fallback_tracks: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct VoiceIntentConfig {
    pub llm_enabled: bool,
    pub llm_max_words: usize,
    pub llm_min_confidence: f32,
}

#[derive(Debug, Clone)]
pub struct Config {
    pub mumina: MuminaConfig,
    pub audio: AudioConfig,
    pub wakeword: WakeWordConfig,
    pub llm: LlmConfig,
    pub stt: SttConfig,
    pub tts: TtsConfig,
    pub search: SearchConfig,
    pub fast_audio: FastAudioConfig,
    pub recommender: RecommenderConfig,
    pub voice_intent: VoiceIntentConfig,
    pub decision: DecisionConfig,
    pub activation_keywords: Vec<String>,
    pub shutup_keywords: Vec<String>,
    pub hourly_report_enabled: bool,
    pub saysave_dir: PathBuf,
}

impl Config {
    /// Load `.env` (if present) and parse the process environment.
    pub fn from_env() -> Result<Self> {
        // A missing `.env` is fine; a malformed one is a configuration error.
        match dotenvy::dotenv() {
            Ok(_) => {}
            Err(err) if err.not_found() => {}
            Err(err) => return Err(ButlerError::FatalConfig(format!(".env: {err}"))),
        }
        Self::from_lookup(|key| std::env::var(key).ok())
    }

    /// Parse from any key lookup (tests pass a map instead of touching the process env).
    pub fn from_lookup(lookup: impl Fn(&str) -> Option<String>) -> Result<Self> {
        let env = Env { lookup: &lookup };
        if env.optional("MUMINA_PASSWORD").is_some() {
            tracing::warn!(
                "MUMINA_PASSWORD is ignored: Mumina v9 has no server password; a new bot joins \
                 with MUMINA_BOT_INVITE"
            );
        }
        let invite = env.optional("MUMINA_BOT_INVITE");
        // An invite link names its server, so the default address only applies without one.
        let default_server = if invite.is_some() {
            ""
        } else {
            "127.0.0.1:7474"
        };
        let config = Self {
            mumina: MuminaConfig {
                server: env.string("MUMINA_SERVER", default_server),
                invite,
                fingerprint: env.optional("MUMINA_FINGERPRINT"),
                trust_on_first_use: env.boolean("MUMINA_TRUST_ON_FIRST_USE", false)?,
                data_dir: env.path("MUMINA_DATA_DIR", "data/mumina"),
                bitrate_kbps: env.parse("MUMINA_BITRATE_KBPS", 64)?,
                username: env.string("MUMINA_BOT_USERNAME", "Obama"),
                target_channel: env.string("MUMINA_TARGET_CHANNEL", "General"),
                ignored_users: env.list("MUMINA_IGNORED_USERS", "YoMusicBot,MusicBot", ','),
                reconnect_delay: env.seconds("MUMINA_RECONNECT_DELAY", 5.0)?,
                music_bot: env.optional("MUMINA_MUSIC_BOT"),
                music_chat_fallback: env.boolean("MUMINA_MUSIC_CHAT_FALLBACK", true)?,
            },
            audio: AudioConfig {
                silence_threshold: env.seconds("SILENCE_THRESHOLD", 0.5)?,
                min_audio_length: env.seconds("MIN_AUDIO_LENGTH", 0.3)?,
                max_buffer: env.seconds("MAX_AUDIO_BUFFER_SECONDS", 10.0)?,
                poll_rate: env.seconds("POLL_RATE", 0.1)?,
                ignore_bot_audio: env.boolean("IGNORE_BOT_AUDIO", true)?,
                chime_file: env.path("CHIME_FILE", "chime.wav"),
            },
            wakeword: WakeWordConfig {
                enabled: !matches!(
                    env.string("WAKEWORD_LIBRARY", "openwakeword")
                        .to_lowercase()
                        .as_str(),
                    "none" | "off" | "disabled" | "false"
                ),
                model_dir: env.path("WAKEWORD_MODEL_DIR", "data/wakeword"),
                model_paths: env
                    .list("WAKEWORD_MODEL_PATHS", "", ',')
                    .into_iter()
                    .map(PathBuf::from)
                    .collect(),
                builtin_models: env.list("WAKEWORD_BUILTIN_MODELS", "hey_jarvis", ','),
                threshold: env.parse("WAKEWORD_THRESHOLD", 0.5)?,
                consecutive_hits: env.parse("WAKEWORD_CONSECUTIVE_HITS", 2)?,
                barge_in: env.boolean("WAKEWORD_BARGE_IN", true)?,
                auto_download: env.boolean("WAKEWORD_AUTO_DOWNLOAD", true)?,
                onnxruntime_path: env
                    .optional("ONNXRUNTIME_LIB_PATH")
                    .or_else(|| env.optional("ORT_DYLIB_PATH"))
                    .map(PathBuf::from),
            },
            llm: LlmConfig {
                host: env.url("OLLAMA_HOST", "http://localhost:11434"),
                model: env.string("OLLAMA_MODEL", "gemma4-e2b"),
                keep_alive: env.string("OLLAMA_KEEP_ALIVE", "15m"),
                timeout: env.seconds("OLLAMA_TIMEOUT", 60.0)?,
                connect_timeout: env.seconds("OLLAMA_CONNECT_TIMEOUT", 3.0)?,
                think: parse_think(
                    env.optional("OLLAMA_THINK").as_deref(),
                    env.boolean("LLM_DISABLE_THINKING", true)?,
                )?,
                think_buffer: env.parse("OLLAMA_THINK_BUFFER", 1024)?,
                max_tokens: env.parse("LLM_MAX_TOKENS", 256)?,
                context_size: env.parse("LLM_CONTEXT_SIZE", 8192)?,
                temperature: env.parse("LLM_TEMPERATURE", 0.4)?,
                top_k: env.parse("LLM_TOP_K", 50)?,
                top_p: env.parse("LLM_TOP_P", 0.9)?,
                repeat_penalty: env.parse("LLM_REPEAT_PENALTY", 1.1)?,
                repeat_last_n: env.parse("LLM_REPEAT_LAST_N", 128)?,
                max_history: env.parse("LLM_MAX_HISTORY", 20)?,
                memory_enabled: env.boolean("MEMORY_ENABLED", true)?,
                system_prompt: env.string("SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT),
            },
            stt: SttConfig {
                api_url: env.url("STT_API_URL", "http://localhost:8001"),
                beam_size: env.parse("STT_BEAM_SIZE", 5)?,
                vad_filter: env.boolean("STT_VAD_FILTER", true)?,
                word_timestamps: env.boolean("STT_WORD_TIMESTAMPS", false)?,
                initial_prompt: env.optional("STT_INITIAL_PROMPT"),
                timeout: env.seconds("STT_TIMEOUT", 15.0)?,
            },
            tts: TtsConfig {
                api_url: env.url("TTS_API_URL", "http://localhost:8000"),
                voice: env.string("TTS_VOICE", "mieto_fi"),
                language: env.string("TTS_LANGUAGE", "fi"),
                speed: env.parse("TTS_SPEED", 1.0)?,
                num_step: env.parse("TTS_NUM_STEP", 32)?,
                guidance_scale: env.parse("TTS_GUIDANCE_SCALE", 2.0)?,
                response_format: env.string("TTS_RESPONSE_FORMAT", "wav").to_lowercase(),
                seed: env.parse("TTS_SEED", 42)?,
                timeout: env.seconds("TTS_TIMEOUT", 30.0)?,
            },
            search: SearchConfig {
                enabled: env.boolean("WEB_SEARCH_ENABLED", true)?,
                max_results: env.parse("WEB_SEARCH_MAX_RESULTS", 3)?,
            },
            fast_audio: FastAudioConfig {
                enabled: env.boolean("FAST_AUDIO_RESPONSES_ENABLED", false)?,
                cache_dir: env.path("FAST_AUDIO_CACHE_DIR", "data/precached_audio"),
                wakeword_responses: env.list("FAST_WAKEWORD_RESPONSES", DEFAULT_FAST_WAKE, ','),
                actions: FAST_ACTION_DEFAULTS
                    .iter()
                    .map(|(cat, phrase)| {
                        let key = format!("FAST_ACTION_{cat}");
                        ((*cat).to_string(), env.string(&key, phrase))
                    })
                    .collect(),
            },
            recommender: RecommenderConfig {
                catalog_file: env.path("MUSIC_CATALOG_FILE", "data/music_catalog.toml"),
                history_file: env.path("MUSIC_HISTORY_FILE", "data/music_history.json"),
                dislikes_file: env.path("MUSIC_DISLIKES_FILE", "data/music_dislikes.json"),
                max_history: env.parse("RECOMMENDER_MAX_HISTORY", 50)?,
                artist_cooldown: env.parse("RECOMMENDER_ARTIST_COOLDOWN", 6)?,
                itunes_limit: env.parse("RECOMMENDER_ITUNES_LIMIT", 8)?,
                http_timeout: env.seconds("RECOMMENDER_ITUNES_TIMEOUT", 5.0)?,
                use_deezer: env.boolean("RECOMMENDER_USE_DEEZER", true)?,
                num_candidates: env.parse("RECOMMENDER_NUM_CANDIDATES", 7)?,
                llm_tokens: env.parse("RECOMMENDER_LLM_TOKENS", 450)?,
                llm_temperature: env.parse("RECOMMENDER_LLM_TEMPERATURE", 0.9)?,
                shuffle: env.boolean("RECOMMENDER_SHUFFLE", true)?,
                cache_ttl: env.seconds("RECOMMENDER_CACHE_TTL", 3600.0)?,
                verify_cache_size: env.parse("RECOMMENDER_VERIFY_CACHE_SIZE", 250)?,
                fallback_tracks: env.list("RECOMMENDER_FALLBACK_TRACKS", "", '|'),
            },
            voice_intent: VoiceIntentConfig {
                llm_enabled: env.boolean("VOICE_INTENT_LLM_ENABLED", true)?,
                llm_max_words: env.parse("VOICE_INTENT_LLM_MAX_WORDS", 8)?,
                llm_min_confidence: env.parse("VOICE_INTENT_LLM_MIN_CONFIDENCE", 0.75)?,
            },
            decision: DecisionConfig::from_env(&env)?,
            activation_keywords: env
                .list("ACTIVATION_KEYWORDS", "obama,opama,opal,opa", ',')
                .into_iter()
                .map(|k| k.to_lowercase())
                .collect(),
            shutup_keywords: env
                .list("SHUTUP_KEYWORDS", DEFAULT_SHUTUP, ',')
                .into_iter()
                .map(|k| k.to_lowercase())
                .collect(),
            hourly_report_enabled: env.boolean("HOURLY_REPORT_ENABLED", true)?,
            saysave_dir: env.path("SAYSAVE_SAVE_DIR", "data/saysaves"),
        };
        config.validate()?;
        Ok(config)
    }

    /// Check cross-field invariants. Every violation is a fatal configuration error.
    pub fn validate(&self) -> Result<()> {
        let fail = |msg: String| Err(ButlerError::FatalConfig(msg));
        let m = &self.mumina;
        if m.server.trim().is_empty() && m.invite.is_none() {
            return fail("MUMINA_SERVER or MUMINA_BOT_INVITE must be set".into());
        }
        if m.username.trim().is_empty() {
            return fail("MUMINA_BOT_USERNAME must not be empty".into());
        }
        if m.target_channel.trim().is_empty() {
            return fail("MUMINA_TARGET_CHANNEL must not be empty".into());
        }
        if !(16..=128).contains(&m.bitrate_kbps) {
            return fail(format!(
                "MUMINA_BITRATE_KBPS must be within 16..=128, got {}",
                m.bitrate_kbps
            ));
        }
        let positive = [
            ("SILENCE_THRESHOLD", self.audio.silence_threshold),
            ("MAX_AUDIO_BUFFER_SECONDS", self.audio.max_buffer),
            ("POLL_RATE", self.audio.poll_rate),
            ("OLLAMA_TIMEOUT", self.llm.timeout),
            ("OLLAMA_CONNECT_TIMEOUT", self.llm.connect_timeout),
            ("STT_TIMEOUT", self.stt.timeout),
            ("TTS_TIMEOUT", self.tts.timeout),
            ("RECOMMENDER_ITUNES_TIMEOUT", self.recommender.http_timeout),
        ];
        for (name, value) in positive {
            if value.is_zero() {
                return fail(format!("{name} must be positive"));
            }
        }
        if self.audio.min_audio_length > self.audio.max_buffer {
            return fail("MIN_AUDIO_LENGTH must not exceed MAX_AUDIO_BUFFER_SECONDS".into());
        }
        let unit = [
            ("WAKEWORD_THRESHOLD", self.wakeword.threshold),
            (
                "VOICE_INTENT_LLM_MIN_CONFIDENCE",
                self.voice_intent.llm_min_confidence,
            ),
        ];
        for (name, value) in unit {
            if !(0.0..=1.0).contains(&value) {
                return fail(format!("{name} must be within 0.0..=1.0, got {value}"));
            }
        }
        if self.wakeword.consecutive_hits == 0 {
            return fail("WAKEWORD_CONSECUTIVE_HITS must be at least 1".into());
        }
        if self.llm.max_tokens == 0 || self.llm.context_size == 0 {
            return fail("LLM_MAX_TOKENS and LLM_CONTEXT_SIZE must be positive".into());
        }
        if self.recommender.max_history == 0 {
            return fail("RECOMMENDER_MAX_HISTORY must be positive".into());
        }
        if self.activation_keywords.is_empty() {
            return fail("ACTIVATION_KEYWORDS must list at least one keyword".into());
        }
        Ok(())
    }
}

fn parse_think(override_value: Option<&str>, disable_thinking: bool) -> Result<ThinkSetting> {
    let Some(raw) = override_value else {
        return Ok(if disable_thinking {
            ThinkSetting::Disabled
        } else {
            ThinkSetting::Enabled
        });
    };
    match raw.trim().to_lowercase().as_str() {
        "false" | "0" | "no" | "off" | "none" | "disable" | "disabled" => {
            Ok(ThinkSetting::Disabled)
        }
        "true" | "1" | "yes" | "on" | "enable" | "enabled" => Ok(ThinkSetting::Enabled),
        level @ ("low" | "medium" | "high" | "max") => Ok(ThinkSetting::Level(level.into())),
        other => Err(ButlerError::FatalConfig(format!(
            "OLLAMA_THINK must be true/false/low/medium/high/max, got '{other}'"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn load(pairs: &[(&str, &str)]) -> Result<Config> {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        Config::from_lookup(|k| map.get(k).cloned())
    }

    #[test]
    fn defaults_are_valid_and_match_legacy() {
        let c = load(&[]).expect("defaults");
        assert_eq!(c.mumina.server, "127.0.0.1:7474");
        assert_eq!(c.mumina.username, "Obama");
        assert_eq!(c.mumina.bitrate_kbps, 64);
        assert_eq!(c.mumina.ignored_users, vec!["YoMusicBot", "MusicBot"]);
        assert_eq!(c.mumina.music_bot, None);
        assert!(c.mumina.music_chat_fallback);
        assert_eq!(c.llm.think, ThinkSetting::Disabled);
        assert_eq!(c.activation_keywords, vec!["obama", "opama", "opal", "opa"]);
        assert!(c.shutup_keywords.contains(&"hiljaa".to_string()));
        assert_eq!(c.audio.silence_threshold, Duration::from_millis(500));
        assert!(c.wakeword.barge_in);
        assert!(c.voice_intent.llm_enabled);
        assert_eq!(c.fast_audio.actions["MUSIC"], "Haetaan musiikkia...");
    }

    #[test]
    fn rejects_out_of_range_bitrate_and_empty_server() {
        let err = load(&[("MUMINA_BITRATE_KBPS", "8")]).expect_err("bitrate");
        assert!(err.is_fatal());
        assert!(load(&[("MUMINA_BITRATE_KBPS", "128")]).is_ok());
        // Empty means "unset": the default server is used.
        assert!(load(&[("MUMINA_SERVER", "  ")]).is_ok());
        assert!(load(&[("MUMINA_BITRATE_KBPS", "fast")]).is_err());
    }

    #[test]
    fn invite_names_the_server_and_stays_out_of_logs() {
        let link = "mumina://chat.example:7475?invite=s3cret#sha256:abcd";
        let c = load(&[("MUMINA_BOT_INVITE", link)]).expect("invite only");
        assert_eq!(c.mumina.server, "");
        assert_eq!(c.mumina.invite.as_deref(), Some(link));
        assert_eq!(c.mumina.server_address(), "mumina://chat.example:7475");

        let c = load(&[("MUMINA_BOT_INVITE", link), ("MUMINA_SERVER", "10.0.0.2")]).expect("both");
        assert_eq!(c.mumina.server_address(), "10.0.0.2");
        let c = load(&[("MUMINA_SERVER", link)]).expect("invite as server");
        assert_eq!(c.mumina.server_address(), "mumina://chat.example:7475");
        assert_eq!(
            redact_link("https://chat.example/#invite=s3cret"),
            "https://chat.example/"
        );

        // A v8 `.env` still loads; its password is ignored.
        let c = load(&[("MUMINA_PASSWORD", "old")]).expect("v8 env");
        assert_eq!(c.mumina.server, "127.0.0.1:7474");
    }

    #[test]
    fn rejects_bad_values() {
        assert!(load(&[("STT_TIMEOUT", "0")]).is_err());
        assert!(load(&[("WAKEWORD_THRESHOLD", "1.5")]).is_err());
        assert!(load(&[("WAKEWORD_CONSECUTIVE_HITS", "0")]).is_err());
        assert!(load(&[("HOURLY_REPORT_ENABLED", "maybe")]).is_err());
        assert!(load(&[("OLLAMA_THINK", "sometimes")]).is_err());
        assert!(load(&[("SILENCE_THRESHOLD", "-1")]).is_err());
    }

    #[test]
    fn think_override_wins_over_disable_flag() {
        let c = load(&[("LLM_DISABLE_THINKING", "False")]).expect("cfg");
        assert_eq!(c.llm.think, ThinkSetting::Enabled);
        let c = load(&[("LLM_DISABLE_THINKING", "True")]).expect("cfg");
        assert_eq!(c.llm.think, ThinkSetting::Disabled);
        let c = load(&[("LLM_DISABLE_THINKING", "True"), ("OLLAMA_THINK", "high")]).expect("cfg");
        assert_eq!(c.llm.think, ThinkSetting::Level("high".into()));
        let c = load(&[("OLLAMA_THINK", "false")]).expect("cfg");
        assert_eq!(c.llm.think, ThinkSetting::Disabled);
    }

    #[test]
    fn parses_lists_urls_and_wakeword_toggle() {
        let c = load(&[
            ("MUMINA_IGNORED_USERS", " A , ,B "),
            ("OLLAMA_HOST", "http://h:1/"),
            ("WAKEWORD_LIBRARY", "none"),
            ("RECOMMENDER_FALLBACK_TRACKS", "A - B || C - D"),
            ("MUMINA_MUSIC_BOT", " Jukebox "),
            ("MUMINA_MUSIC_CHAT_FALLBACK", "false"),
        ])
        .expect("cfg");
        assert_eq!(c.mumina.ignored_users, vec!["A", "B"]);
        assert_eq!(c.mumina.music_bot.as_deref(), Some("Jukebox"));
        assert!(!c.mumina.music_chat_fallback);
        assert_eq!(c.llm.host, "http://h:1");
        assert!(!c.wakeword.enabled);
        assert_eq!(c.recommender.fallback_tracks, vec!["A - B", "C - D"]);
    }
}
