//! Live accuracy test of the decision model over `tests/fixtures/intents.tsv` (English and
//! Finnish), through the real router. Skipped unless `MUMINA_BUTLER_LIVE_DECISION` is set:
//!
//! ```bash
//! MUMINA_BUTLER_LIVE_DECISION=https://host cargo test --test live_decision -- --nocapture
//! ```
//!
//! Optional: `MUMINA_BUTLER_LIVE_SPLIT` (`dev`, `held`, the default, or `fresh`) and
//! `MUMINA_BUTLER_LIVE_STRIDE` (check every nth case only). A case takes about two seconds.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use mumina_butler::commands::intent::{VoiceIntent, VoiceIntentClassifier};
use mumina_butler::commands::router::{CommandContext, DecisionRouter, action_label};
use mumina_butler::config::DecisionConfig;
use mumina_butler::music::RepeatMode;
use mumina_butler::services::decide::HttpDecisionClient;
use mumina_butler::transport::{MusicState, Playback};

/// Makes an unavailable model or an invalid answer visible as a failure.
struct NoFallback;

#[async_trait]
impl VoiceIntentClassifier for NoFallback {
    async fn classify(&self, _: &str, _: &CommandContext) -> Vec<VoiceIntent> {
        Vec::new()
    }
}

/// `volume 50, repeat one, playing "Artist - Title", last volume_change -5`.
fn context(state: &str) -> CommandContext {
    let mut context = CommandContext::default();
    let mut repeat = RepeatMode::Off;
    let mut playback = None;
    let mut current = None;
    for part in state.split(", ") {
        let (word, rest) = part.split_once(' ').unwrap_or((part, ""));
        match word {
            "volume" => context.volume = rest.parse().unwrap(),
            "repeat" => repeat = RepeatMode::One,
            "last" => context.last_action = Some(rest.to_string()),
            "playing" => playback = Some(Playback::Playing),
            "paused" => playback = Some(Playback::Paused),
            "idle" => playback = Some(Playback::Idle),
            other => panic!("unknown state '{other}'"),
        }
        if rest.starts_with('"') {
            current = Some(rest.trim_matches('"').to_string());
        }
    }
    context.music = playback.map(|playback| MusicState {
        volume: context.volume,
        playback,
        repeat,
        current,
        upcoming: Vec::new(),
    });
    assert_eq!(context.state_line(), state, "fixture state round trip");
    context
}

/// `name argument` in the fixture's vocabulary.
fn describe(intent: &VoiceIntent) -> String {
    match intent {
        VoiceIntent::NowPlaying => "now_playing".into(),
        VoiceIntent::Queue => "queue".into(),
        VoiceIntent::Status => "status".into(),
        VoiceIntent::Ping => "ping".into(),
        VoiceIntent::Chat(_) => "chat".into(),
        VoiceIntent::Mode(mode) if mode == "repeat" => "repeat_all".into(),
        VoiceIntent::Mode(mode) => mode.clone(),
        other => action_label(other).unwrap_or_else(|| format!("{other:?}")),
    }
}

fn matches_one(expected: &str, got: &str) -> bool {
    let (name, argument) = got.split_once(' ').unwrap_or((got, ""));
    let (expected, word) = expected.split_once('~').unwrap_or((expected, ""));
    let (expected, number) = expected.split_once('=').unwrap_or((expected, ""));
    let (expected, sign) = match expected.strip_suffix(['+', '-']) {
        Some(rest) => (rest, &expected[rest.len()..]),
        None => (expected, ""),
    };
    let first = argument.split(' ').next().unwrap_or_default();
    name == expected
        && argument.to_lowercase().contains(word)
        && (number.is_empty() || first == number)
        && (sign.is_empty() || first.starts_with('-') == (sign == "-"))
}

fn matches(expected: &str, got: &[String]) -> bool {
    expected.split(" | ").any(|alternative| {
        let wanted: Vec<&str> = alternative.split(" & ").collect();
        wanted.len() == got.len() && wanted.iter().zip(got).all(|(w, g)| matches_one(w, g))
    })
}

#[tokio::test]
async fn live_decision_accuracy() {
    let Ok(url) = std::env::var("MUMINA_BUTLER_LIVE_DECISION") else {
        eprintln!("skipped: set MUMINA_BUTLER_LIVE_DECISION to run against a real server");
        return;
    };
    let split = std::env::var("MUMINA_BUTLER_LIVE_SPLIT").unwrap_or_else(|_| "held".into());
    let stride = std::env::var("MUMINA_BUTLER_LIVE_STRIDE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let config = DecisionConfig {
        url: Some(url),
        model: std::env::var("MUMINA_BUTLER_LIVE_MODEL").unwrap_or_else(|_| "jeffan-q5".into()),
        timeout: Duration::from_secs(20),
    };
    let client = HttpDecisionClient::from_config(&config).unwrap().unwrap();
    let router = DecisionRouter::new(Arc::new(client), Arc::new(NoFallback), Vec::new());

    let (mut passed, mut total) = (0, 0);
    let cases = include_str!("fixtures/intents.tsv")
        .lines()
        .filter(|line| line.split('\t').next() == Some(split.as_str()));
    for line in cases.step_by(stride) {
        let [_, state, said, expected] = line.split('\t').collect::<Vec<_>>()[..] else {
            panic!("malformed fixture line: {line}");
        };
        let started = Instant::now();
        let intents = router.classify(said, &context(state)).await;
        let got: Vec<String> = intents.iter().map(describe).collect();
        let ok = matches(expected, &got);
        total += 1;
        passed += usize::from(ok);
        eprintln!(
            "[{}] {:4}ms [{state}] {said} -> {got:?} (expected {expected})",
            if ok { "PASS" } else { "FAIL" },
            started.elapsed().as_millis()
        );
    }
    eprintln!("decision model: {passed}/{total} on '{split}'");
    assert!(total > 0, "no '{split}' cases");
    assert!(
        passed * 10 >= total * 9,
        "accuracy below 90%: {passed}/{total}"
    );
}
