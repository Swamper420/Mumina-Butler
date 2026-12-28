//! Live Ollama integration test for Tier 2 voice intents, DJ recommendations, streaming chat,
//! and hourly reports. Skipped unless `MUMINA_BUTLER_LIVE_OLLAMA` is set (e.g.
//! `http://192.168.1.3:11434`), with optional `MUMINA_BUTLER_LIVE_MODEL`:
//!
//! ```bash
//! MUMINA_BUTLER_LIVE_OLLAMA=http://192.168.1.3:11434 \
//! MUMINA_BUTLER_LIVE_MODEL="hf.co/onemunanoyo/Nanbeige4.3-3B-Abliterated-GGUF:Nanbeige4.3-Abliterated-Q4_K_M.gguf" \
//! cargo test --test live_llm -- --nocapture
//! ```
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::sync::Arc;
use std::time::Instant;

use mumina_butler::brain::{Brain, Transcript};
use mumina_butler::commands::intent::{TwoTierClassifier, VoiceIntent, VoiceIntentClassifier};
use mumina_butler::commands::router::CommandContext;
use mumina_butler::config::{Config, ThinkSetting};
use mumina_butler::music::dj::{DjIntent, build_dj_prompt, parse_dj_response};
use mumina_butler::services::llm::{ChatMessage, ChatRequest, LlmClient, OllamaClient};
use mumina_butler::services::search::DuckDuckGoSearcher;

fn live_client() -> Option<(Config, Arc<OllamaClient>)> {
    let host = std::env::var("MUMINA_BUTLER_LIVE_OLLAMA").ok()?;
    let mut cfg = Config::from_lookup(|_| None).unwrap();
    cfg.llm.host = host.trim_end_matches('/').to_string();
    if let Ok(model) = std::env::var("MUMINA_BUTLER_LIVE_MODEL")
        && !model.trim().is_empty()
    {
        cfg.llm.model = model;
    }
    cfg.llm.think = ThinkSetting::Disabled;
    cfg.llm.context_size = 4096;
    let client = Arc::new(OllamaClient::new(cfg.llm.clone()).unwrap());
    Some((cfg, client))
}

#[tokio::test]
async fn live_tier2_voice_intents() {
    let Some((cfg, llm)) = live_client() else {
        eprintln!("skipped: set MUMINA_BUTLER_LIVE_OLLAMA to run against a real Ollama server");
        return;
    };
    let classifier = TwoTierClassifier::new(
        Some(llm.clone()),
        cfg.voice_intent.clone(),
        cfg.shutup_keywords.clone(),
    );

    type Case = (&'static str, fn(&VoiceIntent) -> bool, &'static str);
    let cases: &[Case] = &[
        // STT typos
        (
            "volumj 15",
            |i| matches!(i, VoiceIntent::Volume(15)),
            "Volume(15)",
        ),
        (
            "volym 40",
            |i| matches!(i, VoiceIntent::Volume(40)),
            "Volume(40)",
        ),
        ("skipp", |i| matches!(i, VoiceIntent::Skip), "Skip"),
        ("pauss", |i| matches!(i, VoiceIntent::Pause), "Pause"),
        // Relative volume EN & FI
        (
            "a bit quieter",
            |i| matches!(i, VoiceIntent::VolumeDelta(d) if *d < 0),
            "VolumeDelta(<0)",
        ),
        (
            "turn it down a little",
            |i| matches!(i, VoiceIntent::VolumeDelta(d) if *d < 0),
            "VolumeDelta(<0)",
        ),
        (
            "louder please",
            |i| matches!(i, VoiceIntent::VolumeDelta(d) if *d > 0),
            "VolumeDelta(>0)",
        ),
        (
            "vähän hiljemmalle",
            |i| matches!(i, VoiceIntent::VolumeDelta(d) if *d < 0),
            "VolumeDelta(<0)",
        ),
        (
            "paljon kovemmalle",
            |i| matches!(i, VoiceIntent::VolumeDelta(d) if *d > 0),
            "VolumeDelta(>0)",
        ),
        // Natural reminders EN & FI
        (
            "remind me in half an hour to stretch",
            |i| matches!(i, VoiceIntent::Remind { seconds: 1800, message } if !message.is_empty()),
            "Remind(1800, stretch)",
        ),
        (
            "muistuta puolen tunnin päästä venyttelystä",
            |i| matches!(i, VoiceIntent::Remind { seconds: 1800, message } if !message.is_empty()),
            "Remind(1800, venyttelystä)",
        ),
        (
            "muistuta vartin päästä saunasta",
            |i| matches!(i, VoiceIntent::Remind { seconds: 900, message } if !message.is_empty()),
            "Remind(900, saunasta)",
        ),
        // Natural music commands EN & FI
        (
            "put on some jazz",
            |i| matches!(i, VoiceIntent::Recommend(q) if q.to_lowercase().contains("jazz")),
            "Recommend(*jazz*)",
        ),
        ("vaihda biisiä", |i| matches!(i, VoiceIntent::Skip), "Skip"),
        (
            "laita jotain rentoa soimaan",
            |i| matches!(i, VoiceIntent::Recommend(_)),
            "Recommend(*)",
        ),
        // Non-commands -> Chat (must NOT false-positive!)
        (
            "what is the capital of France",
            |i| matches!(i, VoiceIntent::Chat(_)),
            "Chat",
        ),
        ("hello buddy", |i| matches!(i, VoiceIntent::Chat(_)), "Chat"),
        (
            "how are you doing",
            |i| matches!(i, VoiceIntent::Chat(_)),
            "Chat",
        ),
        (
            "tell me a joke",
            |i| matches!(i, VoiceIntent::Chat(_)),
            "Chat",
        ),
        ("kerro vitsi", |i| matches!(i, VoiceIntent::Chat(_)), "Chat"),
        (
            "mikä sää helsingissä on",
            |i| matches!(i, VoiceIntent::Chat(_)),
            "Chat",
        ),
    ];

    let mut failures = Vec::new();
    for (input, check, expected) in cases {
        let t0 = Instant::now();
        let got = classifier
            .classify(input, &CommandContext::default())
            .await
            .remove(0);
        let ms = t0.elapsed().as_millis();
        let ok = check(&got);
        eprintln!(
            "[{}] ({ms:4}ms) {input:?} -> {got:?} (expected {expected})",
            if ok { "PASS" } else { "FAIL" }
        );
        if !ok {
            failures.push(format!("{input:?}: got {got:?}, expected {expected}"));
        }
    }
    eprintln!(
        "Tier 2 score: {}/{} passed",
        cases.len() - failures.len(),
        cases.len()
    );
    assert!(
        failures.len() <= 1,
        "Tier 2 failures ({}/{}):\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
}

#[tokio::test]
async fn live_dj_recommendations() {
    let Some((cfg, llm)) = live_client() else {
        return;
    };
    for desc in ["late night driving synthwave", "suomirockia saunailtaan"] {
        let (sys, user) = build_dj_prompt(
            desc,
            "alice: feeling chill tonight",
            cfg.recommender.num_candidates,
            "Mix well-known tracks with deeper cuts.",
            &["Kavinsky - Nightcall".into()],
        );
        let mut req = ChatRequest::new(vec![ChatMessage::system(sys), ChatMessage::user(user)]);
        req.max_tokens = Some(cfg.recommender.llm_tokens);
        req.temperature = Some(cfg.recommender.llm_temperature);
        req.think = Some(ThinkSetting::Disabled);

        let t0 = Instant::now();
        let raw = llm.chat(req).await.unwrap();
        let ms = t0.elapsed().as_millis();
        let parsed = parse_dj_response(&raw);
        eprintln!("=== DJ ({ms}ms) for {desc:?} ===\nRAW:\n{raw}\nPARSED: {parsed:?}\n");
        assert!(
            !raw.contains("<think>") && !raw.contains("</think>"),
            "leaked think tag in DJ output: {raw}"
        );
        assert_ne!(
            parsed.intent,
            DjIntent::Specific,
            "genre/mood request should not trigger Specific history override for {desc}"
        );
        assert!(
            !parsed.search_queries.is_empty(),
            "no search queries parsed for {desc}"
        );
        assert!(
            parsed.recommendations.len() >= 3,
            "too few recommendations ({}) for {desc}",
            parsed.recommendations.len()
        );
    }
}

#[tokio::test]
async fn live_brain_chat_and_hourly_report() {
    let Some((cfg, llm)) = live_client() else {
        return;
    };
    let mut search_cfg = cfg.search.clone();
    search_cfg.enabled = false;
    let searcher =
        Arc::new(DuckDuckGoSearcher::new(search_cfg, cfg.activation_keywords.clone()).unwrap());
    let brain = Arc::new(Brain::new(llm, searcher, &cfg.llm, &cfg.mumina.username));

    for prompt in [
        "User alice says: What is the capital of Finland?",
        "User alice says: Tell me a very short joke.",
    ] {
        let t0 = Instant::now();
        let mut rx = brain.respond_stream(prompt.into(), None, None);
        let mut sentences = Vec::new();
        while let Some(s) = rx.recv().await {
            sentences.push(s);
        }
        let ms = t0.elapsed().as_millis();
        let full = sentences.join(" ");
        eprintln!("=== CHAT ({ms}ms) {prompt:?} ===\nSENTENCES: {sentences:?}\n");
        assert!(!full.is_empty(), "empty reply for {prompt}");
        assert!(
            !full.contains("<think>") && !full.contains("</think>"),
            "leaked think tag: {full}"
        );
    }

    let t0 = Instant::now();
    let report = brain
        .hourly_report(
            &["alice".into(), "bob".into()],
            &[Transcript {
                at: Instant::now(),
                user: "alice".into(),
                text: "just chilling and listening to synthwave".into(),
            }],
        )
        .await;
    let ms = t0.elapsed().as_millis();
    eprintln!("=== HOURLY REPORT ({ms}ms) ===\n{report}\n");
    assert!(!report.is_empty(), "empty hourly report");
    assert!(
        !report.contains("<think>") && !report.contains("</think>"),
        "leaked think tag in hourly report: {report}"
    );
}
