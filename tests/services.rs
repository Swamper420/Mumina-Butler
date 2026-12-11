//! HTTP service clients against `wiremock` servers: STT, TTS, Ollama (streaming, think
//! control, think-tag stripping, 400 retry) and DuckDuckGo.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::sync::Arc;

use futures::StreamExt;
use mumina_butler::audio::encode_wav;
use mumina_butler::brain::{BRAIN_OFFLINE, Brain};
use mumina_butler::config::{Config, ThinkSetting};
use mumina_butler::services::llm::{ChatMessage, ChatRequest, LlmClient, OllamaClient};
use mumina_butler::services::search::{DuckDuckGoSearcher, WebSearcher};
use mumina_butler::services::stt::{HttpSttClient, SttClient};
use mumina_butler::services::tts::{HttpTtsClient, TtsClient};
use serde_json::{Value, json};
use wiremock::matchers::{body_partial_json, body_string_contains, method, path};
use wiremock::{Match, Mock, MockServer, Request, ResponseTemplate};

fn config() -> Config {
    Config::from_lookup(|_| None).unwrap()
}

/// Matches JSON bodies that do not carry a `think` field.
struct WithoutThink;

impl Match for WithoutThink {
    fn matches(&self, request: &Request) -> bool {
        serde_json::from_slice::<Value>(&request.body).is_ok_and(|b| b.get("think").is_none())
    }
}

/// Matches bodies containing `needle` as raw bytes (multipart bodies carry binary WAV).
struct BodyBytesContain(&'static [u8]);

impl Match for BodyBytesContain {
    fn matches(&self, request: &Request) -> bool {
        request.body.windows(self.0.len()).any(|w| w == self.0)
    }
}

fn ndjson(chunks: &[&str]) -> String {
    chunks
        .iter()
        .map(|c| json!({"message": {"role": "assistant", "content": c}, "done": false}).to_string())
        .chain(std::iter::once(json!({"done": true}).to_string()))
        .collect::<Vec<_>>()
        .join("\n")
}

#[tokio::test]
async fn stt_posts_multipart_wav_and_trims_text() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/v1/transcribe"))
        .and(BodyBytesContain(b"filename=\"audio.wav\""))
        .and(BodyBytesContain(b"name=\"beam_size\""))
        .and(BodyBytesContain(b"RIFF"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"text": "  hei obama  "})))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/health"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"status": "ok"})))
        .mount(&server)
        .await;

    let mut cfg = config().stt;
    cfg.api_url = server.uri();
    let stt = HttpSttClient::new(cfg).unwrap();
    assert_eq!(stt.transcribe(&[100; 4800]).await.unwrap(), "hei obama");
    assert_eq!(stt.transcribe(&[]).await.unwrap(), "");
    stt.health_check().await.unwrap();
}

#[tokio::test]
async fn stt_reports_server_errors() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(500))
        .mount(&server)
        .await;
    let mut cfg = config().stt;
    cfg.api_url = server.uri();
    let stt = HttpSttClient::new(cfg).unwrap();
    assert!(stt.transcribe(&[1; 10]).await.is_err());
}

#[tokio::test]
async fn tts_decodes_wav_to_48k_and_lists_voices() {
    let server = MockServer::start().await;
    let wav = encode_wav(&[500; 2400], 24_000).unwrap();
    Mock::given(method("POST"))
        .and(path("/api/v1/tts"))
        .and(body_partial_json(
            json!({"text": "Hei", "voice": "mieto_fi", "language": "fi"}),
        ))
        .respond_with(ResponseTemplate::new(200).set_body_bytes(wav.clone()))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/api/v1/tts"))
        .and(body_partial_json(json!({"voice": "other"})))
        .respond_with(ResponseTemplate::new(200).set_body_bytes(wav))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/api/v1/voices"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(json!({"voices": [{"voice_id": "mieto_fi"}, "other"]})),
        )
        .mount(&server)
        .await;

    let mut cfg = config().tts;
    cfg.api_url = server.uri();
    let tts = HttpTtsClient::new(cfg).unwrap();
    let pcm = tts.synthesize("Hei\u{0007}", None).await.unwrap();
    assert_eq!(pcm.len(), 4800);
    assert!(pcm.iter().all(|&s| s == 500));
    tts.synthesize("Hei", Some("other")).await.unwrap();
    assert!(tts.synthesize("   ", None).await.unwrap().is_empty());
    assert_eq!(tts.list_voices().await.unwrap(), vec!["mieto_fi", "other"]);
}

#[tokio::test]
async fn ollama_stream_strips_split_think_tags() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/chat"))
        .and(body_partial_json(json!({"stream": true, "think": false})))
        .respond_with(ResponseTemplate::new(200).set_body_string(ndjson(&[
            "<thi",
            "nk>planning",
            " secret</think>",
            "Hello",
            " there. How",
            " are you?",
        ])))
        .mount(&server)
        .await;

    let mut cfg = config().llm;
    cfg.host = server.uri();
    cfg.think = ThinkSetting::Disabled;
    let llm = OllamaClient::new(cfg).unwrap();
    assert!(llm.thinking_disabled());
    let mut stream = llm
        .chat_stream(ChatRequest::new(vec![ChatMessage::user("hi")]))
        .await
        .unwrap();
    let mut text = String::new();
    while let Some(token) = stream.next().await {
        text.push_str(&token.unwrap());
    }
    assert_eq!(text, "Hello there. How are you?");
}

#[tokio::test]
async fn ollama_retries_without_think_after_400() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/chat"))
        .and(body_partial_json(json!({"think": false})))
        .respond_with(ResponseTemplate::new(400).set_body_string("think not supported"))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/api/chat"))
        .and(WithoutThink)
        .respond_with(ResponseTemplate::new(200).set_body_json(
            json!({"message": {"content": "draft</think>Final answer"}, "done": true}),
        ))
        .expect(2)
        .mount(&server)
        .await;

    let mut cfg = config().llm;
    cfg.host = server.uri();
    cfg.think = ThinkSetting::Disabled;
    let llm = OllamaClient::new(cfg).unwrap();
    let req = ChatRequest::new(vec![ChatMessage::user("hi")]);
    assert_eq!(llm.chat(req.clone()).await.unwrap(), "Final answer");
    // The model is now known not to support `think`: no second 400.
    assert_eq!(llm.chat(req).await.unwrap(), "Final answer");
}

/// Matches JSON bodies that do not carry a `format` field.
struct WithoutFormat;

impl Match for WithoutFormat {
    fn matches(&self, request: &Request) -> bool {
        serde_json::from_slice::<Value>(&request.body).is_ok_and(|b| b.get("format").is_none())
    }
}

#[tokio::test]
async fn ollama_retries_without_format_preserving_think() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/chat"))
        .and(body_partial_json(json!({"think": false, "format": "json"})))
        .respond_with(
            ResponseTemplate::new(400)
                .set_body_json(json!({"error": "Failed to initialize samplers: std::exception"})),
        )
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/api/chat"))
        .and(body_partial_json(json!({"think": false})))
        .and(WithoutFormat)
        .respond_with(ResponseTemplate::new(200).set_body_json(
            json!({"message": {"content": "{\"intent\":\"skip\",\"confidence\":0.9}"}, "done": true}),
        ))
        .expect(2)
        .mount(&server)
        .await;

    let mut cfg = config().llm;
    cfg.host = server.uri();
    cfg.think = ThinkSetting::Disabled;
    let llm = OllamaClient::new(cfg).unwrap();
    let mut req = ChatRequest::new(vec![ChatMessage::user("skipp")]);
    req.format = Some(json!("json"));
    assert_eq!(
        llm.chat(req.clone()).await.unwrap(),
        r#"{"intent":"skip","confidence":0.9}"#
    );
    // Format is now known unsupported, while `think: false` stays active on subsequent calls.
    assert_eq!(
        llm.chat(req).await.unwrap(),
        r#"{"intent":"skip","confidence":0.9}"#
    );
}

#[tokio::test]
async fn ollama_stream_surfaces_errors() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(200).set_body_string("{\"error\":\"model 'x' not found\"}\n"),
        )
        .mount(&server)
        .await;
    let mut cfg = config().llm;
    cfg.host = server.uri();
    let llm = OllamaClient::new(cfg).unwrap();
    let mut stream = llm.chat_stream(ChatRequest::default()).await.unwrap();
    assert!(stream.next().await.unwrap().is_err());
}

fn searcher(server: &MockServer, enabled: bool) -> Arc<DuckDuckGoSearcher> {
    let mut cfg = config().search;
    cfg.enabled = enabled;
    let kws = config().activation_keywords;
    Arc::new(
        DuckDuckGoSearcher::with_endpoint(cfg, kws, &format!("{}/html/", server.uri())).unwrap(),
    )
}

#[tokio::test]
async fn duckduckgo_search_posts_cleaned_query() {
    let server = MockServer::start().await;
    let html = r#"<a class="result__a" href="https://fi.wikipedia.org/wiki/Helsinki">Helsinki</a>
                  <a class="result__snippet" href="x">Capital of <b>Finland</b></a>"#;
    Mock::given(method("POST"))
        .and(path("/html/"))
        .and(body_string_contains("q=s%C3%A4%C3%A4+helsinki"))
        .respond_with(ResponseTemplate::new(200).set_body_string(html))
        .expect(1)
        .mount(&server)
        .await;
    let s = searcher(&server, true);
    let results = s.search("obama, hae sää helsinki", 3).await.unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].snippet, "Capital of Finland");
    assert!(s.should_search("what's the weather"));
    assert!(!searcher(&server, false).should_search("what's the weather"));
}

#[tokio::test]
async fn brain_streams_sentences_and_remembers_exchange() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/chat"))
        .respond_with(ResponseTemplate::new(200).set_body_string(ndjson(&[
            "Obama: Good evening, sir. ",
            "The **soup** is ready",
            " and so am I.",
        ])))
        .mount(&server)
        .await;
    let cfg = {
        let mut c = config();
        c.llm.host = server.uri();
        c
    };
    let llm: Arc<dyn LlmClient> = Arc::new(OllamaClient::new(cfg.llm.clone()).unwrap());
    let brain = Arc::new(Brain::new(llm, searcher(&server, false), &cfg.llm, "Obama"));

    let mut rx = brain.respond_stream("User bob says: hello".into(), None, None);
    let mut sentences = Vec::new();
    while let Some(s) = rx.recv().await {
        sentences.push(s);
    }
    assert_eq!(
        sentences,
        vec!["Good evening, sir.", "The soup is ready and so am I."]
    );
    // Memory is updated after the stream completes.
    for _ in 0..50 {
        if brain.memory_messages().len() == 2 {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    let memory = brain.memory_messages();
    assert_eq!(memory[0].content, "User bob says: hello");
    assert!(memory[1].content.starts_with("Good evening, sir."));
}

#[tokio::test]
async fn brain_reports_offline_llm() {
    let cfg = {
        let mut c = config();
        c.llm.host = "http://127.0.0.1:9".into();
        c
    };
    let server = MockServer::start().await;
    let llm: Arc<dyn LlmClient> = Arc::new(OllamaClient::new(cfg.llm.clone()).unwrap());
    let brain = Arc::new(Brain::new(llm, searcher(&server, false), &cfg.llm, "Obama"));
    let mut rx = brain.respond_stream("hi".into(), None, None);
    assert_eq!(rx.recv().await.as_deref(), Some(BRAIN_OFFLINE));
    assert!(rx.recv().await.is_none());
}
