//! Vague commands end to end over `FakeTransport`: the decision model's answers are carried out,
//! exact commands never wait for it, and the built-in classifier takes over when it fails.
#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use std::sync::Arc;
use std::time::Duration;

use common::{BotOptions, FakeDecision, FakeLlm, TestBot, WAIT, build_bot};
use mumina_butler::commands::voice;
use mumina_butler::config::DecisionConfig;
use mumina_butler::music::MusicCommand;
use mumina_butler::music::history::HistoryStore;
use mumina_butler::services::decide::{DecisionClient, HttpDecisionClient};
use mumina_butler::transport::MuminaTransport;
use serde_json::json;
use wiremock::matchers::{body_partial_json, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

async fn start(decision: &Arc<FakeDecision>, songs: &[&str], llm: &[Option<&str>]) -> TestBot {
    let mut bot = build_bot(BotOptions {
        decision: Some(decision.clone()),
        llm: FakeLlm::new(llm),
        ..Default::default()
    });
    bot.transport.enable_music_panel(40);
    bot.transport.play_songs(songs);
    let butler = bot.butler.clone();
    bot.run = tokio::spawn(async move { butler.run().await });
    assert!(
        bot.transport
            .wait_for(WAIT, |t| t.connect_count() > 0 && t.is_connected())
            .await
    );
    bot
}

async fn say(bot: &TestBot, text: &str) {
    assert!(voice::handle(&bot.butler, "alice", text).await);
}

#[tokio::test]
async fn vague_speech_becomes_actions_with_context() {
    let decision = FakeDecision::new(&[
        Some(r#"{"do":"volume_change","n":-10}"#),
        Some(r#"{"do":"volume_change","n":-5}"#),
        Some(r#"{"do":"skip"},{"do":"volume_change","n":10}"#),
    ]);
    let bot = start(&decision, &["Toto - Africa"], &[]).await;
    say(&bot, "Obama, mun korvat särkee!").await;
    say(&bot, "obama vielä vähän").await;
    say(&bot, "obama vaihda tää ja laita vähän kovempaa").await;
    assert_eq!(
        bot.transport.music_commands(),
        [
            MusicCommand::Volume(30),
            MusicCommand::Volume(25),
            MusicCommand::Skip,
            MusicCommand::Volume(35),
        ]
    );
    assert_eq!(
        decision.inputs(),
        [
            r#"volume 40, playing "Toto - Africa" | mun korvat särkee"#,
            r#"volume 30, playing "Toto - Africa", last volume_change -10 | vielä vähän"#,
            r#"volume 25, playing "Toto - Africa", last volume_change -5 | vaihda tää ja laita vähän kovempaa"#,
        ]
    );
    assert_eq!(bot.llm.request_count(), 0);
    bot.stop().await.unwrap();
}

#[tokio::test]
async fn exact_commands_and_shut_up_do_not_wait_for_the_model() {
    let decision = FakeDecision::new(&[]);
    let bot = start(&decision, &[], &[]).await;
    for text in ["obama volume 30", "obama seuraava", "obama ole hiljaa"] {
        say(&bot, text).await;
    }
    assert_eq!(
        bot.transport.music_commands(),
        [MusicCommand::Volume(30), MusicCommand::Skip]
    );
    assert_eq!(bot.transport.stop_count(), 1);
    assert!(decision.inputs().is_empty());
    bot.stop().await.unwrap();
}

#[tokio::test]
async fn trigger_words_in_conversation_are_not_commands() {
    let decision = FakeDecision::new(&[Some(r#"{"do":"chat"}"#)]);
    let bot = start(&decision, &[], &[Some("At noon.")]).await;
    say(&bot, "obama when does the next train leave").await;
    assert!(bot.wait_spoken("At noon.").await);
    assert!(bot.transport.music_commands().is_empty());
    bot.stop().await.unwrap();
}

#[tokio::test]
async fn answers_about_the_player_aloud_and_dislikes_the_playing_song() {
    let decision = FakeDecision::new(&[
        Some(r#"{"do":"now_playing"}"#),
        Some(r#"{"do":"queue"}"#),
        Some(r#"{"do":"dislike"}"#),
    ]);
    let songs = ["Toto - Africa (Official Video)", "ABBA - Waterloo"];
    let bot = start(&decision, &songs, &[]).await;
    bot.history.add("Toto - Africa").await;
    bot.history.add("ABBA - Waterloo").await; // queued later, not playing yet
    say(&bot, "obama kuka tän esittää").await;
    assert!(bot.wait_spoken("Nyt soi Toto - Africa").await);
    say(&bot, "obama what have we got lined up").await;
    assert!(bot.wait_spoken("Seuraavaksi: ABBA - Waterloo.").await);
    say(&bot, "obama never play this garbage again").await;
    assert!(
        bot.wait_spoken("en soita enää kappaletta Toto - Africa.")
            .await
    );
    assert!(bot.history.is_disliked("Toto - Africa"));
    assert!(!bot.history.is_disliked("ABBA - Waterloo"));
    assert_eq!(bot.transport.music_commands(), [MusicCommand::Skip]);
    bot.stop().await.unwrap();
}

#[tokio::test]
async fn built_in_classifier_takes_over_when_the_model_fails() {
    // The first request fails; the model is then left alone for a while.
    let decision = FakeDecision::new(&[None]);
    let quieter = r#"{"intent":"volume_delta","delta":-5,"confidence":0.9}"#;
    let bot = start(&decision, &[], &[Some(quieter), Some(quieter)]).await;
    say(&bot, "obama a bit quieter").await;
    say(&bot, "obama a little quieter").await;
    assert_eq!(
        bot.transport.music_commands(),
        [MusicCommand::Volume(35), MusicCommand::Volume(30)]
    );
    assert_eq!(decision.inputs().len(), 1);
    bot.stop().await.unwrap();
}

#[tokio::test]
async fn text_chat_understands_free_text_and_loose_arguments() {
    let decision = FakeDecision::new(&[
        Some(r#"{"do":"volume_change","n":-10},{"do":"skip"}"#),
        Some(r#"{"do":"volume_set","n":20}"#),
        Some(r#"{"do":"chat"}"#),
        Some(r#"{"do":"chat"}"#),
    ]);
    let bot = start(&decision, &[], &[]).await;
    bot.text("alice", "? hiljemmalle ja vaihda biisi").await;
    assert!(bot.wait_chat("OK: volume_change -10, skip").await);
    bot.text("alice", "?volume to a fifth").await;
    assert!(bot.wait_chat("OK: volume_set 20").await);
    bot.text("alice", "?volume knob inventor").await;
    assert!(bot.wait_chat("Usage: ?volume").await);
    bot.text("alice", "?asdf").await;
    assert!(bot.wait_chat("Unknown command.").await);
    let chats = bot.transport.chats().len();
    bot.text("alice", "???").await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(bot.transport.chats().len(), chats);
    assert!(
        bot.transport
            .wait_for(WAIT, |t| t.music_commands().len() == 3)
            .await
    );
    bot.stop().await.unwrap();
}

#[tokio::test]
async fn http_client_asks_for_a_bounded_structured_answer() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_partial_json(json!({
            "model": "m",
            "temperature": 0,
            "max_tokens": 200,
            "chat_template_kwargs": {"enable_thinking": false},
            "response_format": {"type": "json_schema", "json_schema": {"schema": {"type": "object"}}},
            "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "in"}],
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "choices": [{"message": {"role": "assistant", "content": "{\"actions\":[]}"}}]
        })))
        .up_to_n_times(1)
        .mount(&server)
        .await;
    let config = |url: Option<String>| DecisionConfig {
        url,
        model: "m".into(),
        timeout: Duration::from_millis(500),
    };
    assert!(
        HttpDecisionClient::from_config(&config(None))
            .unwrap()
            .is_none()
    );
    let client = HttpDecisionClient::from_config(&config(Some(server.uri())))
        .unwrap()
        .unwrap();
    let schema = json!({"type": "object"});
    assert_eq!(
        client.decide("sys", "in", &schema).await.unwrap(),
        r#"{"actions":[]}"#
    );

    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_delay(Duration::from_secs(5)))
        .mount(&server)
        .await;
    assert!(
        client.decide("sys", "in", &schema).await.is_err(),
        "timeout"
    );
    assert!(client.health_check().await.is_err(), "404");
}
