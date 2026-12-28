//! Phase 6 gate: end-to-end text and voice command routing over `FakeTransport` (Tier 1 and
//! Tier 2 voice intents, `?saysave` uploads, `shut up` interruption, reconnect and fatal exit).
#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use std::time::Duration;

use common::{BotOptions, FakeLlm, WAIT, build_bot, start_bot, user};
use mumina_butler::bot::scheduler::{active_users, hourly_report_once};
use mumina_butler::commands::voice;
use mumina_butler::config::ThinkSetting;
use mumina_butler::error::ButlerError;
use mumina_butler::music::history::HistoryStore;
use mumina_butler::music::{MusicCommand, RepeatMode};
use mumina_butler::services::search::SearchResult;
use mumina_butler::transport::TransportEvent;

fn llm(replies: &[Option<&str>]) -> BotOptions {
    BotOptions {
        llm: FakeLlm::new(replies),
        ..Default::default()
    }
}

// --- text commands ---------------------------------------------------------------------------

#[tokio::test]
async fn text_basics_reply_in_plain_text() {
    let bot = start_bot(BotOptions::default()).await;
    bot.text("alice", "?help").await;
    assert!(bot.wait_chat("Available commands:").await);
    bot.text("alice", "?ping").await;
    assert!(bot.wait_chat("Pong!").await);
    bot.text("alice", "?status").await;
    assert!(bot.wait_chat("Mumina: Connected").await);
    bot.text("alice", "?listen").await;
    assert!(bot.wait_chat("Listening: OFF").await);
    bot.text("alice", "?memory").await;
    assert!(bot.wait_chat("Context memory: DISABLED").await);
    bot.text("alice", "?undo").await;
    assert!(bot.wait_chat("No memory to undo.").await);
    bot.text("alice", "?prompt Be a pirate.").await;
    assert!(bot.wait_chat("System prompt updated.").await);
    assert_eq!(
        bot.butler.state.dynamic_prompt().as_deref(),
        Some("Be a pirate.")
    );
    bot.text("alice", "?voice other_voice").await;
    assert!(bot.wait_chat("Voice changed to: Other_Voice").await);
    for chat in bot.transport.chats() {
        assert!(
            !chat.contains("<b>") && !chat.contains("<br"),
            "HTML in chat: {chat}"
        );
    }
    bot.stop().await.unwrap();
}

#[tokio::test]
async fn ignores_self_ignored_users_and_plain_chat() {
    let bot = start_bot(BotOptions::default()).await;
    bot.text("MusicBot", "?ping").await;
    bot.text("Obama", "?ping").await;
    bot.text("alice", "just chatting").await;
    bot.text("alice", "??").await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(
        bot.transport.chats().is_empty(),
        "{:?}",
        bot.transport.chats()
    );
    bot.text("alice", "?unknowncmd").await;
    assert!(bot.wait_chat("Unknown command. Try ?help").await);
    bot.stop().await.unwrap();
}

#[tokio::test]
async fn text_music_commands_target_mumina_music_bot() {
    let bot = start_bot(BotOptions::default()).await;
    for (cmd, expected) in [
        ("?volume 30", "!volume 30"),
        ("?volume 300", "!volume 100"),
        ("?skip", "!skip"),
        ("?pause", "!pause"),
        ("?resume", "!play"),
        ("?stop", "!stop"),
        ("?clear", "!clear"),
        ("?queue", "!queue"),
        ("?now", "!np"),
        ("?repeat 0", "!repeat off"),
        ("?repeat 2", "!repeat one"),
        ("?mode random", "!shuffle"),
        ("?mode loop", "!repeat all"),
        (
            "?play https://example.com/stream.mp3",
            "!url https://example.com/stream.mp3",
        ),
    ] {
        bot.text("alice", cmd).await;
        assert!(
            bot.wait_chat(expected).await,
            "{cmd} -> {expected}: {:?}",
            bot.transport.chats()
        );
    }
    assert_eq!(bot.butler.state.last_volume(), 100);
    bot.text("alice", "?mode autoplay").await;
    assert!(bot.wait_chat("Usage: ?mode").await);
    bot.text("alice", "?volume loud").await;
    assert!(bot.wait_chat("Usage: ?volume").await);
    assert!(
        !bot.transport
            .chats()
            .iter()
            .any(|c| c.starts_with("!radio") || c.starts_with("!mode"))
    );
    bot.stop().await.unwrap();
}

// --- music bot player panel (no chat) ---------------------------------------------------------

/// Start a bot whose music bot publishes a player panel at `volume`.
async fn start_with_music_panel(opts: BotOptions, volume: u8) -> common::TestBot {
    let mut bot = build_bot(opts);
    bot.transport.enable_music_panel(volume);
    let butler = bot.butler.clone();
    bot.run = tokio::spawn(async move { butler.run().await });
    assert!(
        bot.transport
            .wait_for(WAIT, |t| t.connect_count() > 0
                && mumina_butler::transport::MuminaTransport::is_connected(t))
            .await
    );
    bot
}

#[tokio::test]
async fn music_commands_go_through_the_panel_without_chat() {
    let bot = start_with_music_panel(BotOptions::default(), 40).await;
    assert!(common::eventually(|| bot.butler.state.last_volume() == 40).await);
    for cmd in [
        "?volume 30",
        "?skip",
        "?repeat 0",
        "?mode loop",
        "?play hotel california",
    ] {
        bot.text("alice", cmd).await;
    }
    assert!(
        bot.transport
            .wait_for(WAIT, |t| t.music_commands().len() == 5)
            .await
    );
    let b = &bot.butler;
    // Relative volume starts from the panel's live volume (30), not a stale guess.
    bot.butler.state.set_last_volume(80);
    assert!(voice::handle(b, "alice", "obama kovemmalle").await);
    assert!(voice::handle(b, "alice", "obama fast forward 30 seconds").await);
    let expected = [
        MusicCommand::Volume(30),
        MusicCommand::Skip,
        MusicCommand::Repeat(RepeatMode::Off),
        MusicCommand::Repeat(RepeatMode::All),
        MusicCommand::Search("hotel california".into()),
        MusicCommand::Volume(35),
    ];
    assert!(
        bot.transport
            .wait_for(WAIT, |t| expected
                .iter()
                .all(|c| t.music_commands().contains(c)))
            .await,
        "{:?}",
        bot.transport.music_commands()
    );
    assert!(
        common::eventually(|| bot
            .transport
            .music_commands()
            .iter()
            .any(|c| matches!(c, MusicCommand::Seek(_))))
        .await
    );
    // `?now` / `?queue` answers are for the person asking: posted, but no `!` command is.
    bot.text("alice", "?now").await;
    assert!(bot.wait_chat("Nothing is playing.").await);
    bot.text("alice", "?queue").await;
    assert!(bot.wait_chat("The queue is empty.").await);
    assert!(bot.wait_chat("Queued: Eagles - Hotel California").await);
    let chats = bot.transport.chats();
    assert!(!chats.iter().any(|c| c.starts_with('!')), "{chats:?}");
    bot.stop().await.unwrap();
}

#[tokio::test]
async fn queued_songs_keep_their_order() {
    let bot = start_with_music_panel(BotOptions::default(), 50).await;
    for i in 0..5 {
        bot.butler
            .music(MusicCommand::play(&format!("song {i}")))
            .await;
    }
    assert!(
        bot.transport
            .wait_for(WAIT, |t| t.music_commands().len() == 5)
            .await
    );
    let expected: Vec<MusicCommand> = (0..5)
        .map(|i| MusicCommand::Search(format!("song {i}")))
        .collect();
    assert_eq!(bot.transport.music_commands(), expected);
    bot.stop().await.unwrap();
}

#[tokio::test]
async fn music_bot_refusals_are_reported_in_chat() {
    let bot = start_with_music_panel(BotOptions::default(), 50).await;
    bot.transport.refuse_music("no results for that search");
    bot.text("alice", "?skip").await;
    assert!(bot.wait_chat("Music bot: no results for that search").await);
    bot.stop().await.unwrap();
}

#[tokio::test]
async fn without_a_panel_chat_fallback_can_be_disabled() {
    let bot = start_bot(BotOptions {
        tweak: Box::new(|c| c.mumina.music_chat_fallback = false),
        ..Default::default()
    })
    .await;
    bot.text("alice", "?skip").await;
    bot.text("alice", "?play https://example.com/a.mp3").await;
    bot.text("alice", "?ping").await;
    assert!(bot.wait_chat("Pong!").await);
    tokio::time::sleep(Duration::from_millis(200)).await;
    let chats = bot.transport.chats();
    assert!(!chats.iter().any(|c| c.starts_with('!')), "{chats:?}");
    bot.stop().await.unwrap();
}

#[tokio::test]
async fn text_play_recommend_history_and_dislike() {
    let bot = start_bot(BotOptions::default()).await;
    bot.text("alice", "?play hotel california").await;
    assert!(bot.wait_chat("Queued: Eagles - Hotel California").await);
    assert!(bot.wait_chat("!yplay hotel california").await);
    assert_eq!(
        bot.history.last_played().as_deref(),
        Some("Eagles - Hotel California")
    );

    bot.text("alice", "?recommend suomirock 2").await;
    assert!(bot.wait_chat("Queued 2 tracks:").await);
    assert!(
        bot.transport
            .wait_for(WAIT, |t| t
                .chats()
                .iter()
                .filter(|c| c.starts_with("!yplay"))
                .count()
                == 3)
            .await
    );

    bot.text("alice", "?play something chill").await;
    assert!(
        bot.transport
            .wait_for(WAIT, |t| t
                .chats()
                .iter()
                .filter(|c| c.starts_with("!yplay"))
                .count()
                == 4)
            .await
    );

    bot.text("alice", "?history").await;
    assert!(bot.wait_chat("Recently played:\n1. ").await);
    let last = bot.history.last_played().unwrap();
    bot.text("alice", "?dislike").await;
    assert!(bot.wait_chat("Noted, I'll avoid").await);
    assert!(bot.wait_chat("!skip").await);
    assert!(bot.history.is_disliked(&last));
    bot.stop().await.unwrap();
}

#[tokio::test]
async fn saysave_speaks_and_uploads_a_wav_attachment() {
    let bot = start_bot(BotOptions::default()).await;
    bot.text("alice", "?saysave Hello\\nworld").await;
    assert!(
        bot.transport
            .wait_for(WAIT, |t| !t.attachments().is_empty())
            .await
    );
    let att = &bot.transport.attachments()[0];
    assert_eq!(att.caption, "🗣️ Hello world");
    assert_eq!(&att.bytes[..4], b"RIFF");
    assert_eq!(att.path.extension().unwrap(), "wav");
    assert!(
        bot.transport
            .wait_for(WAIT, |t| !t.audio().is_empty())
            .await,
        "played aloud"
    );
    assert_eq!(bot.tts.texts(), vec!["Hello world"], "synthesized once");

    bot.text("alice", &format!("?saysave {}", "a".repeat(1001)))
        .await;
    assert!(bot.wait_chat("limited to 1000 characters").await);
    bot.text("alice", "?saysave").await;
    assert!(bot.wait_chat("Usage: ?saysave <text>").await);
    bot.stop().await.unwrap();
}

#[tokio::test]
async fn text_search_and_reminders() {
    let results = vec![SearchResult {
        title: "Weather".into(),
        snippet: "Sunny, 20C".into(),
        url: "https://w.example".into(),
    }];
    let bot = start_bot(BotOptions {
        llm: FakeLlm::new(&[Some("It is sunny today.")]),
        search_results: results,
        ..Default::default()
    })
    .await;
    bot.text("alice", "?search weather helsinki").await;
    assert!(bot.wait_chat("Haetaan verkosta: weather helsinki...").await);
    assert!(bot.wait_spoken("It is sunny today.").await);
    assert!(bot.llm.request_text(0).contains("Sunny, 20C"));

    bot.text("alice", "?remind in 1 second about tea").await;
    assert!(
        bot.wait_chat("Reminder scheduled: I will remind you in 1 second about tea.")
            .await
    );
    assert!(bot.wait_spoken("Reminder: tea").await);
    bot.text("alice", "?remind sometime").await;
    assert!(bot.wait_chat("Usage: ?remind").await);
    bot.stop().await.unwrap();
}

// --- voice commands (fallback keyword mode) ----------------------------------------------------

#[tokio::test]
async fn voice_tier1_bilingual_commands() {
    let bot = start_bot(BotOptions::default()).await;
    let b = &bot.butler;
    assert!(voice::handle(b, "alice", "Obama, volume 30.").await);
    assert!(bot.wait_chat("!volume 30").await);
    assert!(voice::handle(b, "alice", "obama hiljemmalle").await);
    assert!(bot.wait_chat("!volume 25").await);
    assert!(voice::handle(b, "alice", "Obama soita hotel california").await);
    assert!(bot.wait_chat("!yplay hotel california").await);
    assert!(bot.wait_spoken("Jonossa: Eagles - Hotel California").await);
    assert!(voice::handle(b, "alice", "obama seuraava").await);
    assert!(bot.wait_chat("!skip").await);
    assert!(voice::handle(b, "alice", "obama fast forward 30 seconds").await);
    assert!(bot.wait_chat("!seek +30").await);
    assert!(voice::handle(b, "alice", "obama seek to 1:30").await);
    assert!(bot.wait_chat("!seek 1:30").await);
    assert!(voice::handle(b, "alice", "obama play something chill").await);
    assert!(
        bot.transport
            .wait_for(WAIT, |t| t
                .chats()
                .iter()
                .filter(|c| c.starts_with("!yplay"))
                .count()
                == 2)
            .await
    );
    assert!(
        voice::handle(
            b,
            "alice",
            "opa muistuta minua 5 minuutin kuluttua asiasta sauna"
        )
        .await
    );
    assert!(
        bot.wait_spoken("Muistutan sinua 5 minuutin kuluttua.")
            .await
    );
    assert!(voice::handle(b, "alice", "obama unohda").await);
    assert!(bot.wait_spoken("Muisti tyhjennetty.").await);
    assert!(voice::handle(b, "alice", "obama oletko siellä").await);
    assert!(bot.wait_spoken("Pong! Olen täällä.").await);
    assert_eq!(bot.llm.request_count(), 0, "Tier 1 never calls the LLM");

    // Fallback mode: no activation keyword, no command.
    assert!(!voice::handle(b, "alice", "volume 99").await);
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(!bot.transport.chats().iter().any(|c| c == "!volume 99"));
    bot.stop().await.unwrap();
}

#[tokio::test]
async fn voice_tier2_recovers_misheard_and_natural_commands() {
    let bot = start_bot(llm(&[
        Some(r#"{"intent":"volume","volume":15,"confidence":0.92}"#),
        Some(r#"{"intent":"volume_delta","delta":-5,"confidence":0.9}"#),
        Some(r#"{"intent":"seek","delta_seconds":-20,"confidence":0.9}"#),
        Some(r#"{"intent":"remind","seconds":1800,"message":"stretch","confidence":0.95}"#),
    ]))
    .await;
    let b = &bot.butler;
    assert!(voice::handle(b, "alice", "obama volumj 15").await);
    assert!(bot.wait_chat("!volume 15").await);
    {
        let req = &bot.llm.requests.lock().unwrap()[0];
        assert_eq!(req.temperature, Some(0.0));
        assert_eq!(req.think, Some(ThinkSetting::Disabled));
        assert!(req.format.is_some(), "structured JSON output");
    }
    bot.butler.state.set_last_volume(50);
    assert!(voice::handle(b, "alice", "obama a bit quieter").await);
    assert!(bot.wait_chat("!volume 45").await);
    assert_eq!(bot.butler.state.last_volume(), 45);
    assert!(voice::handle(b, "alice", "obama go back twenty seconds").await);
    assert!(bot.wait_chat("!seek -20").await);
    assert!(voice::handle(b, "alice", "obama remind me in half an hour to stretch").await);
    assert!(
        bot.wait_spoken("Muistutan sinua 30 minuutin kuluttua.")
            .await
    );
    assert_eq!(bot.llm.request_count(), 4);
    bot.stop().await.unwrap();
}

#[tokio::test]
async fn voice_tier2_rejections_fall_back_to_chat() {
    let bot = start_bot(llm(&[
        Some(r#"{"intent":"volume","volume":15,"confidence":0.3}"#),
        Some("Hello there, Alice."),
        Some("A long answer."),
    ]))
    .await;
    let b = &bot.butler;
    assert!(voice::handle(b, "alice", "obama hello buddy").await);
    assert!(bot.wait_spoken("Hello there, Alice.").await);
    assert!(
        bot.llm
            .request_text(1)
            .contains("User alice says: hello buddy")
    );
    // Longer than VOICE_INTENT_LLM_MAX_WORDS: straight to chat, no Tier 2 call.
    assert!(
        voice::handle(
            b,
            "alice",
            "obama what do you think about the history of finnish saunas"
        )
        .await
    );
    assert!(bot.wait_spoken("A long answer.").await);
    assert_eq!(bot.llm.request_count(), 3);
    bot.stop().await.unwrap();
}

#[tokio::test]
async fn shut_up_interrupts_queued_speech() {
    let reply =
        "One is first. Two is second. Three is third. Four is fourth. Five is fifth. Six is sixth.";
    let bot = start_bot(BotOptions {
        llm: FakeLlm::new(&[Some(r#"{"intent":"none","confidence":1.0}"#), Some(reply)]),
        tts_delay: Duration::from_millis(60),
        ..Default::default()
    })
    .await;
    let b = &bot.butler;
    assert!(voice::handle(b, "alice", "obama tell me something").await);
    assert!(
        bot.transport
            .wait_for(WAIT, |t| !t.audio().is_empty())
            .await
    );
    assert!(voice::handle(b, "alice", "Obama, ole hiljaa!").await);
    assert_eq!(bot.transport.stop_count(), 1);
    tokio::time::sleep(Duration::from_millis(500)).await;
    let spoken = bot.transport.audio().len();
    assert!(
        spoken <= 2,
        "speech continued after shut up: {spoken} clips"
    );
    assert_eq!(bot.llm.request_count(), 2, "shut up never reaches the LLM");
    bot.stop().await.unwrap();
}

// --- lifecycle ---------------------------------------------------------------------------------

#[tokio::test]
async fn reconnects_after_transient_errors_and_drops() {
    let bot = build_bot(BotOptions::default());
    bot.transport
        .script_connect_errors([ButlerError::Transport("connection refused".into())]);
    let butler = bot.butler.clone();
    let run = tokio::spawn(async move { butler.run().await });
    assert!(
        bot.transport
            .wait_for(WAIT, |t| t.connect_count() >= 2)
            .await
    );
    tokio::time::sleep(Duration::from_millis(50)).await;
    bot.transport.drop_connection("server restart").await;
    assert!(
        bot.transport
            .wait_for(WAIT, |t| t.connect_count() >= 3)
            .await
    );
    bot.cancel.cancel();
    assert!(run.await.unwrap().is_ok(), "clean shutdown");
}

#[tokio::test]
async fn fatal_connection_errors_end_the_run_with_exit_code_2() {
    let bot = build_bot(BotOptions::default());
    bot.transport
        .script_connect_errors([ButlerError::FatalConnection(
            "certificate pin mismatch".into(),
        )]);
    let err = tokio::time::timeout(WAIT, bot.butler.run())
        .await
        .unwrap()
        .unwrap_err();
    assert!(err.is_fatal());
    assert_eq!(err.exit_code(), 2);
    assert_eq!(
        bot.transport.connect_count(),
        1,
        "no retry after a fatal error"
    );
}

#[tokio::test]
async fn welcomes_and_hourly_report() {
    let bot = start_bot(llm(&[Some("It is noon and Bob is here.")])).await;
    let mut bob = user(5, "bob");
    bot.transport
        .emit(TransportEvent::UserMoved {
            user: bob.clone(),
            from: Some(2),
        })
        .await;
    assert!(bot.wait_spoken("Tervetuloa bob").await);
    bob.channel_id = Some(7);
    let mut music = user(6, "MusicBot");
    music.is_bot = true;
    bot.transport.set_users(vec![
        user(5, "bob"),
        user(7, "bob"), // bob's phone
        music,
        user(4, "Obama"),
    ]);
    assert_eq!(active_users(&bot.butler).await, vec!["bob"]);
    hourly_report_once(&bot.butler).await;
    assert!(bot.wait_spoken("It is noon and Bob is here.").await);
    let prompt = bot.llm.request_text(0);
    assert!(prompt.contains("bob") && !prompt.contains("MusicBot"));
    bot.stop().await.unwrap();
}

#[tokio::test]
async fn syncs_volume_from_music_bot_on_connect_and_updates() {
    let mut music = user(6, "mumina-music-bot");
    music.is_bot = true;
    let bot = start_bot(BotOptions::default()).await;
    bot.transport
        .set_users(vec![user(1, "alice"), music.clone()]);
    // Reconnect so `sync_music_volume` sees the music bot in the channel.
    bot.transport
        .emit(TransportEvent::Disconnected {
            reason: "refresh".into(),
        })
        .await;
    assert!(bot.wait_chat("!volume").await);
    bot.transport
        .emit(TransportEvent::TextMessage {
            sender: music,
            body: "Volume: 20%".into(),
        })
        .await;
    assert!(
        bot.transport
            .wait_for(WAIT, |_| bot.butler.state.last_volume() == 20)
            .await
    );
    assert!(voice::handle(&bot.butler, "alice", "obama hiljemmalle").await);
    assert!(bot.wait_chat("!volume 15").await);
    bot.stop().await.unwrap();
}
