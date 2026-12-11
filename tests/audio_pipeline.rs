//! Phase 4/6 gate: incoming audio -> silence segmentation -> wake word -> STT -> voice router,
//! with bot-audio filtering, wake word barge-in, stream isolation and keyword fallback mode.
#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use std::sync::atomic::Ordering;
use std::time::Duration;

use common::{
    BotOptions, FakeLlm, TestBot, WAIT, WAKE_SAMPLE, eventually, marker_detector, start_bot, user,
};
use mumina_butler::transport::{TransportEvent, User};

/// 20 ms voice packet at 48 kHz.
const PACKET: usize = 960;
const CHIME: i16 = 9;

async fn speak(bot: &TestBot, who: &User, value: i16, packets: usize) {
    for _ in 0..packets {
        assert!(
            bot.transport
                .emit(TransportEvent::Voice {
                    user: who.clone(),
                    pcm: vec![value; PACKET]
                })
                .await
        );
    }
}

fn chimes(bot: &TestBot) -> usize {
    bot.transport
        .audio()
        .iter()
        .filter(|a| a.first() == Some(&CHIME))
        .count()
}

fn wake_bot(llm: FakeLlm) -> BotOptions {
    BotOptions {
        detector: Some(marker_detector(2)),
        chime: Some(vec![CHIME; 50]),
        llm,
        ..Default::default()
    }
}

#[tokio::test]
async fn fallback_mode_transcribes_every_utterance_but_needs_a_keyword() {
    let bot = start_bot(BotOptions::default()).await;
    let alice = user(2, "alice");
    bot.stt.push("Obama, volume 40");
    speak(&bot, &alice, 500, 10).await;
    assert!(bot.wait_chat("!volume 40").await);
    bot.stt.push("volume 70");
    speak(&bot, &alice, 500, 10).await;
    assert!(eventually(|| bot.stt.calls.load(Ordering::SeqCst) == 2).await);
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(!bot.transport.chats().contains(&"!volume 70".to_string()));
    assert_eq!(
        bot.butler.state.transcripts().len(),
        2,
        "transcripts kept for context"
    );
    bot.stop().await.unwrap();
}

#[tokio::test]
async fn ignores_bots_ignored_users_self_and_short_noise() {
    let bot = start_bot(BotOptions::default()).await;
    let mut robot = user(3, "Helper");
    robot.is_bot = true;
    speak(&bot, &robot, 500, 10).await;
    speak(&bot, &user(4, "MusicBot"), 500, 10).await;
    speak(&bot, &user(1, "Obama"), 500, 10).await;
    speak(&bot, &user(2, "alice"), 500, 1).await; // 20 ms < MIN_AUDIO_LENGTH
    tokio::time::sleep(Duration::from_millis(400)).await;
    assert_eq!(bot.stt.calls.load(Ordering::SeqCst), 0);
    bot.stop().await.unwrap();
}

#[tokio::test]
async fn listening_off_drops_audio() {
    let bot = start_bot(BotOptions::default()).await;
    bot.text("alice", "?listen").await;
    assert!(bot.wait_chat("Listening: OFF").await);
    speak(&bot, &user(2, "alice"), 500, 10).await;
    tokio::time::sleep(Duration::from_millis(400)).await;
    assert_eq!(bot.stt.calls.load(Ordering::SeqCst), 0);
    bot.stop().await.unwrap();
}

#[tokio::test]
async fn wake_word_gates_transcription_and_chimes() {
    let bot = start_bot(wake_bot(FakeLlm::default())).await;
    let (alice, bob) = (user(2, "alice"), user(3, "bob"));
    // Bob talks without the wake word: never transcribed.
    speak(&bot, &bob, 500, 12).await;
    // Alice says the wake word (2 frames = 8 packets) then a command.
    bot.stt.push("hey jarvis volume 20");
    speak(&bot, &alice, WAKE_SAMPLE, 8).await;
    assert!(
        bot.transport.wait_for(WAIT, |_| chimes(&bot) == 1).await,
        "chime on detection"
    );
    speak(&bot, &alice, 500, 10).await;
    assert!(bot.wait_chat("!volume 20").await);
    assert_eq!(
        bot.stt.calls.load(Ordering::SeqCst),
        1,
        "only the woken utterance is transcribed"
    );

    // Without a keyword in the transcript the command still runs (the wake word was heard).
    bot.stt.push("skip");
    speak(&bot, &alice, WAKE_SAMPLE, 8).await;
    assert!(bot.wait_chat("!skip").await);
    assert_eq!(
        chimes(&bot),
        2,
        "no extra ack after transcription in wake word mode"
    );
    bot.stop().await.unwrap();
}

#[tokio::test]
async fn wake_word_streams_are_isolated_per_speaker() {
    let bot = start_bot(wake_bot(FakeLlm::default())).await;
    let (alice, bob) = (user(2, "alice"), user(3, "bob"));
    // One wake frame each: neither reaches 2 consecutive hits.
    speak(&bot, &alice, WAKE_SAMPLE, 4).await;
    speak(&bot, &bob, WAKE_SAMPLE, 4).await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(chimes(&bot), 0);
    // Alice's second frame completes her streak.
    speak(&bot, &alice, WAKE_SAMPLE, 4).await;
    assert!(bot.transport.wait_for(WAIT, |_| chimes(&bot) == 1).await);
    bot.stop().await.unwrap();
}

#[tokio::test]
async fn wake_word_barges_in_on_speech() {
    let reply = "First sentence here. Second sentence here. Third sentence here. Fourth one here.";
    let mut opts = wake_bot(FakeLlm::new(&[
        Some(r#"{"intent":"none","confidence":1.0}"#),
        Some(reply),
    ]));
    opts.tts_delay = Duration::from_millis(80);
    let bot = start_bot(opts).await;
    let alice = user(2, "alice");
    bot.stt.push("tell me a story");
    speak(&bot, &alice, WAKE_SAMPLE, 8).await;
    speak(&bot, &alice, 500, 5).await;
    assert!(
        bot.transport
            .wait_for(WAIT, |t| t
                .audio()
                .iter()
                .any(|a| a.first() == Some(&common::TTS_SAMPLE)))
            .await
    );
    // Addressing the bot again interrupts it.
    speak(&bot, &alice, WAKE_SAMPLE, 8).await;
    assert!(bot.transport.wait_for(WAIT, |t| t.stop_count() == 1).await);
    tokio::time::sleep(Duration::from_millis(500)).await;
    let spoken = bot
        .transport
        .audio()
        .iter()
        .filter(|a| a.first() == Some(&common::TTS_SAMPLE))
        .count();
    assert!(spoken < 4, "speech continued after barge-in: {spoken}");
    bot.stop().await.unwrap();
}

#[tokio::test]
async fn barge_in_can_be_disabled() {
    let mut opts = wake_bot(FakeLlm::default());
    opts.tweak = Box::new(|c| c.wakeword.barge_in = false);
    let bot = start_bot(opts).await;
    speak(&bot, &user(2, "alice"), WAKE_SAMPLE, 8).await;
    assert!(bot.transport.wait_for(WAIT, |_| chimes(&bot) == 1).await);
    assert_eq!(bot.transport.stop_count(), 0);
    bot.stop().await.unwrap();
}

#[tokio::test]
async fn reconnect_discards_partial_utterances() {
    let bot = start_bot(BotOptions::default()).await;
    bot.stt.push("obama volume 10");
    speak(&bot, &user(2, "alice"), 500, 10).await;
    bot.transport.drop_connection("blip").await;
    assert!(
        bot.transport
            .wait_for(WAIT, |t| t.connect_count() >= 2)
            .await
    );
    tokio::time::sleep(Duration::from_millis(300)).await;
    // Either the clip was already processed before the drop or it was discarded; it is
    // never transcribed twice.
    assert!(bot.stt.calls.load(Ordering::SeqCst) <= 1);
    bot.stop().await.unwrap();
}
