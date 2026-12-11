//! Direct `mumina-music-bot` command formatting (no radio / autoplay commands).

use mumina_butler::music::{MusicCommand, RepeatMode, is_url};

#[test]
fn play_searches_or_plays_urls() {
    assert_eq!(
        MusicCommand::play("hotel california").to_string(),
        "!yplay hotel california"
    );
    assert_eq!(
        MusicCommand::play("https://www.youtube.com/watch?v=abc").to_string(),
        "!url https://www.youtube.com/watch?v=abc"
    );
    assert_eq!(
        MusicCommand::play("HTTP://radio.example/stream").to_string(),
        "!url HTTP://radio.example/stream"
    );
    assert_eq!(
        MusicCommand::play("https://a.example and more").to_string(),
        "!yplay https://a.example and more",
        "text with a URL inside is a search"
    );
    assert!(!is_url("ftp://example.com/a"));
}

#[test]
fn controls_map_one_to_one() {
    let cases = [
        (MusicCommand::Resume, "!play"),
        (MusicCommand::Pause, "!pause"),
        (MusicCommand::Stop, "!stop"),
        (MusicCommand::Skip, "!skip"),
        (MusicCommand::Clear, "!clear"),
        (MusicCommand::NowPlaying, "!np"),
        (MusicCommand::Queue, "!queue"),
        (MusicCommand::Shuffle, "!shuffle"),
        (MusicCommand::Local("intro.mp3".into()), "!local intro.mp3"),
        (MusicCommand::volume(35), "!volume 35"),
        (MusicCommand::volume(250), "!volume 100"),
    ];
    for (cmd, line) in cases {
        assert_eq!(cmd.to_string(), line);
    }
}

#[test]
fn repeat_and_modes() {
    assert_eq!(
        MusicCommand::Repeat(RepeatMode::from_count(0)).to_string(),
        "!repeat off"
    );
    assert_eq!(
        MusicCommand::Repeat(RepeatMode::from_count(-1)).to_string(),
        "!repeat off"
    );
    assert_eq!(
        MusicCommand::Repeat(RepeatMode::from_count(5)).to_string(),
        "!repeat one"
    );
    assert_eq!(
        MusicCommand::Repeat(RepeatMode::All).to_string(),
        "!repeat all"
    );
    for (mode, line) in [
        ("one-shot", Some("!repeat off")),
        ("oneshot", Some("!repeat off")),
        ("repeat", Some("!repeat all")),
        ("loop", Some("!repeat all")),
        ("random", Some("!shuffle")),
        ("shuffle", Some("!shuffle")),
        ("autoplay", None),
        ("radio", None),
    ] {
        assert_eq!(
            MusicCommand::mode(mode).map(|c| c.to_string()).as_deref(),
            line,
            "{mode}"
        );
    }
}
