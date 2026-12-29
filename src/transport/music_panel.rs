//! Pure translation of [`MusicCommand`]s into `mumina-music-bot` panel requests (Mumina's
//! `StreamKind::BotPanel`, protocol v6+). Panel requests reach the music bot through the server
//! without posting anything in chat; `!np` / `!queue` are answered from the bot's published
//! [`MusicPanel`] instead of asking it at all.

use std::fmt::Write as _;
use std::time::Duration;

use mumina_protocol::{
    MusicClear, MusicLibrarySort, MusicPanel, MusicPlacement, MusicRepeat, MusicRequest,
    MusicSource, MusicStatus, MusicTrack,
};

use super::{ChannelId, MusicState, Playback, SessionId};
use crate::music::{MusicCommand, RepeatMode, SeekTarget};

/// Most queue entries listed in a `?queue` reply.
const QUEUE_LINES: usize = 15;

/// How to carry out one music command over the panel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Plan {
    /// Answered from the published panel; nothing is sent to the bot.
    Reply(String),
    /// Send this request (`slow`: may wait on a download / search).
    Request { request: MusicRequest, slow: bool },
    /// Look `query` up in the bot's library, then queue the best match.
    Local(String),
}

/// A music bot's published panel, with what we know about the bot.
#[derive(Debug, Clone)]
pub struct Candidate {
    pub session_id: SessionId,
    /// The bot's nickname, when it is in the roster.
    pub name: Option<String>,
    pub channel_id: Option<ChannelId>,
    pub panel: MusicPanel,
    /// Time since the bot produced the panel.
    pub age: Duration,
}

/// The music bot to control: the one named `preferred` (case-insensitive) when set, else one
/// in `own_channel`, else the first. `None` when no candidate fits.
#[must_use]
pub fn pick<'a>(
    candidates: &'a [Candidate],
    preferred: Option<&str>,
    own_channel: Option<ChannelId>,
) -> Option<&'a Candidate> {
    if let Some(name) = preferred {
        return candidates.iter().find(|c| {
            c.name
                .as_deref()
                .is_some_and(|n| n.eq_ignore_ascii_case(name))
        });
    }
    candidates
        .iter()
        .find(|c| own_channel.is_some() && c.channel_id == own_channel)
        .or_else(|| candidates.first())
}

/// The panel request (or local answer) for `command`, given the bot's panel `elapsed` after it
/// was produced.
#[must_use]
pub fn plan(command: &MusicCommand, panel: &MusicPanel, elapsed: Duration) -> Plan {
    let quick = |request| Plan::Request {
        request,
        slow: false,
    };
    let slow = |source| Plan::Request {
        request: enqueue(source),
        slow: true,
    };
    match command {
        MusicCommand::Search(query) => slow(MusicSource::Search {
            query: query.clone(),
        }),
        MusicCommand::Url(url) => slow(MusicSource::Link { url: url.clone() }),
        MusicCommand::Local(name) => Plan::Local(name.clone()),
        MusicCommand::Resume => quick(MusicRequest::Resume),
        MusicCommand::Pause => quick(MusicRequest::Pause),
        MusicCommand::Stop => quick(MusicRequest::Stop),
        MusicCommand::Skip => quick(MusicRequest::Next),
        MusicCommand::Clear => quick(MusicRequest::ClearQueue {
            scope: MusicClear::All,
            revision: panel.queue_revision,
        }),
        MusicCommand::Volume(pct) => quick(MusicRequest::SetVolume {
            pct: (*pct).min(100),
        }),
        MusicCommand::Repeat(mode) => quick(MusicRequest::SetRepeat(repeat(*mode))),
        MusicCommand::Shuffle => quick(MusicRequest::Shuffle),
        MusicCommand::Seek(target) => quick(MusicRequest::Seek {
            position_ms: seek_position(*target, panel, elapsed),
        }),
        MusicCommand::NowPlaying => Plan::Reply(now_playing(panel, elapsed)),
        MusicCommand::Queue => Plan::Reply(queue(panel)),
    }
}

/// Whether the music bot refuses `request` once the queue changed after the panel it was
/// planned from (protocol v6+ guards queue edits with `MusicPanel::queue_revision`).
#[must_use]
pub const fn is_revision_bound(request: &MusicRequest) -> bool {
    matches!(
        request,
        MusicRequest::ClearQueue { .. }
            | MusicRequest::RemoveQueued { .. }
            | MusicRequest::MoveQueued { .. }
    )
}

/// The library lookup behind [`Plan::Local`].
#[must_use]
pub fn library_lookup(query: &str) -> MusicRequest {
    MusicRequest::Library {
        query: query.to_string(),
        sort: MusicLibrarySort::MostPlayed,
        offset: 0,
        limit: 1,
    }
}

/// Queue library song `track_id` at the end.
#[must_use]
pub fn enqueue_library(track_id: i64) -> MusicRequest {
    enqueue(MusicSource::Library { track_id })
}

/// Queue `source` at the end. Songs that are already coming up are added again without asking:
/// a spoken request has nobody at a dialog to answer `MusicResponse::Duplicates`.
fn enqueue(source: MusicSource) -> MusicRequest {
    MusicRequest::Enqueue {
        sources: vec![source],
        placement: MusicPlacement::End,
        shuffle: false,
        ask_duplicates: false,
    }
}

const fn repeat(mode: RepeatMode) -> MusicRepeat {
    match mode {
        RepeatMode::Off => MusicRepeat::Off,
        RepeatMode::One => MusicRepeat::One,
        RepeatMode::All => MusicRepeat::All,
    }
}

/// Absolute seek position in ms; relative offsets start from the extrapolated position and
/// stay within the current song.
fn seek_position(target: SeekTarget, panel: &MusicPanel, elapsed: Duration) -> u64 {
    let wanted = match target {
        SeekTarget::Absolute(secs) => secs.saturating_mul(1000),
        SeekTarget::Relative(delta) => {
            let now = panel.position_after(elapsed);
            let offset = delta.unsigned_abs().saturating_mul(1000);
            if delta < 0 {
                now.saturating_sub(offset)
            } else {
                now.saturating_add(offset)
            }
        }
    };
    match panel.current.as_ref().and_then(|t| t.duration_ms) {
        Some(duration) => wanted.min(duration),
        None => wanted,
    }
}

fn track_label(track: &MusicTrack) -> String {
    match track.artist.as_deref().filter(|a| !a.trim().is_empty()) {
        Some(artist) => format!("{artist} - {}", track.title),
        None => track.title.clone(),
    }
}

fn clock(ms: u64) -> String {
    let secs = ms / 1000;
    if secs >= 3600 {
        format!("{}:{:02}:{:02}", secs / 3600, secs / 60 % 60, secs % 60)
    } else {
        format!("{}:{:02}", secs / 60, secs % 60)
    }
}

/// Upcoming songs listed in [`MusicState`].
const UPCOMING: usize = 3;

/// The panel as the rest of the bot sees it.
#[must_use]
pub fn state(panel: &MusicPanel) -> MusicState {
    let next = panel
        .current_index
        .and_then(|i| usize::try_from(i).ok())
        .map_or(0, |i| i + 1);
    MusicState {
        volume: panel.volume_pct.min(100),
        playback: match panel.status {
            MusicStatus::Playing | MusicStatus::Loading => Playback::Playing,
            MusicStatus::Paused => Playback::Paused,
            MusicStatus::Stopped => Playback::Idle,
        },
        repeat: match panel.repeat {
            MusicRepeat::Off => RepeatMode::Off,
            MusicRepeat::One => RepeatMode::One,
            MusicRepeat::All => RepeatMode::All,
        },
        current: panel.current.as_ref().map(track_label),
        upcoming: panel
            .queue
            .iter()
            .skip(next)
            .take(UPCOMING)
            .map(track_label)
            .collect(),
    }
}

/// `?now` reply: the current song with position, or that nothing plays.
#[must_use]
pub fn now_playing(panel: &MusicPanel, elapsed: Duration) -> String {
    let Some(track) = panel
        .current
        .as_ref()
        .filter(|_| panel.status != MusicStatus::Stopped)
    else {
        return "Nothing is playing.".into();
    };
    let position = clock(panel.position_after(elapsed));
    let time = match track.duration_ms {
        Some(d) => format!("{position} / {}", clock(d)),
        None => position,
    };
    let state = match panel.status {
        MusicStatus::Paused => " (paused)",
        MusicStatus::Loading => " (loading)",
        MusicStatus::Playing | MusicStatus::Stopped => "",
    };
    format!(
        "Now playing: {} [{time}]{state} - volume {}%",
        track_label(track),
        panel.volume_pct
    )
}

/// `?queue` reply: the first [`QUEUE_LINES`] songs, the current one marked.
#[must_use]
pub fn queue(panel: &MusicPanel) -> String {
    if panel.queue.is_empty() {
        return "The queue is empty.".into();
    }
    let total = usize::try_from(panel.queue_total)
        .unwrap_or(usize::MAX)
        .max(panel.queue.len());
    let mut out = format!("Queue ({total} song{}):", if total == 1 { "" } else { "s" });
    let current = panel.current_index.and_then(|i| usize::try_from(i).ok());
    for (i, track) in panel.queue.iter().take(QUEUE_LINES).enumerate() {
        let marker = if Some(i) == current { "> " } else { "" };
        let _ = write!(out, "\n{marker}{}. {}", i + 1, track_label(track));
    }
    if total > QUEUE_LINES {
        let _ = write!(out, "\n...and {} more", total - QUEUE_LINES);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn track(title: &str, artist: Option<&str>, duration_ms: Option<u64>) -> MusicTrack {
        MusicTrack {
            key: title.into(),
            title: title.into(),
            artist: artist.map(Into::into),
            duration_ms,
            ..MusicTrack::default()
        }
    }

    fn playing(position_ms: u64) -> MusicPanel {
        let song = track("Africa", Some("Toto"), Some(295_000));
        MusicPanel {
            status: MusicStatus::Playing,
            current_index: Some(0),
            current: Some(song.clone()),
            position_ms,
            volume_pct: 40,
            queue: vec![song, track("Rosanna", None, None)],
            queue_total: 2,
            queue_ids: vec![11, 12],
            queue_revision: 7,
            ..MusicPanel::default()
        }
    }

    fn request(plan: Plan) -> MusicRequest {
        match plan {
            Plan::Request { request, .. } => request,
            other => panic!("expected a request, got {other:?}"),
        }
    }

    #[test]
    fn maps_commands_to_requests() {
        let p = playing(0);
        let z = Duration::ZERO;
        assert_eq!(
            plan(&MusicCommand::Search("toto africa".into()), &p, z),
            Plan::Request {
                request: MusicRequest::Enqueue {
                    sources: vec![MusicSource::Search {
                        query: "toto africa".into()
                    }],
                    placement: MusicPlacement::End,
                    shuffle: false,
                    ask_duplicates: false,
                },
                slow: true,
            }
        );
        assert_eq!(
            request(plan(
                &MusicCommand::Url("https://x.org/a.mp3".into()),
                &p,
                z
            )),
            MusicRequest::Enqueue {
                sources: vec![MusicSource::Link {
                    url: "https://x.org/a.mp3".into()
                }],
                placement: MusicPlacement::End,
                shuffle: false,
                ask_duplicates: false,
            }
        );
        let cases = [
            (MusicCommand::Resume, MusicRequest::Resume),
            (MusicCommand::Pause, MusicRequest::Pause),
            (MusicCommand::Stop, MusicRequest::Stop),
            (MusicCommand::Skip, MusicRequest::Next),
            (
                MusicCommand::Clear,
                MusicRequest::ClearQueue {
                    scope: MusicClear::All,
                    revision: 7,
                },
            ),
            (MusicCommand::Shuffle, MusicRequest::Shuffle),
            (
                MusicCommand::Volume(30),
                MusicRequest::SetVolume { pct: 30 },
            ),
            (
                MusicCommand::Repeat(RepeatMode::All),
                MusicRequest::SetRepeat(MusicRepeat::All),
            ),
            (
                MusicCommand::Repeat(RepeatMode::Off),
                MusicRequest::SetRepeat(MusicRepeat::Off),
            ),
        ];
        for (command, expected) in cases {
            assert_eq!(
                plan(&command, &p, z),
                Plan::Request {
                    request: expected,
                    slow: false
                },
                "{command}"
            );
        }
        assert_eq!(
            plan(&MusicCommand::Local("africa".into()), &p, z),
            Plan::Local("africa".into())
        );
    }

    #[test]
    fn seeks_relative_to_the_extrapolated_position() {
        let p = playing(60_000);
        let seek = |target, elapsed| request(plan(&MusicCommand::Seek(target), &p, elapsed));
        assert_eq!(
            seek(SeekTarget::Relative(30), Duration::from_secs(10)),
            MusicRequest::Seek {
                position_ms: 100_000
            }
        );
        assert_eq!(
            seek(SeekTarget::Relative(-120), Duration::ZERO),
            MusicRequest::Seek { position_ms: 0 }
        );
        assert_eq!(
            seek(SeekTarget::Absolute(90), Duration::ZERO),
            MusicRequest::Seek {
                position_ms: 90_000
            }
        );
        // Never past the end of the song.
        assert_eq!(
            seek(SeekTarget::Absolute(3600), Duration::ZERO),
            MusicRequest::Seek {
                position_ms: 295_000
            }
        );
    }

    #[test]
    fn answers_now_playing_and_queue_locally() {
        let p = playing(83_000);
        assert_eq!(
            plan(&MusicCommand::NowPlaying, &p, Duration::from_secs(2)),
            Plan::Reply("Now playing: Toto - Africa [1:25 / 4:55] - volume 40%".into())
        );
        let paused = MusicPanel {
            status: MusicStatus::Paused,
            ..p.clone()
        };
        assert!(now_playing(&paused, Duration::from_secs(60)).contains("[1:23 / 4:55] (paused)"));
        assert_eq!(
            now_playing(&MusicPanel::default(), Duration::ZERO),
            "Nothing is playing."
        );
        assert_eq!(
            plan(&MusicCommand::Queue, &p, Duration::ZERO),
            Plan::Reply("Queue (2 songs):\n> 1. Toto - Africa\n2. Rosanna".into())
        );
        assert_eq!(queue(&MusicPanel::default()), "The queue is empty.");

        let long = MusicPanel {
            queue: (0..20)
                .map(|i| track(&format!("Song {i}"), None, None))
                .collect(),
            queue_total: 120,
            current_index: None,
            ..p
        };
        let text = queue(&long);
        assert!(text.starts_with("Queue (120 songs):\n1. Song 0"));
        assert!(text.contains("\n15. Song 14\n...and 105 more"));
        assert_eq!(clock(3_725_000), "1:02:05");
    }

    #[test]
    fn summarizes_the_panel() {
        let state = state(&playing(0));
        assert_eq!(state.playback, Playback::Playing);
        assert_eq!((state.volume, state.repeat), (40, RepeatMode::Off));
        assert_eq!(state.current.as_deref(), Some("Toto - Africa"));
        assert_eq!(state.upcoming, ["Rosanna"]);
    }

    #[test]
    fn only_queue_edits_are_revision_bound() {
        assert!(is_revision_bound(&MusicRequest::ClearQueue {
            scope: MusicClear::All,
            revision: 1
        }));
        assert!(is_revision_bound(&MusicRequest::RemoveQueued {
            entry_ids: vec![1],
            revision: 1
        }));
        assert!(!is_revision_bound(&MusicRequest::Next));
        assert!(!is_revision_bound(&enqueue_library(3)));
    }

    #[test]
    fn picks_the_named_bot_then_the_same_channel() {
        let bot = |id, name: &str, channel| Candidate {
            session_id: id,
            name: Some(name.into()),
            channel_id: Some(channel),
            panel: MusicPanel::default(),
            age: Duration::ZERO,
        };
        let all = [bot(3, "Jukebox", 7), bot(5, "MusicBot", 1)];
        assert_eq!(pick(&all, None, Some(1)).map(|c| c.session_id), Some(5));
        assert_eq!(pick(&all, None, Some(9)).map(|c| c.session_id), Some(3));
        assert_eq!(pick(&all, None, None).map(|c| c.session_id), Some(3));
        assert_eq!(
            pick(&all, Some("jukebox"), Some(1)).map(|c| c.session_id),
            Some(3)
        );
        assert!(pick(&all, Some("Other"), Some(1)).is_none());
        assert!(pick(&[], None, Some(1)).is_none());
    }
}
