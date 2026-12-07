"""Tests for the Mumina backend: the pymumble-compatible MuminaConnection (driven against a fake
`mumina-bot-bridge` speaking the real JSON-lines protocol), HTML→text chat conversion and the
mumina-music-bot command translation."""

import base64
import json
import os
import stat
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from modules.mumina_link import (
    MuminaBridgeError,
    MuminaConnection,
    MuminaFatalError,
    html_to_text,
    truncate_utf8,
)
from modules.mumina_music import to_mumina_music_command

FAKE_BRIDGE = Path(__file__).resolve().parent / "fake_mumina_bridge.py"


def _wait_for(predicate, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


class FakeBridgeTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        tmp = Path(self.tmp.name)
        self.log_path = tmp / "bridge.log"
        self.log_path.touch()
        self.bridge = tmp / "mumina-bot-bridge"
        self.bridge.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE_BRIDGE}" "$@"\n')
        self.bridge.chmod(self.bridge.stat().st_mode | stat.S_IEXEC)
        self._env = dict(os.environ)
        os.environ["FAKE_BRIDGE_LOG"] = str(self.log_path)
        self.connections = []

    def tearDown(self):
        for conn in self.connections:
            conn.stop()
        os.environ.clear()
        os.environ.update(self._env)
        self.tmp.cleanup()

    def connect(self, **kwargs):
        conn = MuminaConnection(
            "mumina://example:7474#sha256:00",
            "Obama",
            password=kwargs.pop("password", "hunter2"),
            bridge_path=str(self.bridge),
            data_dir=self.tmp.name,
            **kwargs,
        )
        self.connections.append(conn)
        return conn

    def log(self):
        return [json.loads(l) for l in self.log_path.read_text().splitlines() if l.strip()]

    def commands(self):
        return [entry for entry in self.log() if "cmd" in entry]


class MuminaConnectionTests(FakeBridgeTestCase):
    def test_pymumble_compatible_session(self):
        conn = self.connect(bitrate_kbps=48)
        texts, sounds, updates = [], [], []
        conn.callbacks.set_callback("text_received", texts.append)
        conn.callbacks.set_callback("sound_received", lambda user, chunk: sounds.append((user, chunk)))
        conn.callbacks.set_callback("user_updated", lambda user, mods: updates.append((dict(user), mods)))
        conn.set_receive_sound(True)
        conn.start()
        self.assertTrue(conn.is_ready())
        self.assertTrue(conn.is_alive())

        # Roster and channels as pymumble shapes them.
        self.assertEqual(conn.users.myself_session, 1)
        self.assertEqual(conn.users.myself["name"], "Obama")
        self.assertEqual(conn.users.myself["channel_id"], 1)
        self.assertEqual(conn.channels.find_by_name("general")["channel_id"], 1)
        self.assertIsNone(conn.channels.find_by_name("Nope"))

        # Only other people's messages in the bot's channel arrive; voice from known sessions.
        self.assertTrue(_wait_for(lambda: texts and sounds and updates))
        self.assertEqual([(m.actor, m.message) for m in texts], [(2, "?ping")])
        user, chunk = sounds[0]
        self.assertEqual(user["name"], "Alice")
        self.assertEqual(chunk.pcm, b"\x01\x00\x02\x00")
        self.assertEqual(len(sounds), 1, "voice from unknown sessions is dropped")
        self.assertEqual(updates[0][0]["name"], "Bob")
        self.assertEqual(updates[0][1], {"channel_id": 1})
        self.assertTrue(_wait_for(lambda: 3 not in conn.users), "peer_left removes users")

        # Commands: HTML chat becomes plain text, PCM is base64, channel moves by id.
        conn.channels[1].send_text_message("<b>Status:</b><br/>LLM: <span>Online</span> &amp; ready")
        conn.sound_output.add_sound(b"\x10\x00\x20\x00\x30")
        conn.sound_output.clear_buffer()
        conn.channels.find_by_name("AFK").move_in()
        conn.stop()
        self.assertFalse(conn.is_alive())

        cmds = self.commands()
        self.assertEqual(cmds[0]["cmd"], "send_message")
        self.assertEqual(cmds[0]["body"], "Status:\nLLM: Online & ready")
        self.assertEqual(cmds[0]["channel_id"], 1)
        self.assertEqual(cmds[1], {"cmd": "speak", "pcm": base64.b64encode(b"\x10\x00\x20\x00").decode()})
        self.assertEqual(cmds[2], {"cmd": "stop_speaking"})
        self.assertEqual(cmds[3]["cmd"], "join_channel")
        self.assertEqual(cmds[3]["channel"], "2")
        self.assertEqual(cmds[-1], {"cmd": "quit"})

        # The password travels in the environment, never on the command line.
        launch = self.log()[0]
        self.assertEqual(launch["password"], "hunter2")
        self.assertNotIn("hunter2", launch["argv"])
        self.assertIn("--bitrate-kbps", launch["argv"])
        self.assertEqual(launch["argv"][launch["argv"].index("--bitrate-kbps") + 1], "48")

    def test_deaf_when_not_receiving_sound(self):
        conn = self.connect()
        conn.set_receive_sound(False)
        conn.start()
        conn.is_ready()
        self.assertIn("--deaf", self.log()[0]["argv"])

    def test_fatal_connect_failure(self):
        os.environ["FAKE_BRIDGE_MODE"] = "fatal"
        conn = self.connect()
        conn.start()
        with self.assertRaises(MuminaFatalError) as ctx:
            conn.is_ready()
        self.assertIn("certificate mismatch", str(ctx.exception))
        self.assertFalse(conn.is_alive())

    def test_retryable_connect_failure(self):
        os.environ["FAKE_BRIDGE_MODE"] = "retry"
        conn = self.connect()
        conn.start()
        with self.assertRaises(MuminaBridgeError) as ctx:
            conn.is_ready()
        self.assertNotIsInstance(ctx.exception, MuminaFatalError)

    def test_protocol_mismatch_is_fatal(self):
        os.environ["FAKE_BRIDGE_PROTOCOL"] = "99"
        conn = self.connect()
        conn.start()
        with self.assertRaises(MuminaFatalError):
            conn.is_ready()

    def test_missing_bridge_binary_is_fatal(self):
        conn = MuminaConnection("host", "Obama", bridge_path=str(Path(self.tmp.name) / "missing"))
        with self.assertRaises(MuminaFatalError):
            conn.start()


class ChatTextTests(unittest.TestCase):
    def test_html_to_text(self):
        self.assertEqual(html_to_text("<b>Available Commands:</b><br/>?help, ?ping"),
                         "Available Commands:\n?help, ?ping")
        self.assertEqual(html_to_text("<ul><li>one</li><li>two</li></ul>"), "• one\n• two")
        self.assertEqual(html_to_text("<code>a &lt; b</code>"), "a < b")
        self.assertEqual(html_to_text(""), "")

    def test_truncate_utf8_respects_limit_and_characters(self):
        text = "ä" * 10_000  # 20 000 bytes
        out = truncate_utf8(text)
        self.assertLessEqual(len(out.encode("utf-8")), 16 * 1024)
        self.assertTrue(out.endswith("..."))
        self.assertEqual(truncate_utf8("short"), "short")


class MuminaMusicCommandTests(unittest.TestCase):
    def test_translation(self):
        cases = {
            ("PLAY_YOUTUBE", "daft punk"): "!yplay daft punk",
            ("PLAY_YOUTUBE", "https://www.youtube.com/watch?v=x"): "!url https://www.youtube.com/watch?v=x",
            ("PLAY_GENERIC", ""): "!play",
            ("PAUSE", ""): "!pause",
            ("STOP", ""): "!stop",
            ("SKIP", ""): "!skip",
            ("VOLUME", "40"): "!volume 40",
            ("NOW_PLAYING", ""): "!np",
            ("QUEUE", ""): "!queue",
            ("CLEAR", ""): "!clear",
            ("FILE", "intro"): "!local intro",
            ("REPEAT", "0"): "!repeat off",
            ("REPEAT", "2"): "!repeat one",
            ("MODE", "one-shot"): "!repeat off",
            ("MODE", "repeat"): "!repeat all",
            ("MODE", "random"): "!shuffle",
            ("RADIO", "https://stream.example/radio.mp3"): "!url https://stream.example/radio.mp3",
        }
        for (key, arg), expected in cases.items():
            self.assertEqual(to_mumina_music_command(key, arg), expected, (key, arg))

    def test_unsupported(self):
        self.assertIsNone(to_mumina_music_command("MODE", "autoplay"))
        self.assertIsNone(to_mumina_music_command("RADIO", "yle radio suomi"))
        self.assertIsNone(to_mumina_music_command("REPEAT", "lots"))
        self.assertIsNone(to_mumina_music_command("NOPE", ""))


if __name__ == "__main__":
    unittest.main()
