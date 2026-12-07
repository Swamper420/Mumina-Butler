"""pymumble-compatible connection to a Mumina server.

Mumina (https://github.com/Swamper420/Mumina) speaks QUIC with Ed25519 auth, TOFU certificate
pinning and Opus voice, which is a lot to reimplement in Python. Instead this module runs the
`mumina-bot-bridge` binary (shipped in Mumina's Linux bot release tarball) as a child process
and talks to it over line-delimited JSON on stdin/stdout:

    Butler  --{"cmd": "speak", "pcm": <base64 s16le>}-->  mumina-bot-bridge  --QUIC-->  server
    Butler  <--{"type": "voice", "pcm": ...}-----------  mumina-bot-bridge  <--QUIC--  server

`MuminaConnection` mirrors the small part of `pymumble_py3.Mumble` the Butler uses (`users`,
`channels`, `sound_output`, `callbacks`, `start`/`is_ready`/`is_alive`/`stop`), so the rest of
the bot does not care which server it is on. Audio is 48 kHz mono signed 16-bit PCM both ways,
exactly as with pymumble. The bridge protocol is documented in Mumina's docs/BOTS.md.
"""

import base64
import html
import itertools
import json
import logging
import os
import queue
import re
import shutil
import subprocess
import threading
import time

BRIDGE_PROTOCOL_VERSION = 1
MAX_CHAT_BYTES = 16 * 1024  # Mumina's server-side chat body limit
EXIT_FATAL = 2

_BLOCK_TAG_RE = re.compile(r"<\s*(br|/p|/div|/li|/tr|/h[1-6])\b[^>]*>", re.IGNORECASE)
_LI_RE = re.compile(r"<\s*li\b[^>]*>", re.IGNORECASE)
_TAG_RE = re.compile(r"<[^>]+>")
_SPACES_RE = re.compile(r"[ \t]+")


class MuminaBridgeError(Exception):
    """The bridge could not connect, or died. Retrying later may help."""


class MuminaFatalError(MuminaBridgeError):
    """Retrying cannot help without a configuration change (certificate pin, password,
    unknown channel, missing bridge binary)."""


def html_to_text(markup):
    """Mumble chat is HTML; Mumina chat is plain text. Keep line breaks and list bullets."""
    if not markup:
        return ""
    text = _BLOCK_TAG_RE.sub("\n", markup)
    text = _LI_RE.sub("• ", text)
    text = html.unescape(_TAG_RE.sub("", text))
    lines = [_SPACES_RE.sub(" ", line).strip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def truncate_utf8(text, limit=MAX_CHAT_BYTES):
    encoded = text.encode("utf-8")
    if len(encoded) <= limit:
        return text
    return encoded[: limit - 3].decode("utf-8", errors="ignore") + "..."


class Callbacks:
    """`pymumble`'s callback registry (`set_callback(name, fn)`)."""

    def __init__(self, logger):
        self._callbacks = {}
        self._logger = logger

    def set_callback(self, name, function):
        self._callbacks[name] = function

    add_callback = set_callback

    def remove_callback(self, name, function=None):
        self._callbacks.pop(name, None)

    def fire(self, name, *args):
        function = self._callbacks.get(name)
        if function is None:
            return
        try:
            function(*args)
        except Exception:
            self._logger.exception("Error in '%s' callback", name)


class Users(dict):
    """Session id -> user dict (`name`, `session`, `channel_id`, `self_mute`, `self_deaf`,
    `is_bot`), like `pymumble`'s user list."""

    def __init__(self):
        super().__init__()
        self.myself_session = None

    @property
    def myself(self):
        return self.get(self.myself_session)


class Channel(dict):
    def __init__(self, connection, info):
        super().__init__(
            channel_id=info["id"],
            name=info["name"],
            description=info.get("description", ""),
            is_default=info.get("is_default", False),
        )
        self._connection = connection

    def send_text_message(self, message):
        self._connection.send_text(message, channel_id=self["channel_id"])

    def move_in(self, session=None):
        self._connection.join_channel(self["channel_id"])


class Channels(dict):
    def find_by_name(self, name):
        wanted = (name or "").strip().lower()
        for channel in self.values():
            if channel["name"].lower() == wanted:
                return channel
        return None


class SoundOutput:
    """`pymumble`'s `sound_output`: queue 48 kHz mono s16le PCM to be spoken."""

    def __init__(self, connection):
        self._connection = connection

    def add_sound(self, pcm):
        if not pcm:
            return
        if len(pcm) % 2:
            pcm = pcm[:-1]
        self._connection.send_command(
            {"cmd": "speak", "pcm": base64.b64encode(pcm).decode("ascii")}
        )

    def clear_buffer(self):
        self._connection.send_command({"cmd": "stop_speaking"})


class SoundChunk:
    def __init__(self, pcm, sequence):
        self.pcm = pcm
        self.sequence = sequence
        self.size = len(pcm)
        self.duration = len(pcm) / 2 / 48000
        self.time = time.time()


class TextMessage:
    def __init__(self, actor, message, channel_id, attachment=None):
        self.actor = actor
        self.message = message
        self.channel_id = [channel_id]
        self.session = []
        self.attachment = attachment


class MuminaConnection:
    """One Mumina session through a `mumina-bot-bridge` child process.

    Like `pymumble.Mumble`, one object is one connection attempt: create a new one to reconnect.
    """

    def __init__(
        self,
        server,
        nickname,
        password="",
        *,
        bridge_path="mumina-bot-bridge",
        data_dir="data/mumina",
        channel=None,
        fingerprint=None,
        trust_on_first_use=False,
        bitrate_kbps=64,
        logger=None,
    ):
        self.server = server
        self.nickname = nickname
        self.password = password or ""
        self.bridge_path = bridge_path
        self.data_dir = data_dir
        self.channel = channel
        self.fingerprint = fingerprint
        self.trust_on_first_use = trust_on_first_use
        self.bitrate_kbps = bitrate_kbps
        self.logger = logger or logging.getLogger("MuminaLink")

        self.users = Users()
        self.channels = Channels()
        self.sound_output = SoundOutput(self)
        self.callbacks = Callbacks(self.logger)

        self.server_name = None
        self.identity_fingerprint = None
        self._receive_sound = True
        self._proc = None
        self._write_lock = threading.Lock()
        self._ready = threading.Event()
        self._failure = None
        self._closed = threading.Event()
        self._ids = itertools.count(1)
        self._pending = {}
        # Chat / roster callbacks may block (LLM calls); keep them off the reader thread so
        # voice keeps flowing.
        self._callback_queue = queue.Queue()

    # ---- pymumble-compatible lifecycle ------------------------------------------------------

    def set_receive_sound(self, value):
        self._receive_sound = bool(value)

    def start(self):
        executable = shutil.which(self.bridge_path) or (
            self.bridge_path if os.path.isfile(self.bridge_path) else None
        )
        if executable is None:
            raise MuminaFatalError(
                f"mumina-bot-bridge not found ('{self.bridge_path}'). Install it from the Mumina "
                "bot release tarball or set MUMINA_BRIDGE_PATH."
            )
        args = [
            executable,
            "--server", self.server,
            "--nickname", self.nickname,
            "--data-dir", self.data_dir,
            "--bitrate-kbps", str(int(self.bitrate_kbps)),
        ]
        if self.channel:
            args += ["--channel", self.channel]
        if self.fingerprint:
            args += ["--fingerprint", self.fingerprint]
        if self.trust_on_first_use:
            args.append("--trust-on-first-use")
        if not self._receive_sound:
            args.append("--deaf")
        env = dict(os.environ)
        env.pop("MUMINA_BOT_PASSWORD", None)
        if self.password:
            # Environment, not argv: argv is visible to every local user in `ps`.
            env["MUMINA_BOT_PASSWORD"] = self.password

        self.logger.info(f"🔌 Connecting to Mumina server {self.server} via {executable}...")
        self._proc = subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        for target, name in (
            (self._read_events, "mumina-events"),
            (self._read_logs, "mumina-logs"),
            (self._run_callbacks, "mumina-callbacks"),
        ):
            threading.Thread(target=target, name=name, daemon=True).start()

    def is_ready(self, timeout=30):
        """Block until connected. Raises `MuminaBridgeError` / `MuminaFatalError` on failure."""
        if not self._ready.wait(timeout):
            raise MuminaBridgeError(f"no answer from mumina-bot-bridge within {timeout} s")
        if self._failure is not None:
            raise self._failure
        return True

    def is_alive(self):
        return (
            self._proc is not None
            and self._proc.poll() is None
            and self._ready.is_set()
            and self._failure is None
            and not self._closed.is_set()
        )

    def stop(self):
        proc = self._proc
        if proc is None:
            return
        if proc.poll() is None:
            self.send_command({"cmd": "quit"})
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        self._closed.set()
        self._ready.set()
        self._callback_queue.put(None)

    # ---- commands ---------------------------------------------------------------------------

    def send_command(self, command):
        proc = self._proc
        if proc is None or proc.stdin is None:
            return False
        line = (json.dumps(command, ensure_ascii=False) + "\n").encode("utf-8")
        try:
            with self._write_lock:
                proc.stdin.write(line)
                proc.stdin.flush()
            return True
        except (BrokenPipeError, OSError, ValueError):
            self._closed.set()
            return False

    def _request(self, command, description):
        request_id = next(self._ids)
        self._pending[request_id] = description
        command["id"] = request_id
        if not self.send_command(command):
            self._pending.pop(request_id, None)

    def send_text(self, message, channel_id=None):
        body = truncate_utf8(html_to_text(message))
        if not body:
            return
        command = {"cmd": "send_message", "body": body}
        if channel_id is not None:
            command["channel_id"] = channel_id
        self._request(command, "send chat message")

    def send_file(self, path, caption="", channel_id=None):
        """Upload a local file into chat (Mumina stores and serves it to everyone)."""
        command = {"cmd": "send_file", "path": os.path.abspath(path), "caption": caption}
        if channel_id is not None:
            command["channel_id"] = channel_id
        self._request(command, f"upload {os.path.basename(path)}")

    def join_channel(self, channel):
        self._request({"cmd": "join_channel", "channel": str(channel)}, f"join channel {channel}")

    # ---- event handling ---------------------------------------------------------------------

    def _read_events(self):
        for raw in self._proc.stdout:
            try:
                event = json.loads(raw)
            except ValueError:
                self.logger.warning(f"Ignoring malformed bridge output: {raw[:200]!r}")
                continue
            try:
                self._handle_event(event)
            except Exception:
                self.logger.exception(f"Error handling bridge event {event.get('type')}")
        code = self._proc.wait()
        if not self._ready.is_set():
            error = MuminaFatalError if code == EXIT_FATAL else MuminaBridgeError
            self._failure = self._failure or error(f"mumina-bot-bridge exited with code {code}")
        self._closed.set()
        self._ready.set()

    def _read_logs(self):
        for raw in self._proc.stderr:
            line = raw.decode("utf-8", errors="replace").rstrip()
            if not line:
                continue
            if " ERROR " in line:
                self.logger.error(f"[bridge] {line}")
            elif " WARN " in line:
                self.logger.warning(f"[bridge] {line}")
            else:
                self.logger.debug(f"[bridge] {line}")

    def _run_callbacks(self):
        while True:
            item = self._callback_queue.get()
            if item is None:
                return
            name, args = item
            self.callbacks.fire(name, *args)

    def _defer(self, name, *args):
        self._callback_queue.put((name, args))

    def _handle_event(self, event):
        kind = event.get("type")
        if kind == "voice":
            self._on_voice(event)
        elif kind == "ready":
            self._on_ready(event)
        elif kind == "connect_failed":
            error = MuminaBridgeError if event.get("retryable") else MuminaFatalError
            self._failure = error(event.get("message", "connection failed"))
            self._ready.set()
        elif kind == "chat":
            self._on_chat(event)
        elif kind == "peer_joined":
            user = self._user_from(event["peer"])
            self.users[user["session"]] = user
            self._defer("user_created", user)
        elif kind == "peer_updated":
            self._on_peer_updated(event["peer"])
        elif kind == "peer_left":
            user = self.users.pop(event["session_id"], None)
            if user is not None:
                self._defer("user_removed", user, None)
        elif kind == "channels":
            self._set_channels(event["channels"])
        elif kind == "result":
            description = self._pending.pop(event.get("id"), "command")
            if not event.get("ok"):
                self.logger.warning(f"⚠️ Mumina: could not {description}: {event.get('error')}")
        elif kind == "error":
            self.logger.warning(f"⚠️ Mumina: {event.get('message')}")
        elif kind == "disconnected":
            self.logger.warning(f"⚠️ Disconnected from Mumina: {event.get('reason')}")
            self._closed.set()

    def _on_ready(self, event):
        if event.get("protocol") != BRIDGE_PROTOCOL_VERSION:
            self._failure = MuminaFatalError(
                f"mumina-bot-bridge speaks protocol {event.get('protocol')}, this Butler "
                f"expects {BRIDGE_PROTOCOL_VERSION}; update one of them"
            )
            self._ready.set()
            return
        self.server_name = event.get("server_name")
        self.identity_fingerprint = event.get("identity_fingerprint")
        self._set_channels(event.get("channels", []))
        self.users.clear()
        for peer in event.get("peers", []):
            user = self._user_from(peer)
            self.users[user["session"]] = user
        self.users.myself_session = event["session_id"]
        if self.users.myself is None:
            self.users[event["session_id"]] = {
                "session": event["session_id"],
                "name": event.get("nickname", self.nickname),
                "channel_id": event.get("channel_id"),
                "self_mute": False,
                "self_deaf": False,
                "is_bot": True,
            }
        self.logger.info(
            f"✅ Mumina: connected to '{self.server_name}' as {event.get('nickname')} "
            f"(identity {self.identity_fingerprint})"
        )
        self._ready.set()

    def _on_voice(self, event):
        if not self._receive_sound:
            return
        user = self.users.get(event["session_id"])
        if user is None:
            return
        pcm = base64.b64decode(event["pcm"])
        self.callbacks.fire("sound_received", user, SoundChunk(pcm, event.get("seq", 0)))

    def _on_chat(self, event):
        if event.get("is_own"):
            return
        me = self.users.myself
        # Like Mumble: the bot only "receives" messages posted in its own channel.
        if me is None or event.get("channel_id") != me.get("channel_id"):
            return
        message = TextMessage(
            actor=event.get("sender_session"),
            message=event.get("body", ""),
            channel_id=event.get("channel_id"),
            attachment=event.get("attachment"),
        )
        self._defer("text_received", message)

    def _on_peer_updated(self, peer):
        fresh = self._user_from(peer)
        user = self.users.get(fresh["session"])
        if user is None:
            self.users[fresh["session"]] = fresh
            self._defer("user_created", fresh)
            return
        mods = {k: v for k, v in fresh.items() if user.get(k) != v}
        user.update(fresh)
        if mods:
            self._defer("user_updated", user, mods)

    def _set_channels(self, channels):
        fresh = Channels()
        for info in channels:
            fresh[info["id"]] = Channel(self, info)
        self.channels = fresh

    @staticmethod
    def _user_from(peer):
        return {
            "session": peer["session_id"],
            "name": peer["nickname"],
            "channel_id": peer.get("channel_id"),
            "self_mute": peer.get("self_muted", False),
            "self_deaf": peer.get("self_deafened", False),
            "is_bot": peer.get("is_bot", False),
        }
