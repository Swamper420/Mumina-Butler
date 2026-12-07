"""Stand-in for Mumina's `mumina-bot-bridge` used by tests/test_mumina_link.py.

Speaks the same JSON-lines protocol: emits `ready` plus a scripted set of events, then records
every command it receives (and its argv / password env) to $FAKE_BRIDGE_LOG as JSON lines.
"""

import base64
import json
import os
import sys


def emit(event):
    sys.stdout.write(json.dumps(event) + "\n")
    sys.stdout.flush()


def record(entry):
    with open(os.environ["FAKE_BRIDGE_LOG"], "a", encoding="utf-8") as log:
        log.write(json.dumps(entry) + "\n")


def peer(session_id, nickname, channel_id, is_bot=False):
    return {
        "session_id": session_id,
        "nickname": nickname,
        "channel_id": channel_id,
        "self_muted": False,
        "self_deafened": False,
        "is_bot": is_bot,
    }


def main():
    record({"argv": sys.argv[1:], "password": os.environ.get("MUMINA_BOT_PASSWORD")})
    mode = os.environ.get("FAKE_BRIDGE_MODE", "ok")
    if mode == "fatal":
        emit({"type": "connect_failed", "message": "certificate mismatch", "retryable": False})
        sys.exit(2)
    if mode == "retry":
        emit({"type": "connect_failed", "message": "timed out", "retryable": True})
        sys.exit(1)

    emit({
        "type": "ready",
        "protocol": int(os.environ.get("FAKE_BRIDGE_PROTOCOL", "1")),
        "session_id": 1,
        "nickname": "Obama",
        "server_name": "Test Server",
        "identity_fingerprint": "ab:cd",
        "channel_id": 1,
        "channels": [
            {"id": 1, "name": "General", "description": "", "is_default": True},
            {"id": 2, "name": "AFK", "description": "", "is_default": False},
        ],
        "peers": [
            peer(1, "Obama", 1, is_bot=True),
            peer(2, "Alice", 1),
            peer(3, "MusicBot", 1, is_bot=True),
            peer(4, "Bob", 2),
        ],
    })
    pcm = base64.b64encode(b"\x01\x00\x02\x00").decode()
    emit({"type": "chat", "message_id": 9, "channel_id": 1, "sender_session": 1,
          "sender_nickname": "Obama", "is_own": True, "body": "own echo", "attachment": None})
    emit({"type": "chat", "message_id": 10, "channel_id": 2, "sender_session": 4,
          "sender_nickname": "Bob", "is_own": False, "body": "other channel", "attachment": None})
    emit({"type": "chat", "message_id": 11, "channel_id": 1, "sender_session": 2,
          "sender_nickname": "Alice", "is_own": False, "body": "?ping", "attachment": None})
    emit({"type": "voice", "session_id": 2, "channel_id": 1, "seq": 5, "pcm": pcm})
    emit({"type": "voice", "session_id": 99, "channel_id": 1, "seq": 1, "pcm": pcm})
    emit({"type": "peer_updated", "peer": peer(4, "Bob", 1)})
    emit({"type": "peer_left", "session_id": 3})

    for line in sys.stdin:
        command = json.loads(line)
        record(command)
        if "id" in command:
            emit({"type": "result", "id": command["id"], "ok": True, "error": None})
        if command["cmd"] == "quit":
            return


if __name__ == "__main__":
    main()
