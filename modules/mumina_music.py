"""Translate the Butler's botamusique-style music commands to `mumina-music-bot` chat commands.

`mumina-music-bot` (Mumina's yt-dlp music bot) understands most botamusique commands as-is
(`!yplay`, `!play`, `!pause`, `!stop`, `!skip`, `!volume`, `!np`, `!queue`, `!clear`). The rest
map as closely as its feature set allows:

| Butler (botamusique)     | mumina-music-bot                         |
|--------------------------|------------------------------------------|
| `!yplay <url>`           | `!url <url>` (`!yplay` only searches)    |
| `!file <name>`           | `!local <name>` (its local song cache)   |
| `!repeat 0` / `!repeat n`| `!repeat off` / `!repeat one`            |
| `!mode one-shot`         | `!repeat off`                            |
| `!mode repeat`           | `!repeat all`                            |
| `!mode random`           | `!shuffle`                               |
| `!radio <stream url>`    | `!url <stream url>`                      |
| `!mode autoplay`, `!radio <name>` | unsupported (returns `None`)    |
"""

import re

PREFIX = "!"

_URL_RE = re.compile(r"^https?://\S+$", re.IGNORECASE)

_DIRECT = {
    "VOLUME": "volume",
    "PLAY_GENERIC": "play",
    "PAUSE": "pause",
    "STOP": "stop",
    "SKIP": "skip",
    "NOW_PLAYING": "np",
    "QUEUE": "queue",
    "CLEAR": "clear",
}

_MODES = {
    "one-shot": "repeat off",
    "oneshot": "repeat off",
    "one shot": "repeat off",
    "repeat": "repeat all",
    "loop": "repeat all",
    "random": "shuffle",
    "shuffle": "shuffle",
}


def _is_url(text):
    return bool(_URL_RE.match(text.strip()))


def to_mumina_music_command(command_key, argument=""):
    """Return the chat line for `mumina-music-bot`, or `None` if it has no equivalent."""
    argument = (argument or "").strip()

    def line(name, arg=""):
        return f"{PREFIX}{name} {arg}".strip()

    if command_key in _DIRECT:
        return line(_DIRECT[command_key], argument)
    if command_key == "PLAY_YOUTUBE":
        return line("url" if _is_url(argument) else "yplay", argument)
    if command_key == "FILE":
        return line("local", argument)
    if command_key == "REPEAT":
        try:
            count = int(argument or "1")
        except ValueError:
            return None
        return line("repeat", "off" if count <= 0 else "one")
    if command_key == "MODE":
        mode = _MODES.get(argument.lower())
        return line(mode) if mode else None
    if command_key == "RADIO":
        return line("url", argument) if _is_url(argument) else None
    return None
