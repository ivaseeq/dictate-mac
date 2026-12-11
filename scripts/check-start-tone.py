"""Verify the in-memory cue and menu preference from the unpacked app."""

import io
from pathlib import Path
import sys
import tempfile
from unittest.mock import Mock, patch
import wave

from dictate_mac import config, state
from dictate_mac.menubar import MenubarApp


bundle = Path(sys.argv[1]).resolve()
assert Path(state.__file__).resolve().is_relative_to(bundle)
cue = state._start_sound_wav()
assert state._start_sound_wav() is cue
with wave.open(io.BytesIO(cue), "rb") as sound:
    assert (sound.getframerate(), sound.getnchannels(), sound.getsampwidth()) == (16000, 1, 2)
    assert sound.getnframes() == 2240


def inspect_playback(source, *, stdin):
    assert source == "/dev/stdin"
    assert stdin.seekable() and stdin.tell() == 0
    assert stdin.read() == cue


with patch.object(state, "_play", side_effect=inspect_playback) as play:
    state._play_start_sound()
    play.assert_called_once()

with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / "config.json"
    with patch.object(config, "config_path", return_value=path):
        assert config.load().start_sound
        app = object.__new__(MenubarApp)
        app._settings = state.Settings()
        item = Mock()
        app._toggle_start_sound(item)
        assert not item.state and not config.load().start_sound

print("Bundled generated cue and persistent Play start sound preference verified.")
