"""Lightweight macOS regression checks. No model, microphone or global input."""

import tempfile
from pathlib import Path
import unittest
from unittest.mock import AsyncMock, Mock, patch

import AppKit
import numpy as np

from dictate_mac import state, typer
from dictate_mac.hotkey import HotkeyEdge, HotkeyEvent, K_VK_RIGHT_OPTION
from dictate_mac.state import State


class FeedbackTests(unittest.IsolatedAsyncioTestCase):
    async def test_outcomes_and_busy_hotkey(self):
        for branch, outcome in (
            ("success", "Done"), ("cancel", "Cancelled"), ("silence", "No speech detected"),
            ("empty", "No text recognized"), ("asr", "Recognition failed"),
            ("vad", "Audio processing failed"), ("output", "Insertion failed"),
            ("start", "Recording failed"), ("stop", "Recording failed"),
        ):
            with self.subTest(branch=branch):
                events = []
                machine = state.DictationMachine(on_status=lambda *args: events.append(args))
                machine._recorder = Mock()
                audio = np.ones(16, dtype=np.float32)
                machine._recorder.stop.return_value = audio
                if branch == "start":
                    machine._recorder.start.side_effect = RuntimeError()
                if branch == "stop":
                    machine._recorder.stop.side_effect = RuntimeError()

                def recognize(*args, **kwargs):
                    machine._hotkey_queue.put(HotkeyEvent(HotkeyEdge.PRESS, 0, K_VK_RIGHT_OPTION))
                    if branch == "asr":
                        raise ValueError("fixture")
                    return "" if branch == "empty" else "тест"

                with (
                    patch.object(state, "_play"), patch.object(state, "_save_last_recording"),
                    patch.object(state, "trim_silence", return_value=audio[:0] if branch == "silence" else audio,
                                 side_effect=ValueError() if branch == "vad" else None),
                    patch.object(state, "asr_transcribe", side_effect=recognize),
                    patch.object(state, "emit_text", side_effect=RuntimeError() if branch == "output" else None) as emit,
                ):
                    await machine._start_recording()
                    if branch == "cancel":
                        await machine._cancel_recording()
                    elif branch != "start":
                        await machine._stop_and_process()
                    self.assertEqual(events[-1], (State.READY, outcome))
                    if branch == "success":
                        self.assertEqual([s for s, _ in events], [
                            State.RECORDING, State.TRANSCRIBING, State.TRANSCRIBING, State.TYPING, State.READY,
                        ])
                        self.assertEqual(emit.call_args.args[0], "тест ")
                        await machine._pump_once()
                        self.assertEqual(machine.state, State.READY)
                        machine._hotkey_queue.put(HotkeyEvent(HotkeyEdge.PRESS, 0, K_VK_RIGHT_OPTION))
                        await machine._pump_once()
                        self.assertEqual(machine.state, State.RECORDING)
                    elif branch != "output":
                        emit.assert_not_called()

    async def test_watcher_failure_closes_recording(self):
        machine = state.DictationMachine()
        machine._recorder = Mock(is_recording=True)
        machine._watcher = Mock()
        machine._watcher.is_alive.return_value = False
        with patch.object(machine, "_warmup", new_callable=AsyncMock):
            await machine.run()
        self.assertEqual(machine.state, State.ERROR)
        machine._recorder.stop.assert_called_once()


class StorageTests(unittest.TestCase):
    def test_replaces_existing_wav_privately(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "last.wav"
            path.write_bytes(b"old")
            path.chmod(0o644)
            with patch.object(state, "LAST_RECORDING_WAV", path):
                state._save_last_recording(np.zeros(16, dtype=np.float32))
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)
                saved = path.read_bytes()
                with patch.object(state.os, "replace", side_effect=OSError("fixture")):
                    state._save_last_recording(np.ones(16, dtype=np.float32))
                self.assertEqual(path.read_bytes(), saved)
                self.assertEqual(list(path.parent.iterdir()), [path])


class UnicodeTests(unittest.TestCase):
    def test_quartz_payload(self):
        import Quartz
        with patch.object(Quartz, "CGEventPost") as post:
            for char in ("Ж", "😀"):
                typer._post_unicode(char)
                for call in post.call_args_list:
                    _, event = call.args
                    _, payload = Quartz.CGEventKeyboardGetUnicodeString(event, 4, None, None)
                    self.assertEqual(payload, char)
                self.assertEqual(post.call_count, 2)
                post.reset_mock()


class ClipboardTests(unittest.TestCase):
    def test_failed_write_never_posts_paste(self):
        with patch.object(AppKit, "NSPasteboard") as boards, patch.object(typer, "_post_cmd_v") as post:
            board = boards.generalPasteboard.return_value
            board.setString_forType_.return_value = False
            with self.assertRaisesRegex(RuntimeError, "write transcript"):
                typer.paste_text("dictated")
            post.assert_not_called()

    def test_failed_shortcut_restores_original(self):
        board = AppKit.NSPasteboard.pasteboardWithUniqueName()
        self.addCleanup(board.releaseGlobally)
        kind = AppKit.NSPasteboardTypeString
        board.setString_forType_("original", kind)
        with (
            patch.object(AppKit, "NSPasteboard") as boards, patch.object(typer.time, "sleep"),
            patch.object(typer, "_post_cmd_v", side_effect=RuntimeError("send failed")),
        ):
            boards.generalPasteboard.return_value = board
            with self.assertRaisesRegex(RuntimeError, "send failed"):
                typer.paste_text("dictated")
        self.assertEqual(board.stringForType_(kind), "original")

    def test_competing_writes(self):
        for external, restore, expected in (
            (0, True, "original"), (1, True, "new"), (2, True, "new"), (0, False, "dictated"),
        ):
            with self.subTest(external=external, restore=restore):
                board = AppKit.NSPasteboard.pasteboardWithUniqueName()
                self.addCleanup(board.releaseGlobally)
                kind = AppKit.NSPasteboardTypeString
                board.setString_forType_("original", kind)
                calls = 0

                def wait(_seconds):
                    nonlocal calls
                    calls += 1
                    if calls == external:
                        board.clearContents()
                        board.setString_forType_("new", kind)

                with (
                    patch.object(AppKit, "NSPasteboard") as boards,
                    patch.object(typer.time, "sleep", side_effect=wait),
                    patch.object(typer, "_post_cmd_v") as post,
                ):
                    boards.generalPasteboard.return_value = board
                    if external == 1:
                        with self.assertRaisesRegex(RuntimeError, "Clipboard changed"):
                            typer.paste_text("dictated")
                        post.assert_not_called()
                    else:
                        typer.paste_text("dictated", restore_clipboard=restore)
                        post.assert_called_once()
                    self.assertEqual(board.stringForType_(kind), expected)


if __name__ == "__main__":
    unittest.main(argv=["test_dictation_feedback"])
