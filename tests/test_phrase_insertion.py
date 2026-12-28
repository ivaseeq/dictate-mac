"""Streaming phrase boundaries, ordering and guarded output without a mic."""

import asyncio
import unittest
from threading import Event
from unittest.mock import Mock, patch

import numpy as np

from dictate_mac import state
from dictate_mac.audio import BLOCK_SIZE, Recorder
from dictate_mac.phrases import Phrases, PhraseTarget
from dictate_mac.typer import FocusChanged, _post_pair, type_text_quartz

VOICE = np.full(BLOCK_SIZE, 0.1, dtype=np.float32)
QUIET = np.zeros_like(VOICE)


class PhraseTests(unittest.TestCase):
    def test_long_phrase_and_later_phrases_keep_every_voiced_block(self):
        phrases = Phrases()
        long_phrase = [VOICE] * 100
        phrases.feed([QUIET, *long_phrase, QUIET, QUIET, VOICE, QUIET, QUIET, VOICE])
        phrases.finish()
        self.assertEqual([len(phrase) for phrase in phrases.pending], [102, 3, 1])
        self.assertTrue(all(block is VOICE for block in phrases.pending[0][:-2]))
        self.assertEqual(phrases.cursor, 107)

    def test_focus_loss_is_sticky_even_if_user_returns(self):
        original = Mock()
        original.can_insert.side_effect = [True, False, True]
        target = PhraseTarget(original, Event())
        self.assertTrue(target.is_current())
        with patch("Quartz.CGEventPostToPid") as post:
            for _ in range(2):
                with self.assertRaises(FocusChanged):
                    _post_pair(None, None, target)
            post.assert_not_called()

    def test_quartz_reports_exact_prefix_on_interruption(self):
        with patch("dictate_mac.typer.time.sleep"), patch(
            "dictate_mac.typer._post_unicode", side_effect=[None, None, FocusChanged()]
        ):
            with self.assertRaises(FocusChanged) as error:
                type_text_quartz("тест", target=Mock())
        self.assertEqual(error.exception.sent_chars, 2)


class RecordingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.target = Mock()
        self.target.can_insert.return_value = True
        self.machine = state.DictationMachine(capture_target=lambda: self.target)
        self.machine._recorder = Recorder()
        stream = patch("dictate_mac.audio.sd.InputStream")
        stream.start()
        self.addCleanup(stream.stop)
        for name in ("_play_start_sound", "_play", "_save_last_recording"):
            patcher = patch.object(state, name)
            patcher.start()
            self.addCleanup(patcher.stop)

    def feed(self, *blocks):
        for block in blocks:
            self.machine._recorder._callback(block[:, None], len(block), None, None)

    async def test_slow_decode_and_stop_drain_in_order_without_replaying(self):
        gate = Event()
        started = Event()

        def decode(audio, _language, *, model_kind):
            self.assertEqual(model_kind, state.MODEL_KIND_LOCAL)
            if np.isclose(audio[0], .1):
                started.set()
                gate.wait(2)
            return str(round(float(audio[0]), 2))

        with patch.object(state, "asr_transcribe", side_effect=decode) as decoder, patch.object(
            state, "emit_text"
        ) as emit:
            await self.machine._start_recording()
            self.feed(VOICE, QUIET, QUIET)
            await self.machine._pump_once()
            self.assertTrue(await asyncio.to_thread(started.wait, 1))
            emit.assert_not_called()
            self.feed(VOICE * 2, QUIET, QUIET, VOICE * 3, QUIET, QUIET, VOICE * 4)
            await self.machine._pump_once()
            self.assertEqual(decoder.call_count, 1)
            self.assertEqual(len(self.machine._phrases.pending), 2)
            finish = asyncio.create_task(self.machine._stop_and_process())
            await asyncio.sleep(.03)
            self.assertFalse(self.machine._recorder.is_recording)
            gate.set()
            await asyncio.wait_for(finish, 2)
            self.assertEqual([call.args[0] for call in emit.call_args_list], ["0.1 ", "0.2 ", "0.3 ", "0.4 "])
            self.assertEqual(self.machine.last_result, "0.1 0.2 0.3 0.4")
            self.assertEqual(self.machine.uninserted_result, "")

    async def test_partially_sent_phrase_retains_only_uninserted_suffix(self):
        with patch.object(state, "asr_transcribe", side_effect=["слово", "дальше"]), patch.object(
            state, "emit_text", side_effect=FocusChanged(2)
        ) as emit:
            await self.machine._start_recording()
            self.feed(VOICE, QUIET, QUIET, VOICE)
            await self.machine._stop_and_process()
            self.assertEqual(self.machine.last_result, "слово дальше")
            self.assertEqual(self.machine.uninserted_result, "ово дальше")
            self.assertEqual(emit.call_count, 1)

    async def test_unaddressable_backend_offers_full_manual_copy(self):
        self.machine._settings.output_backend = "osascript"
        with patch.object(state, "asr_transcribe", return_value="фраза"), patch.object(
            state, "emit_text"
        ) as emit:
            await self.machine._start_recording()
            self.feed(VOICE)
            await self.machine._stop_and_process()
            emit.assert_not_called()
            self.assertEqual(self.machine.last_result, "фраза")
            self.assertEqual(self.machine.uninserted_result, "фраза")

    async def test_slow_focus_lookup_does_not_delay_capture(self):
        gate = Event()
        self.machine._capture_target = lambda: gate.wait(2)
        try:
            await asyncio.wait_for(self.machine._start_recording(), timeout=0.3)
            self.assertTrue(self.machine._recorder.is_recording)
            self.assertFalse(self.machine._target_future.done())
        finally:
            gate.set()
            await self.machine._target_future
            await self.machine._cancel_recording()


if __name__ == "__main__":
    unittest.main()
