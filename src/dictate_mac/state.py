"""Asyncio state machine that drives the dictation loop.

Lifecycle:

    STARTING  ──► DOWNLOADING_MODEL (first run only)
              ──► LOADING_MODEL       (cache or download finished)
              ──► READY               (hotkey armed)
                  │
                  ├── Right Option press  ──►  RECORDING
                  ├── Right Option press  ──►  TRANSCRIBING
                  ├── audio ready         ──►  TYPING
                  └── done                ──►  READY

    ERROR     ── warmup failure is RETRYABLE (hotkey stays armed, a
                 Right Option press re-runs the warmup); hotkey-permission
                 failure is terminal until process exit.

The state machine is the only thing allowed to call ``Recorder.start`` /
``stop`` and to invoke ``transcriber.transcribe`` + ``typer.type_text``.
It owns a queue bridged to the hotkey tap thread.

The ``State`` enum is the user-facing status string — the menu bar
shows ``"Status: <state.value>"`` for the current enum value. Keep the
strings short and human-readable.

``Settings.language`` holds an ISO-639-1
code or the sentinel ``"auto"``. The hot-applied switch works without
a model reload because ``mlx_whisper.transcribe`` reads ``language``
per-call from the encoder — only the menubar persists this value to
``~/.config/dictate-mac/config.json``; the CLI daemon subcommand
takes its language from ``--language`` and ignores the config file.
"""

from __future__ import annotations

import asyncio
import enum
import logging
import os
import queue
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Optional

import numpy as np

from dictate_mac.audio import SAMPLE_RATE, Recorder, trim_silence
from dictate_mac.config import (
    MODEL_KIND_API,
    MODEL_KIND_GIGAAM,
    MODEL_KIND_GIGAAM_V3_E2E_RNNT,
    MODEL_KIND_LOCAL,
    MODEL_KIND_PODLODKA_FP16,
    MODEL_KIND_PODLODKA_Q8,
    MODEL_KIND_TINYASR,
)
from dictate_mac.hotkey import (
    K_VK_ESCAPE,
    HotkeyEdge,
    HotkeyEvent,
    HotkeyWatcher,
)
from dictate_mac.logutils import LAST_RECORDING_WAV
from dictate_mac.transcriber import (
    DEFAULT_API_TIMEOUT,
    _audio_to_wav_bytes,
    ensure_warm_async,
    is_model_cached,
    transcribe as asr_transcribe,
)
from dictate_mac.phrases import PhraseTarget, Phrases
from dictate_mac.typer import FocusChanged, type_text as emit_text

logger = logging.getLogger("dictate_mac.state")

SOUND_END = "/System/Library/Sounds/Pop.aiff"


class State(str, enum.Enum):
    STARTING = "starting"
    DOWNLOADING_MODEL = "downloading"
    LOADING_MODEL = "loading"
    READY = "ready"
    RECORDING = "recording"
    TRANSCRIBING = "transcribing"
    TYPING = "typing"
    ERROR = "error"


@dataclass
class Settings:
    output_backend: str = "quartz"
    per_char_delay_ms: int = 8
    paste_restore_clipboard: bool = True
    language: str = "auto"
    model_kind: str = MODEL_KIND_LOCAL
    api_endpoint: str = ""
    api_key: str = ""
    api_model_id: str = ""
    api_timeout: float = DEFAULT_API_TIMEOUT
    start_sound: bool = True


@cache
def _start_sound_wav() -> bytes:
    """Generate a 140 ms, 330 Hz cue with a smooth attack and release."""
    frames = np.arange(round(0.140 * SAMPLE_RATE))
    envelope = np.sin(np.pi * frames / (len(frames) - 1)) ** 2
    pcm = 0.009 * envelope * np.sin(2 * np.pi * 330 * frames / SAMPLE_RATE)
    return _audio_to_wav_bytes(pcm, SAMPLE_RATE)


def _play(sound_path: str, *, stdin=None) -> None:
    """Best-effort system sound playback via afplay."""
    try:
        subprocess.Popen(
            ["afplay", sound_path],
            stdin=stdin,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except FileNotFoundError:
        logger.debug("afplay not available; skipping sound %s", sound_path)
    except Exception as exc:  # noqa: BLE001
        logger.debug("afplay %s failed: %s", sound_path, exc)


def _play_start_sound() -> None:
    # afplay needs seekable input. It inherits the open file descriptor and
    # can finish playback after the parent closes its anonymous temporary file.
    try:
        with tempfile.TemporaryFile() as cue:
            cue.write(_start_sound_wav())
            cue.seek(0)
            _play("/dev/stdin", stdin=cue)
    except OSError as exc:
        logger.debug("could not prepare start sound: %s", exc)


def _save_last_recording(audio: np.ndarray) -> None:
    """Overwrite ``LAST_RECORDING_WAV`` with the VAD-trimmed buffer that
    is about to be sent to the ASR backend (16 kHz mono 16-bit PCM).

    Written before transcription so the file survives an ASR failure —
    replaying it shows exactly what the model heard. Best-effort: a
    write failure is logged and never breaks the dictation flow.
    """
    try:
        LAST_RECORDING_WAV.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=LAST_RECORDING_WAV.parent, delete=False) as wav:
            try:
                wav.write(_audio_to_wav_bytes(audio, SAMPLE_RATE))
                wav.close()
                os.replace(wav.name, LAST_RECORDING_WAV)
            finally:
                Path(wav.name).unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("could not save last recording to %s: %s", LAST_RECORDING_WAV, exc)


def _brief_error_text(exc: Exception) -> str:
    """Shorten an ASR failure to a one-line marker for on-screen typing.

    ``_transcribe_api`` embeds the response body after the status
    ("ASR endpoint returned HTTP 503 '<body>'"); the body is noise at
    the cursor, so only the status line is kept. Any other message is
    truncated so the marker never floods the focused window.
    """
    text = str(exc)
    if text.startswith("ASR endpoint returned HTTP"):
        return text.split(" '", 1)[0]
    if len(text) > 120:
        text = text[:120] + "…"
    return text


class DictationMachine:
    """Top-level orchestrator. Owns the recorder, hotkey watcher, and state."""

    def __init__(
        self,
        settings: Settings | None = None,
        on_status: Callable[[State, str | None], None] | None = None,
        capture_target: Callable | None = None,
    ) -> None:
        self._on_status = on_status
        self._capture_target = capture_target
        self._target_future = None
        self._last_result = ""
        self._uninserted_result = ""
        self._settings = settings or Settings()
        self._live_phrases = capture_target is not None and self._settings.model_kind in (
            MODEL_KIND_LOCAL, MODEL_KIND_TINYASR,
        )
        self._phrases = None
        self._phrase_job = None
        self._focus_job = None
        # Published state, read by other threads (menu bar timer) under
        # a lock; written only from the asyncio pump via _publish_state.
        self._state_lock = threading.Lock()
        self._state_value: State = State.STARTING
        self._ready_since = 0.0

        self._recorder = Recorder()
        self._hotkey_queue: queue.Queue[HotkeyEvent] = queue.Queue(maxsize=32)
        self._watcher = HotkeyWatcher(self._hotkey_queue)

        # ``threading.Event`` rather than ``asyncio.Event`` so that
        # ``stop()`` can be called from any thread (main / menu / signal
        # handler) without coordinating with the worker's event loop.
        # The pump polls the flag every 10 ms.
        self._stopping = threading.Event()
        self._warmup_done = threading.Event()
        self._warmup_error: Optional[str] = None
        # True after a failed warmup attempt. The ERROR state is then
        # retryable: the hotkey watcher stays armed and a Right Option
        # press re-runs the warmup (first launch without network,
        # transient HF outage, …).
        self._warmup_failed = False
        # Set once the hotkey watcher thread has been started. Drives
        # the dead-tap detection in _pump_once (works in every state,
        # including the retryable ERROR state).
        self._watcher_started = False

    # -- public API -------------------------------------------------------

    @property
    def state(self) -> State:
        """Thread-safe snapshot of the current state.

        The menu bar timer polls this from the main thread every 0.5 s
        while the state machine mutates it from the asyncio loop.
        """
        with self._state_lock:
            return self._state_value

    @property
    def last_result(self) -> str:
        with self._state_lock:
            return self._last_result

    @property
    def uninserted_result(self) -> str:
        with self._state_lock:
            return self._uninserted_result.rstrip()

    @property
    def warmup_failed(self) -> bool:
        """True when the last warmup attempt failed and the machine is
        sitting in the retryable ERROR state (Right Option retries)."""
        return self._warmup_failed

    async def run(self) -> None:
        """Run the warmup → arm → pump loop until ``stop()`` is called."""
        await self._publish_state(State.STARTING, "[boot] starting")

        await self._warmup()
        # After warmup:
        #   * success → state is LOADING_MODEL / DOWNLOADING_MODEL
        #   * failure → state is ERROR, but RETRYABLE: the watcher is
        #     armed anyway and a Right Option press re-runs the warmup.

        try:
            self._watcher.start()
        except Exception as exc:  # noqa: BLE001
            logger.error("[hotkey] failed to start: %s", exc)
            await self._publish_state(
                State.ERROR,
                f"[hotkey] {exc} (grant Accessibility/Input Monitoring)",
                "Check hotkey permissions",
            )
        else:
            self._watcher_started = True
            if not self._warmup_failed:
                await self._publish_state(State.READY, "[hotkey] ready")
            logger.info(
                "[hint] if Right Option presses do nothing, grant both "
                "Accessibility AND Input Monitoring (macOS 14+) to "
                "com.local.dictate-mac.phrase-insertion in System Settings → "
                "Privacy & Security"
            )

        try:
            while not self._stopping.is_set():
                await self._pump_once()
        finally:
            if self._phrases is not None:
                self._phrase_hold.set()
                self._phrases = None
            self._watcher.stop()
            if self._recorder.is_recording:
                try:
                    self._recorder.stop()
                except Exception:  # noqa: BLE001
                    pass

    def stop(self) -> None:
        """Thread-safe stop request. Safe to call from any thread.

        Sets a ``threading.Event`` that the pump polls every 10 ms.
        """
        self._stopping.set()

    # -- warmup -----------------------------------------------------------

    async def _warmup(self) -> None:
        """Run ``ensure_warm_async`` and wait for it to finish.

        Bridges the cross-thread warmup callback into the asyncio loop
        via ``loop.call_soon_threadsafe`` so we can publish state
        transitions on the pump thread.

        In API mode there is no local model to load — the warmup
        thread is skipped entirely (no cache check, no download,
        no in-process import). The state machine still arms the
        hotkey and becomes ``READY`` so the menu bar can update.
        """
        loop = asyncio.get_running_loop()

        if self._settings.model_kind == MODEL_KIND_API:
            logger.info("[warmup] api mode — skipping local model load")
            await self._publish_state(
                State.READY,
                "[warmup] api mode, local model not loaded",
            )
            self._warmup_done.set()
            return

        kind = self._settings.model_kind
        if is_model_cached(kind):
            await self._publish_state(
                State.LOADING_MODEL, "[warmup] loading model from cache"
            )
        elif kind == MODEL_KIND_TINYASR:
            await self._publish_state(
                State.DOWNLOADING_MODEL,
                "[warmup] downloading TinyASR en-ru-uk (first run; ~34 MB)",
            )
        elif kind == MODEL_KIND_GIGAAM_V3_E2E_RNNT:
            await self._publish_state(
                State.DOWNLOADING_MODEL,
                "[warmup] downloading istupakov/gigaam-v3-onnx "
                "(first run; ~226 MB + VAD)",
            )
        elif kind == MODEL_KIND_GIGAAM:
            await self._publish_state(
                State.DOWNLOADING_MODEL,
                "[warmup] downloading ai-babai/gigaam-multilingual-mlx "
                "(first run; ~1.2 GB)",
            )
        elif kind == MODEL_KIND_PODLODKA_FP16:
            await self._publish_state(
                State.DOWNLOADING_MODEL,
                "[warmup] downloading Whisper Podlodka fp16 "
                "(first run; ~1.6 GB)",
            )
        elif kind == MODEL_KIND_PODLODKA_Q8:
            await self._publish_state(
                State.DOWNLOADING_MODEL,
                "[warmup] downloading Whisper Podlodka q8 "
                "(first run; ~0.9 GB)",
            )
        else:
            await self._publish_state(
                State.DOWNLOADING_MODEL,
                "[warmup] downloading mlx-community/whisper-large-v3-turbo "
                "(first run; ~1.5 GB)",
            )

        def _on_phase(phase: str, detail: str) -> None:
            loop.call_soon_threadsafe(self._handle_warmup_phase, phase, detail)

        # Idempotent — a second call while a warmup is in flight is a
        # no-op and returns the existing thread.
        ensure_warm_async(on_phase=_on_phase, model_kind=kind)

        # Poll the cross-thread completion flag instead of awaiting an
        # asyncio.Event set from the other thread — the latter requires
        # call_soon_threadsafe as well, and the loop latency (1 ms) is
        # the same as a 50 ms poll.
        while not self._warmup_done.is_set() and not self._stopping.is_set():
            await asyncio.sleep(0.05)

        if self._warmup_error is not None:
            self._warmup_failed = True
            await self._publish_state(
                State.ERROR,
                f"[warmup] failed: {self._warmup_error} — press Right "
                "Option to retry (see logs)",
                "Retry with Right Option",
            )

    def _handle_warmup_phase(self, phase: str, detail: str) -> None:
        """Invoked on the asyncio loop for every warmup phase transition.

        Phase strings (from ``transcriber``):

        * ``"downloading"`` — first run, HF download in progress.
        * ``"loading"`` — mlx-whisper weights being read into RAM.
        * ``"ready"`` — both models resident in RAM.
        * ``"error"`` — the warmup thread swallowed an exception.
        """
        if phase == "downloading":
            asyncio.create_task(
                self._publish_state(
                    State.DOWNLOADING_MODEL,
                    f"[warmup] downloading {detail or 'model'} …",
                )
            )
        elif phase == "loading":
            asyncio.create_task(
                self._publish_state(
                    State.LOADING_MODEL,
                    "[warmup] loading model into RAM …",
                )
            )
        elif phase == "ready":
            self._warmup_done.set()
        elif phase == "error":
            self._warmup_error = detail or "unknown error"
            self._warmup_done.set()
        else:  # pragma: no cover — defensive
            logger.warning("unknown warmup phase: %r", phase)

    async def _retry_warmup(self) -> None:
        """Re-run the warmup after a previous failure.

        Triggered by a Right Option press while the machine sits in the
        retryable ERROR state (warmup failed, watcher still armed).
        ``ensure_warm_async`` starts a fresh background thread because
        the previous one exited with the failure.
        """
        assert self.state == State.ERROR and self._warmup_failed
        logger.info("[warmup] retry requested via Right Option")
        self._warmup_failed = False
        self._warmup_error = None
        self._warmup_done.clear()
        await self._warmup()
        if not self._warmup_failed and not self._stopping.is_set():
            await self._publish_state(State.READY, "[hotkey] ready")

    # -- state machine ----------------------------------------------------

    async def _pump_once(self) -> None:
        # Drain hotkey queue (non-blocking) into a local buffer.
        events: list[HotkeyEvent] = []
        while True:
            try:
                ev = self._hotkey_queue.get_nowait()
            except queue.Empty:
                break
            events.append(ev)

        # Sentinel events from the watcher when permission failed.
        # Checked BEFORE the dead-tap detection below so the user gets
        # the actionable "grant Accessibility / Input Monitoring"
        # message instead of a generic "tap thread is gone".
        if any(ev.flags == -1 for ev in events):
            logger.error(
                "[hotkey] permission denied — grant Accessibility / "
                "Input Monitoring to com.local.dictate-mac.phrase-insertion in System Settings"
            )
            await self._publish_state(
                State.ERROR,
                "[hotkey] permission denied (see System Settings → "
                "Privacy & Security → Accessibility / Input Monitoring)",
                "Check hotkey permissions",
            )
            self.stop()
            return

        # If the tap thread died (callback crash, CFRunLoop exited
        # unexpectedly) after being started, surface the failure and
        # exit instead of silently waiting for events that will never
        # arrive.
        if self._watcher_started and not self._watcher.is_alive():
            logger.error(
                "[hotkey] tap thread is gone — daemon cannot receive "
                "Right Option presses anymore, exiting"
            )
            await self._publish_state(State.ERROR, "[hotkey] stopped", "Hotkey unavailable")
            self.stop()
            return

        # We react only to key-down events. Esc is a dedicated cancel
        # key, meaningful only while RECORDING.
        presses = [ev for ev in events if ev.edge == HotkeyEdge.PRESS]
        option_presses = [ev for ev in presses if ev.keycode != K_VK_ESCAPE]
        escape_presses = [ev for ev in presses if ev.keycode == K_VK_ESCAPE]

        if self.state == State.READY and any(
            ev.captured_at >= self._ready_since for ev in option_presses
        ):
            await self._start_recording()
        elif (
            self.state == State.ERROR
            and self._warmup_failed
            and option_presses
        ):
            await self._retry_warmup()
        elif self.state == State.RECORDING and escape_presses:
            await self._cancel_recording()
        elif self.state == State.RECORDING and option_presses:
            await self._stop_and_process()

        if self.state == State.RECORDING and self._phrases is not None:
            self._phrases.feed(self._recorder.captured_blocks(self._phrases.cursor, 64))
            self._schedule_phrase()
            self._check_phrase_focus()
        # Light sleep so we don't spin when no events arrive.
        await asyncio.sleep(0.01)

    async def _start_recording(self) -> None:
        if self._live_phrases:
            self._phrases = Phrases()
            self._phrase_hold = threading.Event()
            if self._settings.output_backend == "osascript":
                self._phrase_hold.set()
            self._phrase_error = False
            self._sending_phrase = False
            self._focus_checked_at = 0.0
            self._hold_shown = False
        with self._state_lock:
            self._last_result = ""
            self._uninserted_result = ""
        if self._capture_target is not None:
            # Resolve AX identity concurrently with opening the microphone. A
            # slow or unresponsive editor must not truncate the first words.
            self._target_future = asyncio.get_running_loop().run_in_executor(
                None, self._capture_at_start, time.monotonic()
            )
        try:
            self._recorder.start()
        except Exception as exc:  # noqa: BLE001
            self._phrases = None
            logger.error("[rec] start failed: %s", exc)
            await self._publish_state(State.READY, "[idle] ready", "Recording failed")
            return
        await self._publish_state(State.RECORDING, "[rec] recording started")
        if self._settings.start_sound:
            _play_start_sound()

    async def _cancel_recording(self) -> None:
        assert self.state == State.RECORDING
        if self._phrases is not None:
            self._phrase_hold.set()
            # Let a keystroke already being posted account for its sent prefix.
            if self._sending_phrase:
                await self._phrase_job
            self._phrases = None
        try:
            self._recorder.stop()
        except Exception as exc:  # noqa: BLE001
            logger.error("[rec] stop failed during cancel: %s", exc)
            await self._publish_state(State.READY, "[idle] ready", "Recording failed")
            return
        threading.Thread(target=_play, args=(SOUND_END,), daemon=True).start()
        logger.info("[rec] cancelled via Esc")
        status = "Cancelled • Copy in menu" if self.uninserted_result else "Cancelled"
        await self._publish_state(State.READY, "[idle] ready", status)

    async def _stop_and_process(self) -> None:
        assert self.state == State.RECORDING
        if self._phrases is not None:
            await self._finish_phrases()
            return
        try:
            audio = self._recorder.stop()
        except Exception as exc:  # noqa: BLE001
            logger.error("[rec] stop failed: %s", exc)
            await self._publish_state(State.READY, "[idle] ready", "Recording failed")
            return

        # Play the completion sound IMMEDIATELY so the user gets
        # instant feedback that the second Option press was registered,
        # before the 1-3 s VAD + ASR + typing pipeline runs.
        threading.Thread(target=_play, args=(SOUND_END,), daemon=True).start()

        await self._publish_state(State.TRANSCRIBING, "[vad] trimming silence …", "Checking for speech…")
        try:
            trimmed = trim_silence(audio)
        except Exception:
            logger.exception("[vad] could not process recording")
            await self._publish_state(State.READY, "[idle] ready", "Audio processing failed")
            return
        if trimmed.size == 0:
            logger.info("[vad] no speech — typing nothing")
            await self._publish_state(State.READY, "[idle] ready", "No speech detected")
            return

        _save_last_recording(trimmed)

        await self._publish_state(State.TRANSCRIBING, "[asr] transcribing …")
        t0 = time.perf_counter()
        try:
            if self._settings.model_kind == MODEL_KIND_API:
                text = await asyncio.to_thread(
                    asr_transcribe,
                    trimmed,
                    self._settings.language,
                    model_kind=MODEL_KIND_API,
                    api_endpoint=self._settings.api_endpoint,
                    api_key=self._settings.api_key,
                    api_model_id=self._settings.api_model_id,
                    api_timeout=self._settings.api_timeout,
                )
            else:
                text = await asyncio.to_thread(
                    asr_transcribe,
                    trimmed,
                    self._settings.language,
                    model_kind=self._settings.model_kind,
                )
        except RuntimeError as exc:
            dt = time.perf_counter() - t0
            backend = self._settings.model_kind
            logger.warning(
                "[asr] %s back-end failed after %.2fs: %s — typing error marker",
                backend,
                dt,
                exc,
            )
            marker = f"[dictate: {_brief_error_text(exc)}] "
            await self._publish_state(State.TYPING, "[type] error marker …", "Sending error message…")
            try:
                await self._emit(marker)
            except Exception as type_exc:  # noqa: BLE001
                logger.error("[type] error marker failed: %s", type_exc)
            await self._publish_state(State.READY, "[idle] ready", "Recognition failed")
            return
        except Exception:
            logger.exception("[asr] recognition failed")
            await self._publish_state(State.READY, "[idle] ready", "Recognition failed")
            return
        dt = time.perf_counter() - t0
        if not text:
            logger.info("[asr] empty result — typing nothing (took %.2fs)", dt)
            await self._publish_state(State.READY, "[idle] ready", "No text recognized")
            return

        # Append a trailing space so the next dictation doesn't get
        # glued to this one. Whisper emits punctuation but no trailing
        # whitespace; editors don't auto-insert a separator either.
        with self._state_lock:
            self._last_result = text
        text_with_sep = text + " "

        await self._publish_state(State.TYPING, f"[type] {len(text)} chars + sep …")
        try:
            await self._emit(text_with_sep)
        except FocusChanged:
            await self._publish_state(State.READY, "[idle] output held", "Use menu → Copy last result")
            return
        except Exception:
            logger.exception("[type] insertion failed")
            message = "Insertion failed — copy in menu" if self._capture_target else "Insertion failed"
            await self._publish_state(State.READY, "[idle] ready", message)
            return
        await self._publish_state(State.READY, "[idle] ready", "Done")

    def _schedule_phrase(self):
        if self._phrases.pending and (self._phrase_job is None or self._phrase_job.done()):
            self._phrase_job = asyncio.create_task(self._process_phrase(
                self._phrases, self._phrases.pending.popleft(), self._target_future, self._phrase_hold,
            ))

    def _check_phrase_focus(self):
        now = time.monotonic()
        if self._phrase_hold.is_set():
            if not self._hold_shown:
                self._hold_shown = True
                if self._on_status:
                    self._on_status(State.RECORDING, "Recording • Copy in menu")
        elif (now - self._focus_checked_at >= 0.1
              and self._target_future.done()
              and (self._focus_job is None or self._focus_job.done())):
            self._focus_checked_at = now
            target = PhraseTarget(self._target_future.result(), self._phrase_hold)
            self._focus_job = asyncio.create_task(self._observe_focus(target))

    async def _observe_focus(self, target):
        try:
            await asyncio.to_thread(target.is_current)
        except Exception:
            target.held.set()
            logger.warning("could not verify dictation recipient", exc_info=True)

    async def _process_phrase(self, session, blocks, target_future, hold):
        try:
            text = (await asyncio.to_thread(
                asr_transcribe, np.concatenate(blocks), self._settings.language,
                model_kind=self._settings.model_kind,
            )).strip()
        except Exception:
            if session is self._phrases:
                self._phrase_error = True
                hold.set()
                logger.exception("could not recognize dictation phrase")
            return
        if not text or session is not self._phrases:
            return
        payload = text + " "
        sent = 0
        if not hold.is_set():
            target = PhraseTarget(await target_future, hold)
            if session is not self._phrases:
                return
            self._sending_phrase = True
            try:
                await asyncio.to_thread(
                    emit_text, payload, self._settings.output_backend,
                    self._settings.per_char_delay_ms, self._settings.paste_restore_clipboard,
                    target=target,
                )
                sent = len(payload)
            except FocusChanged as exc:
                sent = exc.sent_chars
                hold.set()
            except Exception:
                hold.set()
                logger.exception("could not insert dictation phrase")
            finally:
                self._sending_phrase = False
        if session is not self._phrases:
            return
        with self._state_lock:
            self._last_result = f"{self._last_result} {text}".lstrip()
            self._uninserted_result += payload[sent:]

    async def _finish_phrases(self):
        try:
            blocks = self._recorder.stop_blocks()
        except Exception:
            self._phrase_hold.set()
            self._phrases = None
            logger.exception("could not stop phrase recording")
            await self._publish_state(State.READY, "[idle] ready", "Recording failed")
            return
        threading.Thread(target=_play, args=(SOUND_END,), daemon=True).start()
        self._phrases.feed(blocks[self._phrases.cursor:])
        self._phrases.finish()
        await self._publish_state(State.TRANSCRIBING, "[asr] finishing dictation …")
        while self._phrases.pending or (self._phrase_job and not self._phrase_job.done()):
            self._schedule_phrase()
            await self._phrase_job
        if blocks and (self.last_result or self._phrase_error):
            await asyncio.to_thread(self._save_phrase_recording, blocks)
        self._phrases = None
        if self._phrase_error:
            status = "Recognition failed • Check last recording"
        elif self.uninserted_result:
            status = "Use menu → Copy uninserted text"
        else:
            status = "Done" if self.last_result else "No text recognized"
        await self._publish_state(State.READY, "[idle] ready", status)

    @staticmethod
    def _save_phrase_recording(blocks):
        _save_last_recording(np.concatenate(blocks))

    def _capture_at_start(self, requested_at):
        # A saturated executor could start the query in an unrelated window.
        if time.monotonic() - requested_at > 0.1:
            return None
        try:
            return self._capture_target()
        except Exception:
            logger.warning("could not identify input field", exc_info=True)
            return None

    async def _emit(self, text: str) -> None:
        guarded = {}
        if self._capture_target is not None:
            target = await self._target_future if self._target_future is not None else None
            if target is None:
                raise FocusChanged
            guarded["target"] = target
        await asyncio.to_thread(
            emit_text, text, self._settings.output_backend,
            self._settings.per_char_delay_ms, self._settings.paste_restore_clipboard, **guarded,
        )

    async def _publish_state(
        self, new_state: State, message: str, status: str | None = None
    ) -> None:
        """Set the published state and log the transition."""
        with self._state_lock:
            if new_state == State.READY:
                self._ready_since = time.monotonic()
            self._state_value = new_state
        logger.info(message)
        if self._on_status is not None:
            self._on_status(new_state, status)
