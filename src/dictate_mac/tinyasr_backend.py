"""Local TinyASR inference over pipes to the bundled Rust helper."""

from __future__ import annotations

import atexit
import gzip
import logging
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading

import numpy as np

from dictate_mac.config import tinyasr_language

logger = logging.getLogger(__name__)

REPO = "TelegramMessenger/TinyASR"
REVISION = "7a22af6ecb5b28aab96afb92be6b528b079a4d7d"
FILES = ("en-ru-uk.tzf.gz", "silero_vad.onnx.gz")

_lock = threading.Lock()
_process: subprocess.Popen[bytes] | None = None


def model_paths(*, local_files_only: bool = False) -> tuple[str, ...]:
    from huggingface_hub import hf_hub_download

    return tuple(
        hf_hub_download(
            REPO,
            f"models/{name}",
            revision=REVISION,
            local_files_only=local_files_only,
        )
        for name in FILES
    )


def is_cached() -> bool:
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        model_paths(local_files_only=True)
    except LocalEntryNotFoundError:
        return False
    return True


def _runner_path() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).with_name("tinyasr-runner")
    return Path(__file__).resolve().parents[2] / "build/tinyasr/release/tinyasr-runner"


def _close(process: subprocess.Popen[bytes]) -> None:
    try:
        if process.stdin:
            try:
                process.stdin.close()
            except OSError:
                pass
        try:
            process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    finally:
        if process.stdout:
            process.stdout.close()


@atexit.register
def _shutdown() -> None:
    if _process is not None:
        _close(_process)


def _read_response(process: subprocess.Popen[bytes]) -> bytes:
    assert process.stdout is not None
    response = process.stdout.readline()
    if not response:
        raise RuntimeError("TinyASR helper closed its output")
    if response.startswith(b"ERROR "):
        raise RuntimeError(response[6:].decode("utf-8", errors="replace").strip())
    return response


def _load() -> subprocess.Popen[bytes]:
    global _process
    if _process is not None:
        if _process.poll() is None:
            return _process
        _close(_process)
        _process = None

    runner = _runner_path()
    if not runner.is_file():
        raise RuntimeError("TinyASR helper missing. Run scripts/build-tinyasr.sh")

    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        paths = model_paths(local_files_only=True)
    except LocalEntryNotFoundError:
        paths = model_paths()

    with TemporaryDirectory(prefix="dictate-tinyasr-") as temporary:
        model_files = []
        for name, compressed in zip(FILES, paths):
            target = Path(temporary) / name.removesuffix(".gz")
            with gzip.open(compressed, "rb") as source, target.open("wb") as dest:
                shutil.copyfileobj(source, dest)
            model_files.append(target)

        process = subprocess.Popen(
            [runner, *model_files], stdin=subprocess.PIPE, stdout=subprocess.PIPE
        )
        try:
            if _read_response(process) != b"READY 1\n":
                raise RuntimeError("Invalid TinyASR helper handshake")
        except (OSError, RuntimeError):
            _close(process)
            raise

    _process = process
    logger.info("TinyASR en-ru-uk loaded")
    return process


def warm() -> None:
    with _lock:
        _load()


def transcribe(audio: np.ndarray, language: str) -> str:
    if audio is None or audio.size == 0:
        return ""
    pcm = np.ascontiguousarray(audio, dtype="<f4")
    request = struct.pack("<2sI", tinyasr_language(language).encode("ascii"), pcm.size)

    global _process
    with _lock:
        process = _load()
        assert process.stdin is not None
        try:
            process.stdin.write(request)
            process.stdin.write(memoryview(pcm).cast("B"))
            process.stdin.flush()
            response = _read_response(process)
            if not response.startswith(b"OK "):
                raise RuntimeError("Invalid TinyASR helper response")
            return response[3:].decode("utf-8").strip()
        except (OSError, RuntimeError, UnicodeError):
            _process = None
            _close(process)
            raise
