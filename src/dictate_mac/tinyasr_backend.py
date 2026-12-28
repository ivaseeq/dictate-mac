"""Local TinyASR inference over pipes to the bundled Rust helper."""

from __future__ import annotations

import atexit
import gzip
import logging
from math import ceil
import os
from pathlib import Path
import select
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
from time import monotonic
import zlib

import numpy as np

from dictate_mac.audio import SAMPLE_RATE
from dictate_mac.config import tinyasr_language
from dictate_mac.model_cache import record_cache_ref

logger = logging.getLogger(__name__)

REPO = "TelegramMessenger/TinyASR"
REVISION = "7a22af6ecb5b28aab96afb92be6b528b079a4d7d"
FILES = ("en-ru-uk.tzf.gz", "silero_vad.onnx.gz")
STARTUP_TIMEOUT = 15.0
REQUEST_TIMEOUT = 15.0
_GZIP_ERRORS = (gzip.BadGzipFile, EOFError, zlib.error)

_lock = threading.Lock()
_process: subprocess.Popen[bytes] | None = None


def _model_path(
    name: str, *, local_files_only: bool = False, force_download: bool = False
) -> str:
    from huggingface_hub import hf_hub_download

    cached = hf_hub_download(
        REPO,
        f"models/{name}",
        revision=REVISION,
        local_files_only=local_files_only,
        force_download=force_download,
    )
    record_cache_ref(Path(cached).parents[1])
    return cached


def model_paths(*, local_files_only: bool = False) -> tuple[str, ...]:
    return tuple(_model_path(name, local_files_only=local_files_only) for name in FILES)


def _unpack(source_path: str, target: Path) -> None:
    with gzip.open(source_path, "rb") as source, target.open("wb") as dest:
        shutil.copyfileobj(source, dest)
        if dest.tell() == 0:
            raise gzip.BadGzipFile("empty model file")


def _unpack_model(name: str, compressed: str, target: Path) -> None:
    from huggingface_hub.constants import HF_HUB_OFFLINE

    try:
        _unpack(compressed, target)
    except _GZIP_ERRORS as exc:
        if HF_HUB_OFFLINE:
            raise RuntimeError(
                f"TinyASR model file {name} is damaged. Go online to download it again."
            ) from exc
        logger.warning("TinyASR model file %s is damaged; downloading it again", name)
        replacement = _model_path(name, force_download=True)
        try:
            _unpack(replacement, target)
        except _GZIP_ERRORS as retry_error:
            raise RuntimeError(f"TinyASR model file {name} is still damaged") from retry_error


def is_cached() -> bool:
    try:
        model_paths(local_files_only=True)
    except Exception:
        logger.debug("TinyASR cache lookup failed", exc_info=True)
        return False
    return True


def _runner_path() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).with_name("tinyasr-runner")
    return Path(__file__).resolve().parents[2] / "build/tinyasr/release/tinyasr-runner"


def _close(process: subprocess.Popen[bytes], *, failed: bool = False) -> None:
    try:
        if failed:
            process.kill()
        if process.stdin:
            process.stdin.close()
        try:
            process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            process.kill()
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                logger.warning("TinyASR helper did not exit after SIGKILL")
    finally:
        if process.stdout:
            process.stdout.close()


@atexit.register
def _shutdown() -> None:
    if _process is not None:
        _close(_process)


def _wait_for_pipe(fd: int, event: int, deadline: float, action: str) -> None:
    remaining = deadline - monotonic()
    if remaining > 0:
        poller = select.poll()
        poller.register(fd, event)
        if poller.poll(ceil(remaining * 1000)):
            return
    raise RuntimeError(f"TinyASR helper timed out {action}")


def _write_request(fd: int, data: memoryview, deadline: float) -> None:
    while data:
        _wait_for_pipe(fd, select.POLLOUT, deadline, "sending audio")
        try:
            written = os.write(fd, data)
        except BlockingIOError:
            continue
        data = data[written:]


def _read_response(fd: int, deadline: float, action: str) -> bytes:
    response = bytearray()
    while not response.endswith(b"\n"):
        _wait_for_pipe(fd, select.POLLIN, deadline, action)
        try:
            chunk = os.read(fd, 65536)
        except BlockingIOError:
            continue
        if not chunk:
            raise RuntimeError("TinyASR helper closed its output")
        response.extend(chunk)
    if response.startswith(b"ERROR "):
        raise RuntimeError(response[6:].decode("utf-8", errors="replace").strip())
    return bytes(response)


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
            _unpack_model(name, compressed, target)
            model_files.append(target)

        process = subprocess.Popen(
            [runner, *model_files],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            bufsize=0,
        )
        assert process.stdin is not None and process.stdout is not None
        try:
            os.set_blocking(process.stdin.fileno(), False)
            os.set_blocking(process.stdout.fileno(), False)
            ready = _read_response(
                process.stdout.fileno(), monotonic() + STARTUP_TIMEOUT, "starting"
            )
            if ready != b"READY 1\n":
                raise RuntimeError("Invalid TinyASR helper handshake")
        except (OSError, RuntimeError):
            _close(process, failed=True)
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
        assert process.stdin is not None and process.stdout is not None
        deadline = monotonic() + REQUEST_TIMEOUT + pcm.size / SAMPLE_RATE
        try:
            fd = process.stdin.fileno()
            _write_request(fd, memoryview(request), deadline)
            _write_request(fd, memoryview(pcm).cast("B"), deadline)
            response = _read_response(process.stdout.fileno(), deadline, "recognizing audio")
            if not response.startswith(b"OK "):
                raise RuntimeError("Invalid TinyASR helper response")
            return response[3:].decode("utf-8").strip()
        except (OSError, RuntimeError, UnicodeError):
            _process = None
            _close(process, failed=True)
            raise
