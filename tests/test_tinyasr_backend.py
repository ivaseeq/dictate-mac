import gzip
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from dictate_mac import tinyasr_backend as backend


class PipeTest(unittest.TestCase):
    def setUp(self):
        self.processes = []
        self.addCleanup(self.close_processes)
        self.enterContext(patch.object(backend, "_process", None))
        self.enterContext(patch.object(backend, "_runner_path", return_value=Path(sys.executable)))
        self.enterContext(patch.object(backend, "model_paths", return_value=backend.FILES))
        self.enterContext(patch.object(backend, "_unpack_model"))
        self.enterContext(patch.object(backend, "STARTUP_TIMEOUT", 0.5))
        self.enterContext(patch.object(backend, "REQUEST_TIMEOUT", 0.25))
        self.enterContext(patch.object(backend, "SAMPLE_RATE", 100_000_000))

    def close_processes(self):
        for process in self.processes:
            backend._close(process, failed=True)

    def check_helper_restart(self, stalled_script, samples, error):
        popen = subprocess.Popen
        ready = "print('READY 1', flush=True)\n"
        working_script = ready + """
import struct
import sys
header = sys.stdin.buffer.read(6)
_, samples = struct.unpack('<2sI', header)
if len(sys.stdin.buffer.read(samples * 4)) == samples * 4:
    print('OK works', flush=True)
sys.stdin.buffer.read()
"""
        scripts = iter([stalled_script, working_script])

        def start(_args, **kwargs):
            process = popen([sys.executable, "-c", next(scripts)], **kwargs)
            self.processes.append(process)
            return process

        pcm = np.zeros(samples, dtype=np.float32)
        with patch.object(backend.subprocess, "Popen", side_effect=start):
            with self.assertRaisesRegex(RuntimeError, error):
                backend.transcribe(pcm, "ru")
            self.assertIsNotNone(self.processes[0].returncode)
            self.assertIsNone(backend._process)
            self.assertEqual(backend.transcribe(pcm, "ru"), "works")
        self.assertEqual(len(self.processes), 2)

    def test_startup_timeout(self):
        self.check_helper_restart("import time; time.sleep(30)", 16, "timed out starting")

    def test_write_timeout(self):
        self.check_helper_restart(
            "print('READY 1', flush=True); import time; time.sleep(30)",
            1_000_000,
            "timed out sending audio",
        )

    def test_response_timeout(self):
        self.check_helper_restart(
            "print('READY 1', flush=True); import time; time.sleep(30)",
            16,
            "timed out recognizing audio",
        )


class ModelCacheTest(unittest.TestCase):
    def test_repairs_only_the_bad_pinned_file_and_records_ref(self):
        with TemporaryDirectory() as tmp:
            repo = Path(tmp)
            cached = repo / "snapshots" / backend.REVISION / "models" / backend.FILES[0]
            cached.parent.mkdir(parents=True)
            cached.write_bytes(b"")
            target = repo / "unpacked.tzf"

            def download(repo_id, filename, *, revision, local_files_only, force_download):
                self.assertEqual(repo_id, backend.REPO)
                self.assertEqual(filename, "models/" + backend.FILES[0])
                self.assertEqual(revision, backend.REVISION)
                self.assertFalse(local_files_only)
                self.assertTrue(force_download)
                cached.write_bytes(gzip.compress(b"model data"))
                return str(cached)

            with (
                patch("huggingface_hub.constants.HF_HUB_OFFLINE", False),
                patch("huggingface_hub.hf_hub_download", side_effect=download) as remote,
            ):
                backend._unpack_model(backend.FILES[0], str(cached), target)
            remote.assert_called_once()
            self.assertEqual(target.read_bytes(), b"model data")
            self.assertEqual((repo / "refs/dictate-mac").read_text(), backend.REVISION)

    def test_cache_lookup_errors_are_reported_as_unavailable(self):
        with patch("huggingface_hub.hf_hub_download", side_effect=PermissionError):
            self.assertFalse(backend.is_cached())

    def test_cache_hit_records_ref_for_offline_use(self):
        with TemporaryDirectory() as tmp:
            repo = Path(tmp)
            models = repo / "snapshots" / backend.REVISION / "models"
            models.mkdir(parents=True)
            for name in backend.FILES:
                (models / name).write_bytes(gzip.compress(b"cached model"))

            def lookup(_repo, filename, *, revision, local_files_only, force_download):
                self.assertEqual(revision, backend.REVISION)
                self.assertTrue(local_files_only)
                self.assertFalse(force_download)
                return str(models / Path(filename).name)

            with patch("huggingface_hub.hf_hub_download", side_effect=lookup):
                self.assertTrue(backend.is_cached())
            self.assertEqual((repo / "refs/dictate-mac").read_text(), backend.REVISION)

    def test_damaged_offline_file_reports_how_to_recover(self):
        with TemporaryDirectory() as tmp:
            cached = Path(tmp) / "broken.gz"
            cached.write_bytes(b"not gzip data")
            with (
                patch("huggingface_hub.constants.HF_HUB_OFFLINE", True),
                patch("huggingface_hub.hf_hub_download") as remote,
            ):
                with self.assertRaisesRegex(RuntimeError, "Go online"):
                    backend._unpack_model(backend.FILES[0], str(cached), Path(tmp) / "model")
            remote.assert_not_called()
