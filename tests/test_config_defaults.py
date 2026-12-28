import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from dictate_mac import config


class AppConfigDefaultsTest(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.path = Path(directory) / "config.json"
        self.enterContext(patch.object(config, "config_path", return_value=self.path))

    def test_first_run_saves_tinyasr_and_selects_supported_language(self):
        for locale, expected in (("en", "en"), ("uk", "uk"), ("de", "ru"), ("auto", "ru")):
            with self.subTest(locale=locale):
                self.path.unlink(missing_ok=True)
                with patch.object(config, "resolve_initial_language", return_value=locale):
                    loaded = config.load()
                self.assertEqual(loaded.model_kind, config.MODEL_KIND_TINYASR)
                self.assertEqual(loaded.language, expected)
                persisted = json.loads(self.path.read_text())
                self.assertEqual(persisted["model_kind"], config.MODEL_KIND_TINYASR)
                self.assertEqual(persisted["language"], expected)

    def test_saved_other_backend_is_preserved(self):
        saved = config.PersistedSettings(language="de", model_kind=config.MODEL_KIND_PODLODKA_Q8)
        config.save(saved)
        with patch.object(config, "resolve_initial_language", return_value="ru"):
            self.assertEqual(config.load(), saved)

    def test_legacy_config_without_model_keeps_whisper(self):
        self.path.write_text('{"_v": 1, "language": "en"}')
        loaded = config.load()
        self.assertEqual(loaded.model_kind, config.MODEL_KIND_LOCAL)
        self.assertEqual(loaded.language, "en")
