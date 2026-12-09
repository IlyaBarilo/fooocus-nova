import csv
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app/classic"))
import diagnostics


class DiagnosticsTests(unittest.TestCase):
    def test_clear_discards_active_record_and_keeps_recording_preference(self):
        task = SimpleNamespace(generator="FLUX.2 Klein 4B", results=[], last_stop=False)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.multiple(diagnostics, ROOT=root, LOGS=root / "logs", PREFERENCE=root / "setting.json"), \
                    patch("diagnostics.subprocess.check_output", return_value="0, Example, 123, 16384, 384"):
                diagnostics.set_enabled(True)
                previous = diagnostics.record(task)
                previous.finish(task, None)
                active = diagnostics.record(task)
                extra = diagnostics.LOGS / "manual-note.txt"
                extra.write_text("untouched", encoding="utf-8")

                diagnostics.clear_logs()
                active.finish(task, None)
                self.assertTrue(diagnostics.enabled())
                self.assertEqual(list(diagnostics.LOGS.iterdir()), [extra])
                self.assertEqual(diagnostics.export_logs()[0], "Записанных операций пока нет.")

                new = diagnostics.record(task)
                new.finish(task, None)
                self.assertEqual(list(diagnostics.LOGS.glob("*/operation.json")), [new.folder / "operation.json"])
                diagnostics.set_enabled(False)
                diagnostics.clear_logs()
                self.assertIsNone(diagnostics.record(task))

    def test_preference_and_portable_export_without_gpu(self):
        task = SimpleNamespace(generator="FLUX.2 Klein 4B", results=[], last_stop=False)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.multiple(diagnostics, ROOT=root, LOGS=root/"logs", PREFERENCE=root/"setting.json"):
                diagnostics.set_enabled(False)
                self.assertIsNone(diagnostics.record(task))
                diagnostics.set_enabled(True)
                with patch("diagnostics.subprocess.check_output", return_value="0, Example, 123, 16384, 384"):
                    recording = diagnostics.record(task)
                    recording.finish(task, "example error")
                summary, bundle = diagnostics.export_logs()
                self.assertIn("384 МБ", summary)
                with ZipFile(bundle) as archive:
                    row = json.loads(archive.read(next(n for n in archive.namelist() if n.endswith("operation.json"))))
                    self.assertEqual(row["error"], "example error")
                    self.assertEqual(row["status"], "error")
                    memory = archive.read(next(n for n in archive.namelist() if n.endswith("memory.csv")))
                    self.assertEqual(list(csv.DictReader(memory.decode().splitlines()))[0]["total_vram_mib"], "16384")
