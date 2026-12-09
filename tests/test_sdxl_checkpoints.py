from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app/classic"))
import sdxl_checkpoints as checkpoints


class CheckpointTests(unittest.TestCase):
    def test_select_refresh_restore_and_handle_removed_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stock, custom = "base.safetensors", "Juggernaut XL v8.safetensors"
            config = SimpleNamespace(default_base_model_name=stock, paths_checkpoints=[tmp],
                                     model_filenames=[stock, custom, custom, "inpaint.fooocus.patch"])
            (root / custom).touch()
            with patch.object(checkpoints, "PREFERENCE", root/"runtime"/"selection.json"):
                self.assertEqual(checkpoints.choices(config), [stock, custom])
                self.assertEqual(checkpoints.selected(config), stock)
                checkpoints.remember(config, custom)
                self.assertEqual(checkpoints.selected(config), custom)
                self.assertEqual(checkpoints.selected(config, stock), stock)
                self.assertTrue(checkpoints.available(config, custom))
                (root / custom).unlink()
                self.assertFalse(checkpoints.available(config, custom))
                config.model_filenames = [stock]
                self.assertEqual(checkpoints.selected(config, custom), stock)
                config.model_filenames = []
                self.assertIsNone(checkpoints.selected(config))
