import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from app.classic import output_history as history


class OutputHistoryTests(unittest.TestCase):
    def test_existing_image_can_be_edited_and_linked_after_restart(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            day = root / "2026-12-05"
            day.mkdir()
            parent = day / "one.jpg"
            child = day / "two.png"
            Image.new("RGB", (37, 19), "red").save(parent)
            Image.new("RGB", (37, 19), "blue").save(child)
            parent_bytes = parent.read_bytes()
            key = parent.relative_to(root).as_posix()
            image = history.load_for_brush(root, key)
            self.assertEqual(image.size, (37, 19))
            self.assertEqual(history.matching_parent(root, key, np.array(image)), key)
            self.assertIsNone(history.matching_parent(root, key, np.zeros((19, 37, 3), dtype=np.uint8)))
            history.record_parent(root, child, key)
            metadata = json.loads(child.with_suffix(".png.history.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata, {"parent": key, "operation": "sdxl-inpaint"})
            self.assertEqual(parent.read_bytes(), parent_bytes)
            self.assertEqual(history.list_images(root), ["2026-12-05/two.png", key])

    def test_unknown_files_and_paths_outside_history(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for key in ("../outside.png", "2026-12-05/../outside.png", "2026-12-05/log.html", None):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    history.image_path(root, key)
            self.assertEqual(history.list_images(root / "absent"), [])

    def test_legacy_removal_is_hidden_and_later_edits_remain_visible(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            day = root / '2026-12-05'
            day.mkdir()
            for name in ('source.png', 'removed.png', 'upscaled.png'):
                Image.new('RGB', (37, 19)).save(day / name)
            original = '2026-12-05/source.png'
            removed = '2026-12-05/removed.png'
            upscaled = '2026-12-05/upscaled.png'
            history.record_parent(root, root / removed, original, 'remove-object')
            history.record_parent(root, root / upscaled, removed, 'upscale')
            self.assertEqual(history.list_images(root), [upscaled, original])
            self.assertEqual(history.frame_path(root, removed), root.resolve() / removed)

    def test_removal_frame_stays_out_of_history_and_retains_its_origin(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            day = root / "2026-12-05"
            day.mkdir()
            parent = "2026-12-05/source.png"
            Image.new("RGB", (37, 19), "red").save(root / parent)
            first = history.save_working_frame(Image.new("RGB", (37, 19), "blue"), parent)
            second = history.save_working_frame(Image.new("RGB", (37, 19), "green"), first)
            self.assertEqual(history.list_images(root), [parent])
            self.assertEqual(history.load_for_brush(root, second).getpixel((0, 0)), (0, 128, 0))
            self.assertEqual(history.frame_path(root, first).suffix, ".png")
            with self.assertRaises(ValueError):
                history.image_path(root, second)
            child = day / "edited.png"
            Image.new("RGB", (37, 19), "yellow").save(child)
            history.record_parent(root, child, second)
            metadata = json.loads(child.with_suffix(".png.history.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["parent"], parent)
