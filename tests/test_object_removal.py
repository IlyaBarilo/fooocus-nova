import sys
import unittest
from pathlib import Path
from threading import Event, Thread
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app/classic"))
import history_edits
import removal_brush
from history_edits import remove_object


class ObjectRemovalTests(unittest.TestCase):
    def test_completed_removal_remains_available_to_retry_delivery(self):
        threads = []
        finish = Event()
        result = ('2026-12-12/original.png', 'working/result.png')
        summary = {'value': '<span class="finished-progress">Готово</span>'}

        def updates():
            yield None, {'value': 'Обработка выделения'}
            if finish.wait(3):
                yield result, summary

        def start_thread(*args, **kwargs):
            thread = Thread(*args, **kwargs)
            threads.append(thread)
            return thread

        with patch.object(removal_brush, 'Thread', side_effect=start_thread):
            operation = removal_brush.RemovalOperation('request', updates())
        try:
            self.assertFalse(operation.snapshot[0])
        finally:
            finish.set()
            threads[0].join(3)
        completed = operation.snapshot
        self.assertEqual(completed, (True, result, summary, None))
        self.assertIs(operation.snapshot, completed)

    def test_explicit_telea_uses_selected_radius_when_lama_is_installed(self):
        pixels = np.full((32, 32, 3), 180, dtype='uint8')
        mask = np.zeros((32, 32), dtype='uint8')
        mask[10:20, 10:20] = 255
        with patch.object(history_edits, 'LAMA') as weights, \
                patch.object(history_edits, 'lama_fill') as lama, \
                patch.object(history_edits.cv2, 'inpaint', return_value=pixels) as telea:
            weights.is_file.return_value = True
            image = Image.fromarray(pixels)
            sketch = {'image': pixels, 'mask': mask}
            remove_object(image, sketch, history_edits.TELEA, 9)
            self.assertEqual(telea.call_args.args[2], 9)
            lama.assert_not_called()
            remove_object(image, sketch)
            lama.assert_called_once()
            weights.is_file.return_value = False
            with self.assertRaisesRegex(ValueError, 'Установите веса Big-LaMa'):
                remove_object(image, sketch, history_edits.BIG_LAMA)

    def test_only_masked_pixels_change(self):
        image = np.full((80, 90, 3), 180, dtype="uint8")
        image[30:48, 40:54] = 15
        mask = np.zeros(image.shape[:2], dtype="uint8")
        mask[28:50, 38:56] = 255
        result = np.asarray(remove_object(Image.fromarray(image), {"image": image, "mask": mask}))
        np.testing.assert_array_equal(result[mask == 0], image[mask == 0])
        self.assertGreater(result[36, 45].min(), 170)

    def test_cuda_uses_the_same_weights_and_requires_a_device(self):
        pixels = np.full((32, 32, 3), 180, dtype='uint8')
        mask = np.zeros((32, 32), dtype='uint8')
        mask[10:20, 10:20] = 255
        source = Image.fromarray(pixels)
        sketch = {'image': pixels, 'mask': mask}
        prediction = np.full((1, 3, 512, 512), 90, dtype=np.float32)
        with patch.object(history_edits, 'LAMA') as weights, \
                patch.object(history_edits.lama_cuda, 'predict', return_value=prediction) as gpu:
            weights.is_file.return_value = True
            with self.assertRaisesRegex(ValueError, 'CUDA недоступна'):
                remove_object(source, sketch, history_edits.BIG_LAMA_CUDA)
            result = np.asarray(remove_object(source, sketch, history_edits.BIG_LAMA_CUDA, device_index=0))
            model, tensors, device = gpu.call_args.args
            self.assertIs(model, weights)
            self.assertEqual(device, 0)
            self.assertEqual(tensors['mask'].shape, (1, 1, 512, 512))
            np.testing.assert_array_equal(result[mask == 0], pixels[mask == 0])
            self.assertTrue((result[mask > 0] == 90).all())

    def test_rejects_empty_mask_and_different_source(self):
        source = Image.new("RGB", (32, 32))
        mask = np.zeros((32, 32), dtype="uint8")
        for pixels in (np.asarray(source), np.full((32, 32, 3), 255, dtype="uint8")):
            with self.assertRaises(ValueError):
                remove_object(source, {"image": pixels, "mask": mask})
