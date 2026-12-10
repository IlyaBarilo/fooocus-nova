import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image, PngImagePlugin

from app.classic import flux_jobs, output_history


class FluxHistoryTests(unittest.TestCase):
    def test_compact_t4_precision_and_invalid_image_checks(self):
        import torch
        from app.flux import compact_infer

        self.assertEqual(compact_infer.precisions((7, 5), True), (torch.float16, torch.float32, torch.float32))
        self.assertEqual(compact_infer.precisions((7, 5), False), (torch.float16,) * 3)
        for value in (float('nan'), float('inf')):
            with self.assertRaisesRegex(FloatingPointError, 'NaN или Inf'):
                compact_infer.require_finite([torch.tensor([value])], 'Диффузия')
        image = Image.new('RGB', (2, 2), (25, 50, 75))
        with self.assertRaisesRegex(ValueError, 'однотонное'):
            compact_infer.require_image_detail(image)
        image.putpixel((1, 1), (76, 51, 26))
        compact_infer.require_image_detail(image)

    def test_comfy_worker_finds_sibling_module_with_isolated_python(self):
        memory = 24 * 1024**3
        cuda = SimpleNamespace(
            is_available=lambda: True, mem_get_info=lambda: (memory, memory), reset_peak_memory_stats=lambda: None,
            get_device_capability=lambda: (8, 9), get_device_name=lambda: 'Test GPU',
            get_device_properties=lambda index: object(), current_device=lambda: 0,
        )
        torch = SimpleNamespace(cuda=cuda, inference_mode=lambda: lambda fn: fn, bfloat16='bfloat16')
        diffusers = SimpleNamespace(Flux2KleinPipeline=object())

        with tempfile.TemporaryDirectory() as folder, patch.object(sys, 'path', sys.path.copy()), \
                patch.dict(sys.modules, {'torch': torch, 'diffusers': diffusers}):
            root = Path(folder)
            script = root / 'infer.py'
            script.write_bytes((flux_jobs.ROOT / 'app/flux/infer.py').read_bytes())
            (root / 'comfy_infer.py').write_text('def generate(job_dir, model_dir, job, *args):\n    return job["engine"]\n',
                                               encoding='utf-8')
            sys.modules.pop('comfy_infer', None)
            worker = runpy.run_path(str(script))

            for engine, minimum in flux_jobs.COMFY_VRAM.items():
                with self.subTest(engine=engine):
                    request = dict(engine=engine, comfy_minimum_gib=minimum, width=512, height=512)
                    (root / 'request.json').write_text(json.dumps(request), encoding='utf-8')
                    self.assertEqual(worker['generate'](root, root / 'weights'), engine)

    def test_edit_request_uses_reference_and_unmodified_instruction(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'reference.png'
            Image.new('RGB', (161, 121), 'green').save(source)
            task = SimpleNamespace(performance_selection=SimpleNamespace(value='Quality'), seed=42,
                                   prompt='Recolor the lettering «Лето»')
            self.assertEqual(flux_jobs.prepare_edit_request(task, source), {
                'engine': flux_jobs.FLUX, 'source_image': str(source), 'width': 161, 'height': 121, 'steps': 4,
                'images': [{'seed': 42, 'effective_prompt': 'Recolor the lettering «Лето»'}],
            })

    def test_masked_edit_crops_source_and_preserves_alpha_at_frame_edge(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'source.png'
            reference = Path(folder) / 'reference.png'
            Image.new('RGBA', (480, 320), (0, 128, 0, 50)).save(source)
            mask = Image.new('L', (480, 320))
            mask.paste(255, (466, 155, 480, 165))
            mask.putpixel((465, 155), 90)

            original, matte, offset = output_history.prepare_masked_edit(source, mask, reference)

            self.assertEqual(original.size, (480, 320))
            self.assertEqual(original.getpixel((0, 0)), (0, 128, 0, 50))
            self.assertEqual(offset, (401, 91))
            self.assertEqual(matte.getpixel((64, 64)), 90)
            self.assertEqual(matte.getbbox(), (64, 64, 79, 74))
            with Image.open(reference) as crop:
                self.assertEqual(crop.size, matte.size)
                self.assertEqual(crop.tobytes(), original.crop((*offset, 480, 229)).tobytes())
            result = Path(folder) / 'result.png'
            metadata = PngImagePlugin.PngInfo()
            metadata.add_text('qwen_edit_metrics', json.dumps({'steps': 4}))
            Image.new('RGB', matte.size, 'blue').save(result, pnginfo=metadata)
            output_history.merge_masked_file(result, original, matte, offset)
            with Image.open(result) as image:
                self.assertEqual(image.getpixel((466, 155)), (0, 0, 255, 255))
                self.assertEqual(image.getpixel((464, 155)), (0, 128, 0, 50))
                self.assertEqual(image.getpixel((0, 0)), (0, 128, 0, 50))
                self.assertEqual(json.loads(image.info['qwen_edit_metrics']), {'steps': 4})

    def test_formats_keep_metadata_and_open_in_classic_brush(self):
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder) / "source.png"
            Image.new("RGB", (64, 80), "green").save(src)
            metadata = {"model": flux_jobs.FLUX, "prompt": "Яблоко 🍏", "seed": 77}
            for fmt in ("png", "jpeg", "webp"):
                with self.subTest(fmt=fmt):
                    image = Path(flux_jobs.save_result(src, folder, fmt, metadata))
                    self.assertEqual(flux_jobs.read_metadata(image), metadata)
                    key = image.relative_to(folder).as_posix()
                    self.assertIn(key, output_history.list_images(folder))
                    self.assertEqual(output_history.load_for_brush(folder, key).size, (64, 80))
            self.assertIsNone(flux_jobs.read_metadata(src))
