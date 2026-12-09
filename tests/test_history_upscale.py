import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app/classic"))
import history_upscale
import history_edits
import image_log
from span_upscale import _fused_conv


class NearestUpscaler(torch.nn.Module):
    config = SimpleNamespace(upsampler="pixelshuffle")

    def forward(self, tensor):
        prediction = torch.nn.functional.interpolate(tensor, scale_factor=2, mode="nearest")
        return SimpleNamespace(reconstruction=prediction)


class HistoryUpscaleTests(unittest.TestCase):
    def test_today_only_is_default_and_enabling_removes_previous_days(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(image_log, 'KEEP_ALL_HISTORY', Path(folder) / 'keep-all'):
            root = Path(folder)
            now = datetime.now().date()
            old = root / (now - timedelta(days=1)).isoformat() / 'past.png'
            today = root / now.isoformat() / 'today.png'
            future = root / (now + timedelta(days=1)).isoformat() / 'future.png'
            removed_object = old.with_name('removed-object.png')
            outside_history = root / 'outside.png'
            for path in (old, today, future, removed_object, outside_history):
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.new('RGB', (4, 3)).save(path)
            past_metadata = old.with_suffix('.png.history.json')
            past_metadata.write_text('{}', encoding='utf-8')
            removed_object.with_suffix('.png.history.json').write_text('{"operation":"remove-object"}', encoding='utf-8')
            legacy_log = old.with_name('log.html')
            legacy_log.write_text('<!--fooocus-log-split-->', encoding='utf-8')
            other_html = today.with_name('log.html')
            other_html.write_text('<p>An unrelated file</p>', encoding='utf-8')

            self.assertTrue(image_log.today_only())
            self.assertEqual(image_log.set_today_only(root, False), (0, 0))
            self.assertFalse(image_log.today_only())
            self.assertEqual(image_log.delete_previous_days(root), (0, 0))
            self.assertTrue(old.exists())
            self.assertEqual(image_log.set_today_only(root, True), 1)
            self.assertFalse(image_log.today_only())
            self.assertTrue(old.exists())
            self.assertTrue(past_metadata.exists())
            another = old.with_name('another.png')
            Image.new('RGB', (4, 3)).save(another)
            self.assertEqual(image_log.set_today_only(root, True, confirmed_count=1), 2)
            self.assertTrue(another.exists())
            self.assertEqual(image_log.set_today_only(root, True, confirmed_count=2), (2, 0))
            self.assertFalse(old.exists())
            self.assertFalse(past_metadata.exists())
            self.assertFalse(legacy_log.exists())
            self.assertTrue(today.exists())
            self.assertTrue(future.exists())

            image_log.set_today_only(root, False)
            self.assertEqual(image_log.delete_history(root, confirmed_count=0), 2)
            self.assertTrue(today.exists())
            self.assertEqual(image_log.delete_history(root, confirmed_count=1), 2)
            self.assertTrue(future.exists())
            self.assertEqual(image_log.delete_history(root, confirmed_count=2), (2, 0))
            self.assertFalse(image_log.today_only())
            self.assertEqual(image_log.output_history.list_images(root), [])
            self.assertTrue(other_html.exists())
            self.assertTrue(removed_object.exists())
            self.assertTrue(outside_history.exists())
            self.assertEqual(image_log.set_today_only(root, True), (0, 0))
            self.assertTrue(image_log.today_only())

    def test_fooocus_saves_parameters_with_the_frame_without_an_html_log(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            day = root / '2026-12-09'
            path = day / 'source.png'
            config = SimpleNamespace(path_outputs=root, temp_path=root / 'temp', default_output_format='png')
            formats = SimpleNamespace(PNG=SimpleNamespace(value='png'), JPEG=SimpleNamespace(value='jpeg'),
                                      WEBP=SimpleNamespace(value='webp'))
            modules = {'modules': SimpleNamespace(config=config),
                       'args_manager': SimpleNamespace(args=SimpleNamespace(disable_image_log=False)),
                       'modules.flags': SimpleNamespace(OutputFormat=formats),
                       'modules.meta_parser': SimpleNamespace(get_exif=Mock()),
                       'modules.util': SimpleNamespace(generate_temp_filename=Mock(return_value=(day.name, str(path), path.name)))}
            with patch.dict(sys.modules, modules):
                image_log.save_fooocus_frame(np.zeros((3, 4, 3), dtype=np.uint8),
                                            [('Sampler', 'sampler', 'Euler')])
            key = f'{day.name}/{path.name}'
            image_log.output_history.record_parent(root, path, f'{day.name}/parent.png')
            image_log.record(root, key, prompts={'original': 'Test prompt'})
            details = image_log.details(path, key)
            self.assertIn('<td>Euler</td>', details)
            self.assertIn('<td>Test prompt</td>', details)
            self.assertIn('<td>2026-12-09/parent.png</td>', details)
            self.assertFalse((day / 'log.html').exists())

    def test_upscale_history_keeps_result_metrics_for_cpu_and_gpu(self):
        gib = 2**30
        with tempfile.TemporaryDirectory() as folder, patch.object(image_log, 'original_parameters', return_value={}):
            root = Path(folder)
            day = root / '2026-12-09'
            day.mkdir()
            for kind, device, peak, total in (('cpu', 'CPU', 0, 0), ('cuda', 'GPU', 2 * gib, 8 * gib)):
                with self.subTest(device=device):
                    result = day / f'{kind}.png'
                    Image.new('RGB', (40, 30)).save(result)
                    vram = SimpleNamespace(device=SimpleNamespace(type=kind), peak=peak, total=total)
                    task = SimpleNamespace(upscale_vram=vram, generation_started=10)
                    with patch.object(history_upscale.time, 'monotonic', return_value=11.2):
                        metrics = history_upscale.result_metrics(task, (40, 30))
                    key = f'{day.name}/{result.name}'
                    image_log.output_history.record_parent(root, result, f'{day.name}/source.png', 'upscale',
                                                           details={'upscale': metrics})
                    saved = json.loads(result.with_suffix('.png.history.json').read_text(encoding='utf-8'))
                    self.assertEqual(saved['upscale'], metrics)
                    html = image_log.details(result, key)
                    self.assertIn('Итоговое разрешение</th><td>40 × 30', html)
                    self.assertIn('Время обработки</th><td>1.2 с', html)
                    self.assertIn(f'Устройство</th><td>{device}', html)
                    if total:
                        self.assertIn('VRAM</th><td>2.0 из 8.0 ГБ', html)
                    else:
                        self.assertNotIn('VRAM', html)

    def test_tiled_estimate_can_predict_after_the_first_fragment(self):
        estimate = history_upscale.UpscaleEstimate()
        with patch.object(history_upscale.time, 'monotonic', side_effect=[10, 12]):
            estimate.observe(0, 2)
            estimate.observe(1, 2)
        self.assertEqual(estimate.caption(12), 'Осталось ≈ 2.0 с')

    def test_remaining_time_uses_measured_units_and_counts_down(self):
        estimate = history_upscale.UpscaleEstimate()
        with patch.object(history_upscale.time, 'monotonic', side_effect=[10, 12, 16, 20]):
            estimate.observe(1, 5)
            self.assertEqual(estimate.caption(10), 'Осталось — уточняется')
            estimate.observe(2, 5)
            self.assertEqual(estimate.caption(12), 'Осталось ≈ 6.0 с')
            self.assertEqual(estimate.caption(13), 'Осталось ≈ 5.0 с')
            estimate.observe(3, 5)
            self.assertEqual(estimate.caption(16), 'Осталось ≈ 6.0 с')
            estimate.observe(5, 5)
            self.assertEqual(estimate.caption(20), 'Осталось — уточняется')

    def test_tiled_upscale_selects_cpu_below_gpu_profile(self):
        cuda_device = torch.device('cuda:0')
        for mib in (0, 4096, 6144):
            self.assertEqual(history_upscale.tiled_device(cuda_device, mib).type, 'cpu')
        for mib in (8191, 12288, 16384):
            self.assertEqual(history_upscale.tiled_device(cuda_device, mib), cuda_device)
        self.assertEqual(history_upscale.tiled_device(torch.device('cpu'), 16384).type, 'cpu')

    def test_stop_before_loading_model(self):
        with patch.object(history_upscale.flux_jobs, 'package') as package:
            with self.assertRaises(history_upscale.UpscaleCancelled):
                history_upscale.upscale(Image.new('RGB', (1, 1)), history_upscale.DEFAULT, 'cpu',
                                        lambda *args: None, cancelled=lambda: True)
            package.assert_not_called()

    def test_stop_between_tiles_and_restart(self):
        manifest = {'files': [], 'revision': 'test'}
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(history_upscale.flux_jobs, 'package', return_value=(manifest, Path(folder))), \
                patch('transformers.Swin2SRForImageSuperResolution.from_pretrained', return_value=NearestUpscaler()):
            image = Image.new('RGB', (259, 133), 'blue')
            progress = []
            with self.assertRaises(history_upscale.UpscaleCancelled):
                history_upscale.upscale(image, history_upscale.DEFAULT, 'cpu',
                                        lambda done, total: progress.append((done, total)),
                                        cancelled=lambda: bool(progress))
            self.assertEqual(progress, [(1, 6)])
            result, _ = history_upscale.upscale(image, history_upscale.DEFAULT, 'cpu', lambda *args: None)
            self.assertEqual(result.size, (518, 266))

    def test_classic_stop_restores_progress_hook(self):
        previous = lambda *args: None
        utils = SimpleNamespace(PROGRESS_BAR_HOOK=previous)
        utils.set_progress_bar_global_hook = lambda hook: setattr(utils, 'PROGRESS_BAR_HOOK', hook)
        task = SimpleNamespace(last_stop=False, yields=[], upscale_model=history_upscale.FOOOCUS_FAST)
        with self.assertRaises(history_upscale.UpscaleCancelled):
            with history_upscale.classic_tile_progress(task, utils):
                utils.PROGRESS_BAR_HOOK(1, 4)
                task.last_stop = 'stop'
                utils.PROGRESS_BAR_HOOK(2, 4)
        self.assertIs(utils.PROGRESS_BAR_HOOK, previous)
        self.assertEqual(task.yields, [('tiles', (1, 4))])

    def test_cancelled_job_does_not_publish_a_partial_image(self):
        memory = SimpleNamespace(unload_all_models=Mock(), soft_empty_cache=Mock(),
                                 get_torch_device=lambda: torch.device('cuda'), total_vram=6144)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'source.png'
            Image.new('RGB', (8, 8)).save(source)
            config = SimpleNamespace(path_outputs=root)
            task = SimpleNamespace(generator=history_upscale.ACTION, source_key='source.png',
                                   upscale_model=history_upscale.DEFAULT, last_stop=False,
                                   yields=[], results=[], instruction=None)
            with patch.dict(sys.modules, {'modules': SimpleNamespace(config=config),
                                          'ldm_patched.modules': SimpleNamespace(model_management=memory)}), \
                    patch.object(history_edits.output_history, 'frame_path', return_value=source), \
                    patch.object(history_upscale, 'upscale', side_effect=history_upscale.UpscaleCancelled) as upscale, \
                    patch.object(history_edits.output_history, 'record_parent') as publish:
                history_edits.run(task)
                self.assertEqual(upscale.call_args.args[2].type, 'cpu')
                publish.assert_not_called()
            self.assertEqual(task.results, [])
            self.assertEqual(list(root.iterdir()), [source])

    def test_span_fuses_padding_and_shortcut(self):
        rng = torch.Generator().manual_seed(7)
        state = {}
        for name, outputs, inputs, size in (
            ('conv.0', 4, 3, 1), ('conv.1', 5, 4, 3), ('conv.2', 2, 5, 1), ('sk', 2, 3, 1),
        ):
            state[f'block.{name}.weight'] = torch.rand(outputs, inputs, size, size, generator=rng)
            state[f'block.{name}.bias'] = torch.rand(outputs, generator=rng)
        image = torch.rand(1, 3, 3, 5, generator=rng)
        expected = F.pad(image, (1, 1, 1, 1))
        for index in range(3):
            expected = F.conv2d(expected, state[f'block.conv.{index}.weight'], state[f'block.conv.{index}.bias'])
        expected += F.conv2d(image, state['block.sk.weight'], state['block.sk.bias'])
        torch.testing.assert_close(_fused_conv(state, 'block')(image), expected)

    def test_partial_tiles_and_alpha(self):
        manifest = {"files": [], "revision": "test"}
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(history_upscale.flux_jobs, "package", return_value=(manifest, Path(folder))), \
                patch("transformers.Swin2SRForImageSuperResolution.from_pretrained", return_value=NearestUpscaler()):
            for width, height in ((259, 133), (1, 7)):
                with self.subTest(size=(width, height)):
                    image = Image.fromarray(np.random.default_rng(42).integers(0, 256, (height, width, 4), dtype=np.uint8))
                    progress = []
                    result, details = history_upscale.upscale(image, history_upscale.DEFAULT, "cpu",
                                                             lambda done, total: progress.append((done, total)))
                    expected = image.convert("RGB").resize(result.size, Image.Resampling.NEAREST)
                    self.assertEqual(result.convert("RGB").tobytes(), expected.tobytes())
                    self.assertEqual(result.getchannel("A").tobytes(),
                                     image.getchannel("A").resize(result.size, Image.Resampling.LANCZOS).tobytes())
                    self.assertEqual(result.size, (width * 2, height * 2))
                    self.assertEqual(details["scale"], 2)
                    self.assertEqual(progress[-1], (len(progress), len(progress)))
