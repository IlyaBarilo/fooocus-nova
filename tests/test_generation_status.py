import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app/classic'))
import generation_status


class VramUsageTests(unittest.TestCase):
    def test_retains_peak_after_memory_drops_or_becomes_unavailable(self):
        gib = 2**30
        device = SimpleNamespace(type='cuda')
        usage = generation_status.VramUsage(device)

        with patch.object(generation_status.torch.cuda, 'mem_get_info', side_effect=[
            (6 * gib, 8 * gib), (3 * gib, 8 * gib), (7 * gib, 8 * gib), RuntimeError(),
        ]) as read_memory:
            self.assertEqual(usage.sample(), 2 * gib)
            self.assertEqual(usage.sample(), 5 * gib)
            self.assertEqual(usage.format(usage.sample()), '1.0 из 8.0 ГБ')
            self.assertIsNone(usage.sample())
            self.assertEqual(usage.peak_text, '5.0 из 8.0 ГБ')
            read_memory.assert_called_with(device)

    def test_reads_current_vram_without_updating_the_workers_peak(self):
        gib = 2**30
        usage = generation_status.VramUsage(SimpleNamespace(type='cuda'))
        with patch.object(generation_status.torch.cuda, 'mem_get_info', side_effect=[
            (3 * gib, 8 * gib), (7 * gib, 8 * gib), (2 * gib, 8 * gib),
        ]):
            usage.sample()
            self.assertEqual(usage.current_text(), '1.0 из 8.0 ГБ')
            self.assertEqual(usage.current_text(), '6.0 из 8.0 ГБ')
            self.assertEqual(usage.peak_text, '5.0 из 8.0 ГБ')


class EditStatusTests(unittest.TestCase):
    def test_flux_forecast_starts_with_measured_steps(self):
        model = 'FLUX.2 Klein 4B'
        status = generation_status.GenerationStatus(
            SimpleNamespace(), SimpleNamespace(type='cpu'), model, started_at=100, mode='Quality', steps=4)

        with patch.object(generation_status.time, 'monotonic', return_value=106):
            status.update_progress(10, f'{model} · Загрузка модели редактирования · 1/1')
            self.assertIn('Шаги: 0/4', status.caption())
            self.assertIn('Прошло 0:06 · Прогноз после первых шагов', status.caption())

        with patch.object(generation_status.time, 'monotonic', return_value=107):
            status.update_progress(10, f'{model} · Редактирование · 1/1')
            self.assertEqual(status.completed_steps, 0)
            self.assertIsNone(status.estimated_finish)

        with patch.object(generation_status.time, 'monotonic', return_value=109):
            status.update_progress(31, f'{model} · Редактирование · 1/4 · 1/1')
            self.assertIn('Шаги: 1/4 · 2.0 с/шаг', status.caption())
            self.assertIn('Осталось ≈ 0:06 · Всего ≈ 0:15', status.caption())

        with patch.object(generation_status.time, 'monotonic', return_value=115):
            status.update_progress(95, f'{model} · Редактирование · 4/4 · 1/1')
            self.assertIn('Завершение обработки', status.caption())
            self.assertIsNone(status.estimated_finish)

    def test_sdxl_uses_the_workers_actual_step_count(self):
        status = generation_status.GenerationStatus(
            SimpleNamespace(), SimpleNamespace(type='cpu'), 'sdxl.safetensors', started_at=100, mode='Speed')

        with patch.object(generation_status.time, 'monotonic', return_value=109):
            status.update_progress(30, 'Sampling step 1/8, image 1/1 ...')
            self.assertIn('Шаги: 1/8', status.caption())
        with patch.object(generation_status.time, 'monotonic', return_value=110):
            status.update_progress(40, 'Sampling step 2/8, image 1/1 ...')
            self.assertIn('Шаги: 2/8 · 1.0 с/шаг', status.caption())
            self.assertIn('Осталось ≈ 0:06', status.caption())
