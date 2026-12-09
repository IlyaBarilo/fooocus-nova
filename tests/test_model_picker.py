import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app/classic"))
import flux_jobs
import model_picker


class ModelPickerTests(unittest.TestCase):
    def test_catalog_models_are_selectable_without_weights_on_supported_cards(self):
        models = [flux_jobs.FLUX, flux_jobs.QWEN, flux_jobs.SDXL]
        options = model_picker.options(models, 8192, lambda _: False, {flux_jobs.FLUX, flux_jobs.QWEN})
        self.assertEqual(model_picker.first_available(options), flux_jobs.FLUX)
        self.assertIn('первом запуске', options[flux_jobs.FLUX]['hint'])
        self.assertFalse(options[flux_jobs.SDXL]['enabled'])
        options = model_picker.options(models, 8192, lambda name: name == flux_jobs.QWEN, {flux_jobs.FLUX})
        self.assertEqual(model_picker.first_available(options), flux_jobs.QWEN)

    def test_prefers_installed_model_within_nominal_card_capacity(self):
        names = [flux_jobs.FLUX, flux_jobs.QWEN, flux_jobs.SDXL]
        for mib, expected in [(0, None), (6000, flux_jobs.SDXL), (8191, flux_jobs.QWEN),
                              (12288, flux_jobs.QWEN), (16384, flux_jobs.QWEN)]:
            with self.subTest(mib=mib):
                choices = model_picker.options(names, mib, lambda name: name != flux_jobs.FLUX)
                self.assertEqual(model_picker.first_available(choices), expected)
                self.assertFalse(choices[flux_jobs.FLUX]["enabled"])
                self.assertIn('8 ГБ VRAM', choices[flux_jobs.QWEN]['hint'])

    def test_sdxl_threshold_depends_on_cuda_architecture(self):
        for capability, expected in [((6, 1), 8), ((7, 0), 8), ((7, 5), 4), ((8, 6), 4), (None, 4)]:
            with self.subTest(capability=capability):
                self.assertEqual(model_picker.sdxl_minimum(capability), expected)
                states = model_picker.options([flux_jobs.SDXL], 6144, lambda _: True,
                                              minimums={flux_jobs.SDXL: expected})
                self.assertEqual(states[flux_jobs.SDXL]['enabled'], expected == 4)

    def test_cpu_profile_is_available_without_cuda(self):
        state = model_picker.options(['Telea'], 0, lambda _: True, minimums={'Telea': 0})['Telea']
        self.assertTrue(state['enabled'])
        self.assertEqual(state['vram'], 'CPU · 0 ГБ VRAM')

    def test_base_download_is_only_available_from_nominal_sixteen_gib(self):
        model = flux_jobs.ZIMAGE_BASE
        for mib, enabled in ((0, False), (12288, False), (16 * 1024 - 33, False),
                             (16 * 1024 - 32, True), (24 * 1024, True)):
            with self.subTest(mib=mib):
                state = model_picker.options([model], mib, lambda _: False, {model})[model]
                self.assertEqual(state['enabled'], enabled)
                self.assertIn('16 ГБ VRAM', state['hint'])
