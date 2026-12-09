import importlib
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import gradio


class MetadataImportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        vendor = Path(__file__).resolve().parents[1] / 'app/vendor/fooocus'
        modules = ModuleType('modules')
        modules.__path__ = [str(vendor / 'modules')]
        modules.config = SimpleNamespace(available_aspect_ratios_labels=[], add_ratio=str,
                                         default_enhance_tabs=3, default_max_lora_number=0, metadata_created_by='')
        modules.sdxl_styles = ModuleType('modules.sdxl_styles')
        utils = SimpleNamespace(quote=str, unquote=str, extract_styles_from_prompt=None, is_json=None,
                                get_file_from_folder_list=None)
        imports = {
            'modules': modules, 'modules.config': modules.config, 'modules.sdxl_styles': modules.sdxl_styles,
            'modules.util': utils, 'modules.hash_cache': SimpleNamespace(sha256_from_cache=None),
            'gradio': gradio,
        }
        with patch.dict(sys.modules, imports), patch.object(sys, 'path', [str(vendor), *sys.path]):
            cls.parser = importlib.import_module('modules.meta_parser')

    def test_load_parameters_accepts_legacy_literals_and_json_arrays(self):
        legacy = {
            'Styles': "['Fooocus Enhance']",
            'Resolution': "('512', '768')",
            'ADM Guidance': '(1.5, 0.8, 0.3)',
            'FreeU': '(1.1, 1.2, 0.9, 0.2)',
        }
        current = {
            'styles': ['Fooocus Enhance'],
            'resolution': [512, 768],
            'adm_guidance': [1.5, 0.8, 0.3],
            'freeu': [1.1, 1.2, 0.9, 0.2],
        }
        load = self.parser.load_parameter_button_click
        legacy_updates = load(json.dumps(legacy), False, '')
        self.assertEqual(legacy_updates, load(json.dumps(current), False, ''))
        self.assertIn(['Fooocus Enhance'], legacy_updates)
        self.assertIn(768, legacy_updates)

    def test_load_parameters_ignores_expressions_and_malformed_sequences(self):
        load = self.parser.load_parameter_button_click
        invalid_values = {
            'styles': "['Fooocus ' + 'Enhance']",
            'resolution': '[256 * 2, 768]',
            'adm_guidance': [1.5, 'invalid', 0.3],
            'freeu': [1.1, 1.2, 0.9, 'Infinity'],
        }
        self.assertEqual(load(json.dumps(invalid_values), False, '')[1:], load('{}', False, '')[1:])

    def test_a1111_export_accepts_dimensions_and_an_optional_version(self):
        values = {
            'resolution': "('512', '768')", 'sampler': 'euler', 'scheduler': 'normal', 'seed': 17,
            'guidance_scale': 4.0, 'sharpness': 2.0, 'adm_guidance': '(1.5, 0.8, 0.3)',
            'base_model': 'model.safetensors', 'performance': 'Speed', 'vae': 'Default',
        }
        parser = self.parser.A1111MetadataParser()
        pairs = [(key, key, value) for key, value in values.items()]
        exported = parser.to_string(pairs)
        self.assertIn('Size: 512x768', exported)
        self.assertNotIn('Version:', exported)
        self.assertIn('Version: Fooocus Nova 0.1', parser.to_string(pairs + [('Version', 'version', 'Fooocus Nova 0.1')]))
