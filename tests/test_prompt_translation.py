import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app/classic"))
import prompt_translation


class PromptTranslationTests(unittest.TestCase):
    def test_translation_uses_pretrained_generation_settings(self):
        class Inputs(dict):
            input_ids = SimpleNamespace(shape=(1, 3))

        tokenizer = Mock(return_value=Inputs(input_ids=Inputs.input_ids))
        model = Mock()
        model.config.max_position_embeddings = 512
        model.generate.return_value = [[1, 2]]
        with patch.dict(sys.modules, {"torch": SimpleNamespace(inference_mode=nullcontext)}), \
                patch.object(prompt_translation, "load_model", return_value=(tokenizer, model)):
            prompt_translation.translate_segment("Робот")
        model.generate.assert_called_once_with(input_ids=Inputs.input_ids, generation_config=model.generation_config,
                                               max_new_tokens=512)

    def test_only_unquoted_russian_is_sent_to_the_translator(self):
        source = 'Вывеска «Привет, мир!» и табличка "Мир".\nSoft light.'
        with patch.object(prompt_translation, "translate_segment", side_effect=["Sign.", "and plaque"]) as translate:
            result = prompt_translation.translate(source)
        self.assertEqual(result, 'Sign «Привет, мир!» and plaque "Мир".\nSoft light.')
        self.assertEqual([call.args[0] for call in translate.call_args_list], ["Вывеска", "и табличка"])

    def test_english_description_with_a_russian_caption_needs_no_model(self):
        source = 'A sign reading „Добро пожаловать“'
        with patch.object(prompt_translation, "load_model") as load:
            self.assertEqual(prompt_translation.translate(source), source)
        load.assert_not_called()
