import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app/classic"))
import prompt_translation


class PromptTranslationTests(unittest.TestCase):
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
