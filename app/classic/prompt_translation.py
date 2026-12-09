"""Translate Russian prompt text locally and preserve quoted text verbatim."""
from functools import lru_cache
import re
from threading import Lock

import flux_jobs


PACKAGE = 'translate-ru-en'
RUSSIAN_LETTER = re.compile(r'[А-Яа-яЁё]')
SEPARATORS = re.compile(
    r'''(«[^»]*»|“[^”]*”|„[^“”]*[“”]|‘[^’]*’|"(?:\\.|[^"\\])*"|(?<!\w)'[^'\r\n]*'(?!\w)|\r\n|\n|\r)'''
)
BOUNDARY = re.compile(r'^(\s*)(.*?)(\s*)$', re.DOTALL)
lock = Lock()


@lru_cache(maxsize=1)
def load_model():
    manifest, folder = flux_jobs.package(PACKAGE)
    if not all((folder / item['path']).is_file() and (folder / item['path']).stat().st_size == item['bytes']
               for item in manifest['files']):
        raise ValueError(f'Установите локальный переводчик командой Install-Fooocus-Nova.bat -Models {PACKAGE}.')
    try:
        import sentencepiece  # required by MarianTokenizer
    except ImportError as error:
        raise ValueError(f'Установите локальный переводчик командой Install-Fooocus-Nova.bat -Models {PACKAGE}.') from error
    from transformers import MarianMTModel
    from transformers.models.marian.tokenization_marian import MarianTokenizer
    tokenizer = MarianTokenizer.from_pretrained(folder, local_files_only=True)
    model = MarianMTModel.from_pretrained(folder, local_files_only=True, use_safetensors=True).to('cpu').eval()
    return tokenizer, model


def translate_segment(text):
    import torch
    with lock, torch.inference_mode():
        tokenizer, model = load_model()
        inputs = tokenizer(text, return_tensors='pt')
        length = model.config.max_position_embeddings
        if inputs.input_ids.shape[-1] > length:
            raise ValueError('Этот фрагмент слишком длинный для перевода. Разделите его переносами строк.')
        output = model.generate(**inputs, max_new_tokens=length)
        return tokenizer.decode(output[0], skip_special_tokens=True)


def translate(text):
    parts = SEPARATORS.split(text)
    for index in range(0, len(parts), 2):
        prefix, content, suffix = BOUNDARY.fullmatch(parts[index]).groups()
        if RUSSIAN_LETTER.search(content):
            translated = translate_segment(content)
            if content[-1] not in '.!?…' and translated.endswith('.'):
                translated = translated[:-1]
            parts[index] = prefix + translated + suffix
    return ''.join(parts)


def needs_translation(text):
    return any(RUSSIAN_LETTER.search(part) for part in SEPARATORS.split(text)[::2])
