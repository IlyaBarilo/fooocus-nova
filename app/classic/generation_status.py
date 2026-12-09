"""Live measurements for one queued generation, including external model processes."""
from pathlib import Path
import re
import time

import torch
from PIL import Image

from ui_text import mode_name


SDXL_STEP = re.compile(r'^Sampling step (\d+)/(\d+),')
FLUX_EDIT_STEP = re.compile(r'^Редактирование · (\d+)/(\d+) · \d+/\d+$')
SDXL_STAGES = {
    'Sampling step ': 'Шаг ',
    'Preparing task ': 'Подготовка кадра ',
    'Saving image to system': 'Сохранение изображения',
    'Saving image ': 'Сохранение изображения ',
    'Checking for NSFW content': 'Проверка результата',
    'VAE Inpaint encoding': 'Подготовка кадра и маски в VAE',
    'VAE SD15 encoding': 'Кодирование в VAE SD 1.5',
    'VAE encoding': 'Кодирование в VAE',
    'Upscaling image from ': 'Увеличение изображения с размера ',
    'Loading models': 'Загрузка моделей',
    'Processing prompts': 'Обработка запросов',
    'Preparing Fooocus text #': 'Подготовка запроса Fooocus №',
    'Encoding positive #': 'Кодирование запроса №',
    'Encoding negative #': 'Кодирование негативного запроса №',
    'Downloading Hyper-SD components': 'Скачивание компонентов Hyper-SD',
    'Downloading Lightning components': 'Скачивание компонентов Lightning',
    'Downloading LCM components': 'Скачивание компонентов LCM',
    'Downloading upscale models': 'Скачивание моделей увеличения',
    'Downloading inpainter': 'Скачивание модели для кисти',
    'Initializing': 'Подготовка к запуску',
    'Image processing': 'Обработка изображения',
    'Moving model to GPU': 'Перенос модели на GPU',
    'Loading': 'Загрузка',
}


def display_phase(phase):
    for prefix, label in SDXL_STAGES.items():
        if phase.startswith(prefix):
            details = phase[len(prefix):].replace(', image ', ' · Кадр ').removesuffix(' to system ...')
            return (label + details).removesuffix(' ...')
    return phase


def duration(seconds):
    minutes, seconds = divmod(max(0, round(seconds)), 60)
    return f'{minutes}:{seconds:02}'


def result_details(results, root):
    sizes = []
    for item in results:
        if isinstance(item, (str, Path)):
            try:
                with Image.open(Path(root) / item) as image:
                    size = image.size
            except (OSError, ValueError):
                continue
        elif isinstance(item, Image.Image):
            size = item.size
        elif getattr(item, 'ndim', 0) >= 2:
            size = item.shape[1], item.shape[0]
        else:
            continue
        if size not in sizes:
            sizes.append(size)
    dimensions = ', '.join(f'{w} × {h}' for w, h in sizes)
    return ' · '.join(part for part in (dimensions, f'Кадров: {len(results)}') if part)


class VramUsage:
    def __init__(self, device):
        self.device = device
        self.peak = 0
        self.total = 0

    def _read(self):
        if self.device.type != 'cuda':
            return None, 0
        try:
            free, total = torch.cuda.mem_get_info(self.device)
        except (RuntimeError, OSError):
            return None, 0
        return total - free, total

    def sample(self):
        used, total = self._read()
        if used is not None:
            self.total = total
            self.peak = max(self.peak, used)
        return used

    def format(self, used, *, total=None):
        if used is None:
            return 'нет данных'
        capacity = self.total if total is None else total
        return f'{used / 2**30:.1f} из {capacity / 2**30:.1f} ГБ'

    def current_text(self):
        used, total = self._read()
        return self.format(used, total=total)

    @property
    def peak_text(self):
        return self.format(self.peak if self.total else None)


class GenerationStatus:
    def __init__(self, task, device, model, *, started_at=None, mode=None, steps=None):
        self.task = task
        self.vram = VramUsage(device)
        self.model = str(model)
        self.started_at = started_at
        self.mode = mode
        self.steps = steps
        self.completed_steps = 0
        self.seconds_per_step = None
        self.last_sample = float('-inf')
        self.memory_text = 'нет данных'
        self.percent = 0
        self.phase = 'В очереди'
        self.sampling_start = None
        self.estimated_finish = None

    def update_progress(self, percent, phase):
        self.percent, self.phase = percent, phase.removeprefix(self.model + ' · ')
        if self.mode is not None:
            match = SDXL_STEP.match(self.phase) or FLUX_EDIT_STEP.match(self.phase)
            if match:
                self.phase = 'Редактирование'
                self.update_steps(*map(int, match.groups()))
            elif self.steps and self.sampling_start is None and self.phase.startswith('Редактирование · '):
                self.update_steps(0, self.steps)
            return
        if phase.startswith('Sampling step ') or ' · Генерация · ' in phase:
            now = time.monotonic()
            if self.sampling_start is None or percent < self.sampling_start[1]:
                self.sampling_start = now, percent
                self.estimated_finish = None
            start, initial = self.sampling_start
            if initial < percent < 100 and now > start:
                self.estimated_finish = now + (now - start) * (100 - percent) / (percent - initial)

    def update_steps(self, completed, total):
        now = time.monotonic()
        self.steps, self.completed_steps = total, completed
        if completed >= total:
            self.phase = 'Завершение обработки'
        if self.sampling_start is None:
            self.sampling_start = now, completed
        start, initial = self.sampling_start
        if completed > initial:
            self.seconds_per_step = (now - start) / (completed - initial)
            self.estimated_finish = now + self.seconds_per_step * (total - completed) if completed < total else None

    def mode_details(self):
        if self.mode is None:
            return ''
        title = f' · Режим: {mode_name(self.mode)}'
        if self.steps:
            title += f' · Шаги: {self.completed_steps}/{self.steps}'
        if self.seconds_per_step is not None:
            title += f' · {self.seconds_per_step:.1f} с/шаг'
        return title

    def caption(self):
        start = self.started_at if self.started_at is not None else getattr(self.task, 'generation_started', None)
        caption = f'{self.model} · {display_phase(self.phase)}{self.mode_details()}'
        if start is None:
            return caption
        now = time.monotonic()
        text = f'{caption} · VRAM: {self.memory_text} · Прошло {duration(now - start)}'
        if self.estimated_finish is None:
            if self.mode is not None:
                if self.steps and self.completed_steps >= self.steps:
                    return text
                return text + ' · Прогноз после первых шагов'
            return text + ' · Ожидаемое время уточняется'
        remaining = max(1, self.estimated_finish - now)
        return text + f' · Осталось ≈ {duration(remaining)} · Всего ≈ {duration(now - start + remaining)}'

    def sample(self, *, final=False):
        now = time.monotonic()
        self.last_sample = now
        start = self.started_at if self.started_at is not None else getattr(self.task, 'generation_started', None)
        self.elapsed = now - start if start is not None else None
        if start is None and not final:
            return
        used = self.vram.sample()
        self.memory_text = self.vram.peak_text if final else self.vram.format(used)

    def render(self, outcome):
        self.sample(final=True)
        elapsed = f'{self.elapsed:.1f} с' if self.elapsed is not None else '—'
        return f'{self.model} · {outcome}{self.mode_details()} · {elapsed} · Пик VRAM: {self.memory_text}'
