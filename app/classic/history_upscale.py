"""Local history upscalers. A tile includes context from the neighbouring tiles."""
import math
import time
from contextlib import contextmanager

import numpy as np
from PIL import Image
import torch

import flux_jobs
from generation_status import duration
from model_picker import fits_vram

ACTION = "Увеличить"
DEFAULT = "Swin2SR Classical ×2"
GPU_PROFILE_GIB = 8
NOMOSUNI = "NomosUni SPAN ×2 LDL"
FOOOCUS_FAST = "Fooocus ×2 · быстро"
FOOOCUS_MODES = {
    "Fooocus ×1,5": 1.5,
    "Fooocus ×2": 2,
    FOOOCUS_FAST: 2,
}
FOOOCUS_WEIGHT = "fooocus_upscaler_s409985e5.bin"
MODELS = {
    DEFAULT: ("swin2sr-x2", 2),
    "Swin2SR Classical ×1,5": ("swin2sr-x2", 1.5),
    "Swin2SR Classical ×4": ("swin2sr-x4", 4),
    "Swin2SR Lightweight ×2": ("swin2sr-lightweight", 2),
    "Swin2SR RealWorld ×4": ("swin2sr-realworld", 4),
    "Real-ESRGAN ×4 · фото": ("realesrgan-photo", 4),
    "Real-ESRGAN ×4 · аниме и рисунки": ("realesrgan-anime", 4),
    NOMOSUNI: ("nomosuni-span", 2),
    "Swin2SR Compressed ×4 · сжатый JPEG": ("swin2sr-jpeg", 4),
}
LEGACY_LABELS = {
    DEFAULT: "Swin2SR Classical ×2 — чёткие фото и иллюстрации",
    "Swin2SR Classical ×1,5": "Swin2SR Classical ×1,5 — чёткие фото и иллюстрации",
    "Swin2SR Classical ×4": "Swin2SR Classical ×4 — чёткие кадры для печати",
    "Swin2SR Lightweight ×2": "Swin2SR Lightweight ×2 — чёткие картинки и превью",
    "Swin2SR RealWorld ×4": "Swin2SR RealWorld ×4 — фото с шумом или размытием",
    "Real-ESRGAN ×4 · фото": "Real-ESRGAN ×4 · фото",
    "Real-ESRGAN ×4 · аниме и рисунки": "Real-ESRGAN ×4 · аниме и рисунки",
    NOMOSUNI: f"{NOMOSUNI} — фото и сжатые JPEG",
    "Swin2SR Compressed ×4 · сжатый JPEG": "Swin2SR Compressed ×4 · сжатый JPEG",
    "Fooocus ×1,5": "Fooocus ×1,5 — фото и рисунки с доработкой SDXL",
    "Fooocus ×2": "Fooocus ×2 — фото и рисунки с доработкой SDXL",
    FOOOCUS_FAST: "Fooocus ×2 · быстро — фото и рисунки",
}
MODEL_LABELS = {
    DEFAULT: ("Чёткие фото и иллюстрации", "Swin2SR Classical"),
    "Swin2SR Classical ×1,5": ("Чёткие фото и иллюстрации", "Swin2SR Classical"),
    "Swin2SR Classical ×4": ("Чёткие кадры для печати", "Swin2SR Classical"),
    "Swin2SR Lightweight ×2": ("Чёткие картинки и превью", "Swin2SR Lightweight"),
    "Swin2SR RealWorld ×4": ("Фото с шумом или размытием", "Swin2SR RealWorld"),
    "Real-ESRGAN ×4 · фото": ("Фото", "Real-ESRGAN"),
    "Real-ESRGAN ×4 · аниме и рисунки": ("Аниме и рисунки", "Real-ESRGAN"),
    NOMOSUNI: ("Фото и сжатые JPEG", "NomosUni SPAN LDL"),
    "Swin2SR Compressed ×4 · сжатый JPEG": ("Сжатый JPEG", "Swin2SR Compressed"),
    "Fooocus ×1,5": ("Фото и рисунки с доработкой SDXL", "Fooocus"),
    "Fooocus ×2": ("Фото и рисунки с доработкой SDXL", "Fooocus"),
    FOOOCUS_FAST: ("Фото и рисунки", "Fooocus (быстро)"),
}
DEVICES = {mode: "CPU / GPU" if mode in MODELS or mode == FOOOCUS_FAST else "GPU" for mode in MODEL_LABELS}
SCALES = {mode: scale for mode, (_, scale) in MODELS.items()} | FOOOCUS_MODES
WORKSPACE_LABELS = {
    mode: f"{purpose} ×{format(SCALES[mode], 'g').replace('.', ',')} — {name} · {DEVICES[mode]}"
    for mode, (purpose, name) in MODEL_LABELS.items()
}
PURPOSE_GROUPS = {
    "Чёткие фото и иллюстрации": (
        DEFAULT, "Swin2SR Classical ×1,5", "Swin2SR Classical ×4", "Swin2SR Lightweight ×2",
    ),
    "Восстановление фотографий": ("Swin2SR RealWorld ×4", "Real-ESRGAN ×4 · фото"),
    "Сжатые JPEG": (NOMOSUNI, "Swin2SR Compressed ×4 · сжатый JPEG"),
    "Аниме и рисунки": ("Real-ESRGAN ×4 · аниме и рисунки",),
    "Фото и рисунки": ("Fooocus ×1,5", "Fooocus ×2", FOOOCUS_FAST),
}
GROUP_BY_LABEL = {
    WORKSPACE_LABELS[mode]: group for group, modes in PURPOSE_GROUPS.items()
    for mode in sorted(modes, key=SCALES.__getitem__)
}
LEGACY_MODE_BY_OPTION = {label: mode for mode, name in LEGACY_LABELS.items()
                         for label in (name, f"{name} · {DEVICES[mode]}")}
MODE_BY_OPTION = {**LEGACY_MODE_BY_OPTION, **{label: mode for mode, label in WORKSPACE_LABELS.items()}}
DESCRIPTIONS = {
    DEFAULT: "Для чётких PNG, иллюстраций и сгенерированных кадров, когда нужен размер вдвое больше.",
    "Swin2SR Classical ×1,5": "Для небольшого увеличения чёткого кадра под нужный размер.",
    "Swin2SR Classical ×4": "Для чистых исходников, когда нужен крупный результат, например для печати.",
    "Swin2SR Lightweight ×2": "Для чётких картинок и превью. Облегчённая модель для быстрого увеличения вдвое.",
    "Swin2SR RealWorld ×4": "Для небольших фото с шумом, лёгким размытием или следами сжатия.",
    "Real-ESRGAN ×4 · фото": "Для маленьких или слегка размытых фото. Восстанавливает видимые текстуры и края.",
    "Real-ESRGAN ×4 · аниме и рисунки": "Для аниме, комиксов и рисунков с чёткими контурами и ровными заливками.",
    NOMOSUNI: "Для фотографий и сжатых JPEG. Увеличивает вдвое и помогает сохранить естественное размытие фона.",
    "Swin2SR Compressed ×4 · сжатый JPEG": "Для JPEG с заметными следами сжатия, например квадратами и ореолами у границ.",
    "Fooocus ×1,5": "Для небольшого увеличения с дорисовкой деталей SDXL по запросу из вкладки «Создать».",
    "Fooocus ×2": "Для удвоения размера с дорисовкой деталей SDXL по запросу из вкладки «Создать».",
    FOOOCUS_FAST: "Для быстрого удвоения размера штатным апскейлером Fooocus без дорисовки SDXL.",
}


class UpscaleCancelled(Exception):
    """The selected upscale was stopped before publishing its result."""


def check_cancelled(cancelled):
    if cancelled():
        raise UpscaleCancelled()


class UpscaleEstimate:
    def __init__(self):
        self.first = None
        self.deadline = None

    def observe(self, completed, total):
        now = time.monotonic()
        if self.first is None:
            self.first = (completed, now)
        initial, started = self.first
        if completed >= total:
            self.deadline = None
        elif completed > initial and now > started:
            self.deadline = now + (now - started) * (total - completed) / (completed - initial)

    def caption(self, now):
        deadline = self.deadline
        if deadline is None:
            return 'Осталось — уточняется'
        remaining = max(1, deadline - now)
        return f'Осталось ≈ {remaining:.1f} с' if remaining < 60 else f'Осталось ≈ {duration(remaining)}'


@contextmanager
def classic_tile_progress(task, utils, *, estimate_tiles=False):
    previous = utils.PROGRESS_BAR_HOOK

    def report(done, total, preview=None):
        check_cancelled(lambda: bool(task.last_stop))
        if vram := getattr(task, 'upscale_vram', None):
            vram.sample()
        if estimate_tiles and (estimate := getattr(task, 'upscale_estimate', None)):
            estimate.observe(done, total)
        if task.upscale_model == FOOOCUS_FAST:
            task.yields.append(('tiles', (done, total)))
        else:
            task.yields.append(('upscale-stage', (8 + round(22 * done / total),
                                                f'Увеличение фрагментов · {done}/{total}')))
        if previous is not None:
            previous(done, total, preview)

    check_cancelled(lambda: bool(task.last_stop))
    utils.set_progress_bar_global_hook(report)
    try:
        yield
        check_cancelled(lambda: bool(task.last_stop))
    finally:
        utils.set_progress_bar_global_hook(previous)


def target_size(size, choice):
    scale = MODELS[choice][1]
    return tuple(math.ceil(side * scale) for side in size)


def tiled_device(device, mib):
    return device if device.type == 'cuda' and fits_vram(mib, GPU_PROFILE_GIB) else torch.device('cpu')


def result_metrics(task, size):
    vram = task.upscale_vram
    metrics = dict(seconds=time.monotonic() - task.generation_started,
                   device='CPU' if vram.device.type == 'cpu' else 'GPU')
    if size:
        metrics.update(width=size[0], height=size[1])
    if vram.total:
        metrics.update(peak_vram_bytes=vram.peak, total_vram_bytes=vram.total)
    return metrics


def progress_stage(flag, value):
    if flag == 'upscale-stage':
        return value
    if flag == 'tiles':
        done, total = value
        return 8 + round(86 * done / total), f'Увеличение фрагментов · {done}/{total}'
    if flag != 'preview':
        return None
    percent, title, _ = value
    if title.startswith('Sampling step '):
        step = title.partition(',')[0].removeprefix('Sampling step ')
        return min(94, percent), f'Доработка SDXL · шаг {step}'
    for prefix, stage in (
        ('Upscaling image', 'Увеличение изображения'),
        ('VAE encoding', 'Подготовка кадра для SDXL'),
        ('Moving model', 'Перенос модели на видеокарту'),
        ('Preparing task', 'Подготовка к доработке SDXL'),
        ('Checking for NSFW', 'Проверка результата'),
        ('Saving image', 'Сохранение изображения'),
    ):
        if title.startswith(prefix):
            return min(98, percent), stage
    return min(94, percent), 'Подготовка модели и запроса'


def reconstruct_swin(model, tensor):
    if model.config.upsampler != "pixelshuffle_aux":
        return model(tensor).reconstruction
    # The authors feed mean-centred RGB into the JPEG model's bicubic branch.
    # Transformers 4.42.4 feeds raw RGB there, which shifts the output colours.
    features = model.swin2sr(tensor)[0]
    mean, intensity = model.swin2sr.mean, model.swin2sr.img_range
    normalized = (tensor - mean) * intensity
    bicubic = torch.nn.functional.interpolate(normalized, scale_factor=model.config.upscale,
                                             mode="bicubic", align_corners=False)
    restored, _ = model.upsample(features, bicubic, *tensor.shape[-2:])
    return restored / intensity + mean


@torch.inference_mode()
def upscale(image, choice, device, report, cancelled=lambda: False, *, estimate=None):
    check_cancelled(cancelled)
    package, scale = MODELS[choice]
    tile_scale = math.ceil(scale)
    manifest, folder = flux_jobs.package(package)
    if not all((folder / f["path"]).is_file() and (folder / f["path"]).stat().st_size == f["bytes"]
               for f in manifest["files"]):
        raise ValueError(f"Установите пакет {package} по инструкции в README и повторите увеличение.")
    swin = package.startswith("swin2sr")
    if swin:
        from transformers import Swin2SRForImageSuperResolution
        model = Swin2SRForImageSuperResolution.from_pretrained(folder, local_files_only=True, use_safetensors=True)
    elif choice == NOMOSUNI:
        from safetensors.torch import load_file
        from span_upscale import NomosUniSPAN
        weight = next(f["path"] for f in manifest["files"] if f["path"].endswith(".safetensors"))
        model = NomosUniSPAN(load_file(folder / weight))
    else:
        from ldm_patched.pfn.architecture.RRDB import RRDBNet
        weight = next(f["path"] for f in manifest["files"] if f["path"].endswith(".pth"))
        state = torch.load(folder / weight, map_location="cpu", weights_only=True)
        model = RRDBNet(state.get("params_ema", state.get("params", state)))
    check_cancelled(cancelled)
    model.eval().to(device)
    source = image.convert("RGB")
    w, h = source.size
    result = Image.new("RGB", (w * tile_scale, h * tile_scale))
    tile, margin = 128, 32
    columns, rows = math.ceil(w / tile), math.ceil(h / tile)
    total = rows * columns
    if estimate is not None:
        estimate.observe(0, total)
    for row in range(rows):
        for column in range(columns):
            check_cancelled(cancelled)
            x, y = column * tile, row * tile
            right, bottom = min(x + tile, w), min(y + tile, h)
            left, top = max(x - margin, 0), max(y - margin, 0)
            patch = np.asarray(source.crop((left, top, min(right + margin, w), min(bottom + margin, h))))
            if swin:
                # Align to attention windows, including 1-pixel-wide source images.
                ph, pw = patch.shape[:2]
                patch = np.pad(patch, ((0, -ph % 8), (0, -pw % 8), (0, 0)), mode="edge")
            tensor = torch.from_numpy(patch.copy()).permute(2, 0, 1).unsqueeze(0).to(device, torch.float32) / 255
            pixels = reconstruct_swin(model, tensor) if swin else model(tensor)
            check_cancelled(cancelled)
            pixels = pixels[0, :, (y-top)*tile_scale:(bottom-top)*tile_scale, (x-left)*tile_scale:(right-left)*tile_scale]
            rgb = pixels.clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
            result.paste(Image.fromarray(rgb), (x * tile_scale, y * tile_scale))
            done = row * columns + column + 1
            if estimate is not None:
                estimate.observe(done, total)
            report(done, total)
    check_cancelled(cancelled)
    size = target_size(image.size, choice)
    if result.size != size:
        result = result.resize(size, Image.Resampling.LANCZOS)
    if "A" in image.getbands() or "transparency" in image.info:
        result.putalpha(image.convert("RGBA").getchannel("A").resize(result.size, Image.Resampling.LANCZOS))
    return result, {"model": choice, "scale": scale, "width": result.width, "height": result.height,
                    "revision": manifest["revision"]}
