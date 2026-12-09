"""History edits executed by the original Fooocus FIFO worker."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import uuid
from datetime import datetime

import cv2
import numpy as np
from PIL import Image

import flux_jobs
import history_upscale
import lama_cuda
import output_history
from generation_status import VramUsage

QWEN = "Изменить словами"
REMOVE = "Удалить объект"
AUTO_MODEL = "Авто"
BIG_LAMA = "Big-LaMa ONNX"
BIG_LAMA_CUDA = "Big-LaMa ONNX (CUDA)"
TELEA = "OpenCV Telea"
TELEA_RADIUS = 5
MANIFEST, MODEL = flux_jobs.package("qwen")
LIGHTNING, LIGHTNING_DIR = flux_jobs.package("qwen-lightning")
ADAPTER = LIGHTNING_DIR / next(f["path"] for f in LIGHTNING["files"] if f["path"].endswith(".safetensors"))
LAMA = flux_jobs.package("lama")[1] / "lama_fp32.onnx"


def lama_fill(pixels, mask, *, device_index=None):
    x, y, w, h = cv2.boundingRect(mask)
    padding = max(64, max(w, h) // 2)
    left, top = max(0, x - padding), max(0, y - padding)
    crop = pixels[top:y+h+padding, left:x+w+padding]
    region = mask[top:y+h+padding, left:x+w+padding]
    height, width = region.shape
    scale = 512 / max(height, width)
    size = max(1, round(width * scale)), max(1, round(height * scale))
    small = cv2.resize(crop, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    small_mask = cv2.resize(region.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    image = cv2.copyMakeBorder(small, 0, 512-size[1], 0, 512-size[0], cv2.BORDER_REPLICATE)
    binary = cv2.copyMakeBorder(small_mask, 0, 512-size[1], 0, 512-size[0], cv2.BORDER_REPLICATE)
    inputs = {"image": image.transpose(2, 0, 1)[None].astype(np.float32) / 255,
              "mask": (binary > 0)[None, None].astype(np.float32)}
    if device_index is None:
        import onnxruntime as ort
        session = ort.InferenceSession(str(LAMA), providers=["CPUExecutionProvider"])
        prediction = session.run(None, inputs)[0]
    else:
        prediction = lama_cuda.predict(LAMA, inputs, device_index)
    patch = prediction[0].transpose(1, 2, 0)[:size[1], :size[0]].clip(0, 255).astype(np.uint8)
    restored = pixels.copy()
    view = restored[top:top+height, left:left+width]
    view[region > 0] = cv2.resize(patch, (width, height))[region > 0]
    return Image.fromarray(restored)


def removal_model(choice):
    if choice == AUTO_MODEL:
        return BIG_LAMA if LAMA.is_file() else TELEA
    if choice in (BIG_LAMA, BIG_LAMA_CUDA) and not LAMA.is_file():
        raise ValueError('Установите веса Big-LaMa или выберите OpenCV Telea.')
    if choice not in (BIG_LAMA, BIG_LAMA_CUDA, TELEA):
        raise ValueError('Выберите модель удаления в настройках.')
    return choice


def remove_object(source, sketch, model=AUTO_MODEL, radius=TELEA_RADIUS, *, device_index=None):
    if not isinstance(sketch, dict) or sketch.get("mask") is None:
        raise ValueError("Закрасьте объект кистью.")
    pixels = np.asarray(source.convert("RGB"))
    if not np.array_equal(pixels, sketch["image"]):
        raise ValueError("Кадр изменился. Откройте его из истории ещё раз.")
    mask = np.asarray(Image.fromarray(sketch["mask"]).convert("L"))
    if mask.shape != pixels.shape[:2] or not mask.any() or mask.all():
        raise ValueError("Закрасьте объект и оставьте видимой часть фона.")
    model = removal_model(model)
    if model == BIG_LAMA:
        return lama_fill(pixels, mask)
    if model == BIG_LAMA_CUDA:
        if device_index is None:
            raise ValueError(lama_cuda.ERROR)
        return lama_fill(pixels, mask, device_index=device_index)
    restored = cv2.inpaint(pixels, mask, radius, cv2.INPAINT_TELEA)
    return Image.fromarray(restored)


def run(task):
    from modules import config
    root = Path(config.path_outputs)
    source = output_history.frame_path(root, task.source_key)
    if task.generator == REMOVE:
        device_index = None
        if task.removal_model == BIG_LAMA_CUDA:
            from ldm_patched.modules import model_management
            device_index = model_management.get_torch_device().index
            model_management.unload_all_models()
            model_management.soft_empty_cache(force=True)
        with Image.open(source) as image:
            task.yields.append(('preview', (25, 'Обработка выделения', None)))
            try:
                result = remove_object(image, task.sketch, task.removal_model, task.removal_radius, device_index=device_index)
            except lama_cuda.Unavailable:
                if not getattr(task, 'removal_automatic', False):
                    raise
                task.removal_model = BIG_LAMA
                task.yields.append(('preview', (25, 'Переход с CUDA на CPU', None)))
                result = remove_object(image, task.sketch, BIG_LAMA, task.removal_radius)
        task.yields.append(('preview', (90, 'Обновление кадра', None)))
        task.results.append(output_history.save_working_frame(result, task.source_key))
        return
    with tempfile.TemporaryDirectory(dir=root) as directory:
        job = Path(directory)
        result = job / "result.png"
        details = None
        if task.generator == history_upscale.ACTION:
            from ldm_patched.modules import model_management
            device = history_upscale.tiled_device(model_management.get_torch_device(), model_management.total_vram)
            task.upscale_vram = VramUsage(device)
            task.yields.append(('upscale-stage', (3, 'Загрузка модели на GPU' if device.type == 'cuda' else 'Загрузка модели на CPU')))
            model_management.unload_all_models()
            model_management.soft_empty_cache(force=True)
            def progress(done, total):
                task.upscale_vram.sample()
                task.yields.append(("tiles", (done, total)))
            with Image.open(source) as image:
                try:
                    enlarged, details = history_upscale.upscale(
                        image, task.upscale_model, device, progress,
                        cancelled=lambda: bool(task.last_stop), estimate=getattr(task, 'upscale_estimate', None))
                except history_upscale.UpscaleCancelled:
                    return
                task.yields.append(('upscale-stage', (96, 'Сохранение изображения')))
                enlarged.save(result)
            operation = "upscale"
        else:
            task.yields.append(('preview', (10, 'Qwen-Image-Edit-2511 · Загрузка модели', None)))
            if not all((MODEL / f["path"]).is_file() for f in MANIFEST["files"]):
                raise ValueError("Для правки словами установите Qwen по инструкции в README.")
            from ldm_patched.modules import model_management
            model_management.unload_all_models()
            model_management.soft_empty_cache(force=True)
            reference = source
            if task.edit_mask is not None:
                reference = job / "reference.png"
                original, mask, offset = output_history.prepare_masked_edit(source, task.edit_mask, reference)
            (job / "instruction.txt").write_text(task.instruction, encoding="utf-8")
            args = [str(flux_jobs.python_path()), str(flux_jobs.ROOT / 'app/qwen/infer.py'), str(MODEL), str(reference), str(job)]
            if task.edit_steps == 4:
                if not ADAPTER.is_file():
                    raise ValueError("Для Speed установите пакет Qwen Lightning или выберите Quality.")
                args.append(str(ADAPTER))
            with (job / "worker.log").open("w") as log:
                process = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT,
                                           creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                try:
                    last_step = ""
                    while process.poll() is None:
                        if task.last_stop:
                            return
                        step_file = job / "step.txt"
                        if step_file.exists():
                            step = step_file.read_text(encoding="ascii")
                            if step.isdigit() and step != last_step:
                                task.yields.append(("progress", int(step)))
                                last_step = step
                        time.sleep(0.2)
                finally:
                    if process.poll() is None:
                        flux_jobs.stop_process(process)
            if process.returncode:
                raise RuntimeError((job / "worker.log").read_text(errors="replace")[-1400:])
            if task.edit_mask is not None and not task.last_stop:
                output_history.merge_masked_file(result, original, mask, offset)
            operation = "qwen-image-edit-2511-lightning" if task.edit_steps == 4 else "qwen-image-edit-2511"
        if task.last_stop:
            return
        now = datetime.now()
        day = root / now.strftime("%Y-%m-%d")
        day.mkdir(exist_ok=True)
        target = day / f"{now:%Y-%m-%d_%H-%M-%S}_{uuid.uuid4().hex[:12]}.png"
        os.replace(result, target)
        try:
            if operation == 'upscale':
                task.upscale_result = history_upscale.result_metrics(task, (enlarged.width, enlarged.height))
                details['upscale'] = task.upscale_result
            output_history.record_parent(root, target, task.source_key, operation, task.instruction, details)
        except Exception:
            target.unlink()
            raise
        task.results.append(target.relative_to(root).as_posix())
