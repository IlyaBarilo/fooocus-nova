"""Images in the original Fooocus output layout, including files without metadata."""

import json
import os
from pathlib import Path
import re
import tempfile
from uuid import uuid4

from PIL import Image, PngImagePlugin


DAY = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
FORMATS = {".png", ".jpg", ".jpeg", ".webp"}
WORKING_KEY = re.compile(r"working/[0-9a-f]{32}\.png")
working_directory = tempfile.TemporaryDirectory(prefix="fooocus-frames-")
working_origins = {}


def image_path(root, key):
    root = Path(root).resolve()
    if not isinstance(key, str):
        raise ValueError("Выберите изображение из истории.")
    parts = key.split("/")
    if len(parts) != 2 or not DAY.fullmatch(parts[0]) or Path(parts[1]).name != parts[1]:
        raise ValueError("Некорректная запись истории.")
    path = (root / key).resolve()
    if path.parent.parent != root or path.suffix.lower() not in FORMATS or not path.is_file():
        raise ValueError("Файл изображения недоступен. Обновите историю.")
    return path


def is_history_entry(path):
    sidecar = path.with_suffix(path.suffix + '.history.json')
    try:
        metadata = json.loads(sidecar.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return True
    return not isinstance(metadata, dict) or metadata.get('operation') != 'remove-object'


def list_images(root, *, before=None):
    root = Path(root).resolve()
    if not root.is_dir():
        return []
    images = []
    for day in root.iterdir():
        if (DAY.fullmatch(day.name) and (before is None or day.name < before)
                and day.is_dir() and day.resolve() == day):
            for path in day.iterdir():
                if (path.suffix.lower() in FORMATS and path.is_file() and path.resolve().parent == day
                        and is_history_entry(path)):
                    images.append(path.relative_to(root).as_posix())
    return sorted(images, reverse=True)


def frame_path(root, key):
    if isinstance(key, str) and WORKING_KEY.fullmatch(key):
        path = Path(working_directory.name) / key.split("/")[1]
        if not path.is_file():
            raise ValueError("Рабочий кадр недоступен. Выберите изображение из истории.")
        return path
    return image_path(root, key)


def save_working_frame(image, parent):
    key = f"working/{uuid4().hex}.png"
    path = Path(working_directory.name) / key.split("/")[1]
    try:
        image.save(path, format="PNG")
    except Exception:
        path.unlink(missing_ok=True)
        raise
    working_origins[key] = working_origins.get(parent, parent)
    return key


def history_origin(key):
    return working_origins.get(key, key) if isinstance(key, str) else key


def matching_parent(root, key, pixels):
    if not key or pixels is None:
        return None
    try:
        path = frame_path(root, key)
        with Image.open(path) as original:
            current = Image.fromarray(pixels).convert("RGB")
            if original.size == current.size and original.convert("RGB").tobytes() == current.tobytes():
                return key
    except (OSError, ValueError):
        return None
    return None


def load_for_brush(root, key):
    with Image.open(frame_path(root, key)) as source:
        return source.convert("RGB")


def load_edit_source(path):
    with Image.open(path) as image:
        return image.convert("RGBA" if image.has_transparency_data else "RGB")


def prepare_masked_edit(source, mask, reference):
    original = load_edit_source(source)
    bounds = mask.getbbox()
    if mask.size != original.size or bounds is None:
        raise ValueError("Выделение не соответствует исходному кадру.")
    left, top, right, bottom = bounds
    padding = max(64, max(right - left, bottom - top) // 2)
    crop = (max(0, left - padding), max(0, top - padding),
            min(original.width, right + padding), min(original.height, bottom + padding))
    original.crop(crop).save(reference)
    return original, mask.crop(crop), crop[:2]


def merge_masked_file(result, original, mask, offset):
    metadata = PngImagePlugin.PngInfo()
    with Image.open(result) as image:
        original.paste(image, offset, mask)
        for key, value in image.text.items():
            metadata.add_text(key, value)
    original.save(result, pnginfo=metadata)


def record_parent(root, child, parent, operation="sdxl-inpaint", instruction=None, details=None):
    root = Path(root).resolve()
    path = Path(child).resolve()
    if not path.is_relative_to(root):
        return
    path = image_path(root, path.relative_to(root).as_posix())
    destination = path.with_suffix(path.suffix + ".history.json")
    data = json.loads(destination.read_text(encoding="utf-8")) if destination.is_file() else {}
    data.update(parent=history_origin(parent), operation=operation)
    if details:
        data.update(details)
    if instruction:
        data["instruction"] = instruction
    output = tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False)
    temporary = Path(output.name)
    try:
        with output:
            json.dump(data, output, ensure_ascii=False)
            output.write("\n")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
