"""Local Fooocus checkpoint selection, shared by Generate and history inpaint."""
import json
import os
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
LOCAL = ROOT / "local" / "models" / "checkpoints"
PREFERENCE = ROOT / "local" / "runtime" / "classic" / "sdxl-checkpoint.json"


def choices(config):
    return list(dict.fromkeys(name for name in config.model_filenames
                              if name.lower().endswith((".safetensors", ".ckpt", ".pth", ".bin"))))


def selected(config, current=None):
    names = choices(config)
    if current in names:
        return current
    try:
        saved = json.loads(PREFERENCE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = None
    for candidate in (saved, config.default_base_model_name):
        if candidate in names:
            return candidate
    return next(iter(names), None)


def remember(config, name):
    if name not in choices(config):
        return
    PREFERENCE.parent.mkdir(parents=True, exist_ok=True)
    temp = PREFERENCE.with_name(uuid4().hex + ".tmp")
    temp.write_text(json.dumps(name, ensure_ascii=False), encoding="utf-8")
    os.replace(temp, PREFERENCE)


def checkpoint_path(config, name):
    if name in choices(config):
        for folder in config.paths_checkpoints:
            path = Path(folder) / name
            if path.is_file():
                return path
    return None


def available(config, name):
    return checkpoint_path(config, name) is not None
