"""Dispatch local text generators and FLUX edits from the Fooocus task queue."""

from datetime import datetime
import gc
from importlib.util import find_spec
import json
import os
import signal
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
import psutil
import uuid

from PIL import Image, PngImagePlugin
from installer import install


ROOT = install.ROOT
FLUX = "FLUX.2 Klein 4B"
SDXL = "SDXL (Fooocus)"
SPEED_STEPS = {"Speed": 2, "Quality": 4}
ZIMAGE = "Z-Image Turbo"
ZIMAGE_BASE = "Z-Image Base"
QWEN = "Qwen-Image-2512"
BOOGU = "Boogu Turbo FP8"
ERNIE = "ERNIE-Image-Turbo"
COMFY_ENGINES = {BOOGU: "boogu-turbo-fp8", ERNIE: "ernie-image-turbo"}
COMFY_VRAM = {BOOGU: 16, ERNIE: 24}
PACKAGES = {FLUX: "flux", ZIMAGE: "zimage", ZIMAGE_BASE: "zimage-base", QWEN: "qwen2512", **COMFY_ENGINES}
STEPS = {
    FLUX: SPEED_STEPS, ZIMAGE: {"Speed": 5, "Quality": 9},
    ZIMAGE_BASE: {"Speed": 28, "Quality": 50}, QWEN: {"Speed": 4, "Quality": 50},
    BOOGU: {"Speed": 4, "Quality": 4}, ERNIE: {"Speed": 8, "Quality": 8},
}


def package(name):
    manifest = install.manifest_for(name)
    return manifest, install.CACHE / (name + "-models") / manifest["revision"]


METADATA_KEY = "fooocus_flux"


def python_path():
    if os.name != 'nt':
        return Path(sys.executable)
    portable = ROOT / 'data/.cache/portable-runtime/Scripts/python.exe'
    legacy = ROOT / 'data/.cache/flux-env/Scripts/python.exe'
    return portable if portable.is_file() or not legacy.is_file() else legacy


def runtime_ready(packages=(), *, check_core=True):
    comfy = bool(install.COMFY_MODELS.intersection(packages))
    compact = bool(install.COMPACT.intersection(packages))
    if comfy and check_core and not (install.comfy_source() / 'comfy/sd.py').is_file():
        return False
    if os.name != 'nt':
        modules = ['diffusers', 'accelerate', 'peft']
        if compact:
            modules.append('gguf')
        if comfy:
            modules.extend(('comfy_aimdo', 'comfy_kitchen', 'torchaudio', 'torchsde', 'scipy', 'einops'))
        return all(find_spec(name) is not None for name in modules)
    python = python_path()
    site = python.parents[1] / 'Lib/site-packages'
    return (python.is_file() and (site / 'diffusers/__init__.py').is_file()
            and (not compact or (site / 'gguf/__init__.py').is_file())
            and (not comfy or (install.CACHE / 'comfy-runtime/ready.json').is_file()))


def required_packages(engine):
    name = PACKAGES[engine]
    return install.selection([name]) if name in install.COMPACT else [name]


def installed(engine=FLUX):
    packages = required_packages(engine)
    return runtime_ready(packages) and all(install.expected_size(path, item['bytes']) for name in packages
                                            for path, item in install.model_files(name, install.manifest_for(name)))


def prepare_request(task):
    from modules import constants
    from modules.sdxl_styles import apply_arrays, apply_style, fooocus_expansion, get_random_style, random_style_name
    from modules.util import apply_wildcards

    width, height = map(int, task.aspect_ratios_selection.replace("×", " ").split()[:2])
    steps = STEPS[task.generator][task.performance_selection.value]
    images = []
    for index in range(task.image_number):
        seed = (task.seed + (0 if task.disable_seed_increment else index)) % (constants.MAX_SEED + 1)
        rng = random.Random(seed)
        prompt = apply_arrays(apply_wildcards(task.prompt, rng, index, task.read_wildcards_in_order), index)
        applied, fragments = [], []
        has_prompt = False
        for selected in task.style_selections:
            style = get_random_style(rng) if selected == random_style_name else selected
            if style == fooocus_expansion:
                continue
            applied.append(style)
            positive, _, replaces = apply_style(style, prompt)
            has_prompt |= replaces
            fragments.extend(positive)
        if not has_prompt:
            fragments.insert(0, prompt)
        effective = "\n".join(dict.fromkeys(part.strip() for part in fragments if part.strip()))
        images.append({"seed": seed, "styles": applied, "effective_prompt": effective})
    return {"engine": task.generator, "width": width, "height": height, "steps": steps, "images": images}


def prepare_edit_request(task, source):
    with Image.open(source) as image:
        width, height = image.size
    return {"engine": FLUX, "source_image": str(source), "width": width, "height": height,
            "steps": SPEED_STEPS[task.performance_selection.value],
            "images": [{"seed": task.seed, "effective_prompt": task.prompt}]}


def save_result(source, root, fmt, metadata):
    now = datetime.now()
    folder = Path(root) / now.strftime("%Y-%m-%d")
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{now:%Y-%m-%d_%H-%M-%S}_{uuid.uuid4().hex[:12]}.{fmt}"
    temp = target.with_suffix(".tmp")
    encoded = json.dumps(metadata, ensure_ascii=True)
    try:
        with Image.open(source) as image:
            if fmt == "png":
                info = PngImagePlugin.PngInfo()
                info.add_text(METADATA_KEY, encoded)
                image.save(temp, format="PNG", pnginfo=info)
            else:
                info = Image.Exif()
                info[270] = METADATA_KEY + ":" + encoded
                image.save(temp, format={"jpeg": "JPEG", "webp": "WEBP"}[fmt], exif=info, quality=95)
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)
    return str(target)


def read_metadata(path):
    with Image.open(path) as image:
        encoded = image.info.get(METADATA_KEY)
        if not encoded:
            description = image.getexif().get(270, "")
            if not isinstance(description, str) or not description.startswith(METADATA_KEY + ":"):
                return None
            encoded = description[len(METADATA_KEY) + 1:]
        data = json.loads(encoded)
        return data if isinstance(data, dict) else None


def stop_process(process):
    # On Windows the venv python.exe can launch a second interpreter.
    if process.poll() is None:
        if os.name == 'nt':
            subprocess.run(['taskkill.exe', '/PID', str(process.pid), '/T', '/F'],
                           capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
        else:
            process.terminate()
    process.wait()


def run_task(task):
    import args_manager
    import output_history
    from modules import config
    from ldm_patched.modules import model_management

    engine = task.generator
    source_key = getattr(task, "source_key", None)
    editing = bool(source_key) and engine == FLUX
    manifest, model = package(PACKAGES[engine])
    if not installed(engine):
        raise RuntimeError(f"Установите локальный пакет {engine} по инструкции в README.")
    if task.last_stop == "stop":
        return
    task.yields.append(("preview", (1, f"{engine} · подготовка запроса", None)))
    if not editing:
        request = prepare_request(task)
    if engine == ZIMAGE_BASE or engine in COMFY_ENGINES:
        request["cuda_device"] = model_management.get_torch_device().index
    if engine in COMFY_ENGINES:
        request["comfy_minimum_gib"] = COMFY_VRAM[engine]
        request["comfy_weights"] = {Path(item["path"]).parts[0]: item["path"] for item in manifest["files"]
                                    if item["path"].endswith(".safetensors")}
    if engine == QWEN and task.performance_selection.value == "Speed":
        adapter_manifest, folder = package("qwen2512-lightning")
        adapter = folder / next(f["path"] for f in adapter_manifest["files"] if f["path"].endswith(".safetensors"))
        if not adapter.is_file():
            raise ValueError("Для Speed установите qwen2512-lightning или выберите Quality.")
        request["adapter"] = str(adapter)
        request["adapter_revision"] = adapter_manifest["revision"]
    if task.last_stop == "stop":
        return
    model_management.unload_all_models()
    gc.collect()
    model_management.soft_empty_cache(force=True)

    jobs = ROOT / "data/runtime/flux-jobs"
    jobs.mkdir(parents=True, exist_ok=True)
    hide_history = args_manager.args.disable_image_log
    outputs = config.temp_path if hide_history else config.path_outputs
    with tempfile.TemporaryDirectory(dir=jobs) as directory:
        job = Path(directory)
        original = None
        if editing:
            reference = output_history.frame_path(config.path_outputs, source_key)
            if task.edit_mask is not None:
                cropped_reference = job / "reference.png"
                original, mask, offset = output_history.prepare_masked_edit(reference, task.edit_mask, cropped_reference)
                reference = cropped_reference
            request = prepare_edit_request(task, reference)
        if PACKAGES[engine] in install.COMPACT:
            encoder_manifest, encoder = package(install.SHARED_ENCODER)
            encoder_weights = encoder / next(item['path'] for item in encoder_manifest['files'] if item['path'].endswith('.gguf'))
            request['gguf'] = {'encoder': str(encoder_weights),
                               'transformer': next(item['path'] for item in manifest['files'] if item['path'].endswith('.gguf'))}
            request['cuda_device'] = model_management.get_torch_device().index
        (job / "request.json").write_text(json.dumps(request), encoding="utf-8")
        ram = psutil.virtual_memory()
        minimum_available_ram = ram.available
        next_ram_sample = time.monotonic() + 1
        # Exiting the subprocess releases GPU allocations before the next job.
        with (job / "worker.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                [str(python_path()), '-u', str(ROOT / 'app/flux/infer.py'), str(job), str(model)],
                stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
            )
            status, last = {"image": 0, "progress": 2, "message": "Загрузка модели"}, None
            saved = set()
            try:
                while True:
                    done = process.poll() is not None
                    now = time.monotonic()
                    if not done and now >= next_ram_sample:
                        minimum_available_ram = min(minimum_available_ram, psutil.virtual_memory().available)
                        next_ram_sample = now + 1
                    if (job / "status.json").exists():
                        status = json.loads((job / "status.json").read_text(encoding="utf-8"))
                    if task.last_stop == "stop" and not done:
                        stop_process(process)
                        done = True
                    elif task.last_stop == "skip":
                        (job / f"skip-{status['image']}").touch()
                        task.last_stop = False
                    if status != last:
                        progress = max(2, status["progress"])
                        label = f"{engine} · {status['message']} · {status['image'] + 1}/{len(request['images'])}"
                        task.yields.append(("preview", (progress, label, None)))
                        last = status
                    for i, image in enumerate(request["images"]):
                        source = job / f"{i}.png"
                        if i in saved or not source.exists():
                            continue
                        metadata = {
                            "model": engine, "revision": manifest["revision"], "prompt": task.prompt,
                            "mode": task.performance_selection.value, "steps": request["steps"],
                            "width": request["width"], "height": request["height"], **image,
                            **json.loads((job / f"{i}.json").read_text(encoding="utf-8")),
                        }
                        if editing and task.last_stop:
                            continue
                        if original is not None:
                            output_history.merge_masked_file(source, original, mask, offset)
                            metadata["width"], metadata["height"] = original.size
                        if editing and hide_history:
                            with Image.open(source) as image:
                                task.results.append(output_history.save_working_frame(image, source_key))
                        elif editing:
                            target = Path(save_result(source, outputs, 'png', metadata))
                            try:
                                output_history.record_parent(outputs, target, source_key, 'flux2-klein-edit', task.prompt)
                            except (OSError, ValueError):
                                target.unlink(missing_ok=True)
                                raise
                            task.results.append(target.relative_to(Path(outputs)).as_posix())
                        else:
                            task.results.append(save_result(source, outputs, task.output_format, metadata))
                        saved.add(i)
                        task.yields.append(("results", task.results.copy()))
                    if done:
                        break
                    time.sleep(0.15)
            finally:
                if process.poll() is None:
                    stop_process(process)
        if process.returncode and task.last_stop != "stop":
            error_file = job / "error.json"
            try:
                message = json.loads(error_file.read_text(encoding="utf-8")).get("error")
            except (OSError, ValueError):
                message = None
            log_tail = (job / "worker.log").read_text(encoding="utf-8", errors="replace")[-8000:].strip()
            exit_status = f"Процесс генерации завершился с кодом {process.returncode}"
            if os.name == 'posix' and process.returncode == -signal.SIGKILL:
                exit_status += " (SIGKILL, принудительное завершение)"
            ram_status = f"Минимум доступной RAM: {minimum_available_ram / 1024**3:.1f} из {ram.total / 1024**3:.1f} ГБ."
            print(f"{engine} · {exit_status}. {ram_status}", file=sys.stderr, flush=True)
            if log_tail:
                print(log_tail, file=sys.stderr, flush=True)
                if not message:
                    message = f"Последняя строка журнала: {log_tail.splitlines()[-1]}"
            raise RuntimeError(f"{exit_status}. {ram_status}" + (f" {message}" if message else ""))
