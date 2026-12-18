"""Run the classic interface and verify optional local SDXL assets."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from urllib.parse import quote, urlparse
from urllib.request import build_opener, ProxyHandler
import webbrowser


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
from installer import desktop_session
from installer.install import CACHE, prepare_fooocus_source

MANIFEST = json.loads((HERE / "assets.json").read_text(encoding="utf-8"))


def verify_assets(full_hash):
    problems = []
    for asset in MANIFEST["reference_files"]:
        path = CACHE / "sdxl-local" / asset["path"]
        if not path.is_file():
            problems.append(f"Missing: {path}")
        elif path.stat().st_size != asset["bytes"]:
            problems.append(f"Unexpected size: {path}")
        elif full_hash:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != asset["sha256"]:
                problems.append(f"SHA-256 mismatch: {path}")
    return problems


def local_weight(url, *, model_dir, progress=True, file_name=None):
    name = file_name or Path(urlparse(url).path).name
    path = Path(model_dir, name).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Local reference requires {path}")
    return str(path)


def open_running_project(port):
    address = f"http://127.0.0.1:{port}"
    try:
        with build_opener(ProxyHandler({})).open(address + "/config", timeout=2) as response:
            config = json.load(response)
    except (OSError, ValueError):
        return False
    if not isinstance(config, dict) or not str(config.get("title", "")).startswith("Fooocus "):
        return False
    labels = [component["props"].get("label") for component in config.get("components", []) if
              isinstance(component, dict) and isinstance(component.get("props"), dict)]
    if "Сохранённое изображение" not in labels:
        return False
    webbrowser.open(address)
    return True


def run(source, port, open_browser):
    from app.classic import hardware_debug

    if hardware_debug.ACTIVE.cpu_only:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    sys.pycache_prefix = str(ROOT / "data/.cache/pycache")
    reference_state = ROOT / "data/.cache" / "reference"
    reference_state.mkdir(parents=True, exist_ok=True)
    profile = "classic"
    outputs = ROOT / "data/outputs" / profile
    public = outputs / "_ui"
    desktop_session.startup_status('Подготовка ресурсов интерфейса...')
    for folder in ("javascript", "css", "sdxl_styles/samples"):
        shutil.copytree(source / folder, public / folder, dirs_exist_ok=True)
    os.environ.update({
        "config_path": str(HERE / "config.json"),
        "config_example_path": str(reference_state / "config-example.txt"),
        "HF_HOME": str(reference_state / "huggingface"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "GRADIO_ANALYTICS_ENABLED": "False",
        "GRADIO_TEMP_DIR": str(ROOT / "data/runtime" / profile / "temp"),
        "MPLCONFIGDIR": str(reference_state / "matplotlib"),
        "PIP_NO_INDEX": "1",
        "PYTHONPYCACHEPREFIX": sys.pycache_prefix,
    })
    sys.path.insert(0, str(source))
    sys.path.insert(0, str(ROOT))
    classic = ROOT / "app/classic"
    sys.path.insert(0, str(classic))
    import modules
    modules.__path__.insert(0, str(classic / "modules"))
    os.chdir(source)
    sys.argv = [
        "launch.py", "--disable-preset-download", "--disable-preset-selection",
        "--disable-analytics", "--listen", "127.0.0.1",
        "--port", str(port), "--output-path", str(outputs),
        "--temp-path", str(ROOT / "data/runtime" / profile / "temp"),
    ]
    if not open_browser:
        sys.argv.append("--disable-in-browser")
    desktop_session.startup_status('Загрузка PyTorch и определение устройства CPU / GPU...')
    import torch
    if hardware_debug.ACTIVE.cpu_only or not torch.cuda.is_available():
        sys.argv.append("--always-cpu")
    from modules import model_loader
    model_loader.load_file_from_url = local_weight
    # Gradio excludes hidden directories from file serving. Expose only the
    # original browser assets under the existing output allowlist.
    desktop_session.startup_status('Загрузка Gradio и построение интерфейса...')
    from modules import ui_gradio_extensions

    def public_webpath(filename):
        relative = Path(filename).resolve().relative_to(source)
        path = public / relative
        return "file=" + quote(path.as_posix(), safe="/:") + "?" + str(path.stat().st_mtime_ns)

    ui_gradio_extensions.webpath = public_webpath
    from modules import config
    import sdxl_checkpoints
    local_models = ROOT / 'data/.cache/sdxl-local'
    imported_checkpoints = local_models / 'checkpoints'
    sdxl_checkpoints.LOCAL.mkdir(parents=True, exist_ok=True)
    imported_checkpoints.mkdir(parents=True, exist_ok=True)
    config.paths_checkpoints[:] = [str(sdxl_checkpoints.LOCAL), str(imported_checkpoints)]
    config.path_vae_approx = str(local_models / 'vae_approx')
    config.path_inpaint = str(local_models / 'inpaint')
    config.path_upscale_models = str(local_models / 'upscale_models')
    config.update_files()
    os.environ["U2NET_HOME"] = config.path_inpaint
    import webui


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["check", "run"])
    parser.add_argument("--full-hash", action="store_true", help="Read and hash all reference weights")
    parser.add_argument("--port", type=int, default=7865)
    parser.add_argument("--project-ui", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--open-browser", action=argparse.BooleanOptionalAction, default=False,
                        help="Open the local interface at startup")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    if args.command == "run" and not desktop_session.admit_server():
        return
    if args.command == "run" and args.open_browser and open_running_project(args.port):
        return
    if args.command == "check":
        errors = verify_assets(args.full_hash)
        if errors:
            parser.exit(1, '\n'.join(errors) + '\n')
        print(f"Reference weights OK ({len(MANIFEST['reference_files'])} files).", flush=True)
    if args.command == "run":
        desktop_session.startup_status('Подготовка файлов программы...')
        run(prepare_fooocus_source(), args.port, args.open_browser)


if __name__ == "__main__":
    main()
