"""Install pinned model packages, or prepare the same files for offline use and GitHub Releases."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from urllib.parse import quote
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = ROOT / "data/.cache"
GIB = 1024**3
BUFFER = 4 * 1024**2
COMFY_MODELS = {"boogu-turbo-fp8", "ernie-image-turbo"}
MODERN = {"flux", "qwen", "qwen2512", "zimage", "zimage-base"} | COMFY_MODELS
SHARED_ENCODER = "qwen3-4b-gguf"
COMPACT = {"flux", "zimage"}
DEPENDENCIES = {"qwen": "qwen-lightning", "qwen2512": "qwen2512-lightning",
                **dict.fromkeys(COMPACT, SHARED_ENCODER)}
CATALOG = json.loads((HERE / "catalog.json").read_text(encoding="utf-8"))
RUNTIME = json.loads((HERE / "runtime.json").read_text())
CLASSIC_RUNTIME = json.loads((HERE / "classic-runtime.json").read_text(encoding="utf-8"))
REFERENCE = json.loads((ROOT / "devtools/reference/assets.json").read_text())
SDXL_DOWNLOAD = REFERENCE["sdxl_download"]
SDXL_FILE = SDXL_DOWNLOAD["file"]
SDXL_NAME = SDXL_DOWNLOAD["name"]
SDXL_SELECTION = "juggernaut-xl-v8"
PARTS = json.loads((HERE / "parts.json").read_text())


class DownloadCancelled(Exception):
    """The application asked to stop a download."""


def selection(names, *, exact=False):
    names = list(CATALOG) if names == ["all"] else names
    allowed = CATALOG.keys() | DEPENDENCIES.values() if exact else CATALOG.keys()
    invalid = set(names) - allowed
    if invalid or not names:
        raise ValueError(f"Unknown or empty selection: {invalid}")
    if exact:
        return list(dict.fromkeys(names))
    return list(dict.fromkeys(pkg for name in names for pkg in (name, DEPENDENCIES.get(name)) if pkg))


def manifest_path(package):
    return ROOT / "manifests" / package / "model.json"


def manifest_for(package):
    return json.loads(manifest_path(package).read_text(encoding="utf-8"))


def model_size(packages):
    return sum({item["sha256"]: item["bytes"] for pkg in packages
                for item in manifest_for(pkg)["files"]}.values())


@contextmanager
def installation_lock():
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE / ".installer.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError("Модели уже устанавливаются. Дождитесь окончания и повторите попытку.") from error
        yield


def matches(path, size, digest, progress=None):
    if not path.is_file() or path.stat().st_size != size:
        return False
    if digest is None:
        return True
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(BUFFER), b""):
            h.update(block)
            if progress:
                progress(stream.tell())
    return h.hexdigest() == digest


def curl_status(args, part, transfer):
    if transfer is None:
        return subprocess.run(args).returncode
    with subprocess.Popen(args) as process:
        try:
            while True:
                transfer(part.stat().st_size if part.is_file() else 0)
                try:
                    return process.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass
        except DownloadCancelled:
            if process.poll() is None:
                process.terminate()
            process.wait()
            # Report the bytes left on disk after curl has stopped writing.
            transfer(part.stat().st_size if part.is_file() else 0)
            raise
        finally:
            if process.poll() is None:
                process.terminate()


def download(url, target, size, digest, transfer=None, *, verify_progress=None):
    if matches(target, size, digest, progress=verify_progress):
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    if part.exists() and part.stat().st_size >= size and not matches(part, size, digest, progress=verify_progress):
        part.unlink()
    if not part.exists() or part.stat().st_size != size:
        print(f"Downloading {target.name} ({size / 1024**2:.1f} MiB)", flush=True)
        cmd = ["curl.exe" if os.name == 'nt' else "curl", "--fail", "--location", "--show-error",
               "--progress-bar" if sys.stderr.isatty() else "--silent",
               "--retry", "4", "--connect-timeout", "30",
               "--output", str(part)]
        result = curl_status(cmd + ["--continue-at", "-", url], part, transfer)
        if result == 33:  # Source does not support a Range request.
            result = curl_status(cmd + [url], part, transfer)
        if result:
            raise OSError(f"Загрузка прервана ({result}): {url}. Повторите запуск для продолжения.")
    if not matches(part, size, digest, progress=verify_progress):
        part.unlink(missing_ok=True)
        raise ValueError(f"SHA-256 mismatch: {url}")
    os.replace(part, target)
    if transfer:
        transfer(size)


def chunks(item):
    size, digest = item["bytes"], item["sha256"]
    count = max(1, (size + GIB - 1) // GIB)
    hashes = PARTS.get(digest, [None] * count) if size > GIB else [digest]
    if len(hashes) != count:
        raise ValueError(f"Bad chunk catalog for {digest}")
    return [(min(GIB, size - i * GIB), sha) for i, sha in enumerate(hashes)]


def asset(sha):
    return "sha256-" + sha + ".bin"


def part_assets(item):
    for index, (size, sha) in enumerate(chunks(item), start=1):
        # When upstream publishes only the whole-file hash, use it to identify
        # numbered parts and verify the assembled file against the pinned hash.
        name = asset(sha) if sha else f"sha256-{item['sha256']}.part{index:03d}.bin"
        yield name, size, sha


def model_file_names(item):
    return Path(item['path']).name, asset(item['sha256'])


class ModelDirectory:
    """Look up files by name and size after trying the standard package paths."""

    def __init__(self, folder, items, check_cancelled=None):
        self.folder = folder
        self.keys = set()
        for item in items:
            if 'path' in item:
                self.keys.update((name.casefold(), item['bytes']) for name in model_file_names(item))
            self.keys.update((name.casefold(), size) for name, size, _ in part_assets(item))
        self.check_cancelled = check_cancelled
        self.index = None

    def scan(self, *, strict_root=False):
        names = {name for name, _ in self.keys}
        index = {}
        pending = [self.folder]
        while pending:
            directory = pending.pop()
            if self.check_cancelled:
                self.check_cancelled()
            try:
                with os.scandir(directory) as entries:
                    for number, entry in enumerate(entries):
                        if self.check_cancelled and number % 128 == 0:
                            self.check_cancelled()
                        try:
                            if entry.is_dir(follow_symlinks=False):
                                if os.name == 'nt':
                                    attributes = entry.stat(follow_symlinks=False)
                                    if getattr(attributes, 'st_reparse_tag', 0) == stat.IO_REPARSE_TAG_MOUNT_POINT:
                                        continue
                                pending.append(Path(entry.path))
                            else:
                                name = entry.name.casefold()
                                if name in names and entry.is_file(follow_symlinks=False):
                                    key = (name, entry.stat(follow_symlinks=False).st_size)
                                    if key in self.keys:
                                        index.setdefault(key, []).append(Path(entry.path))
                        except OSError:
                            continue
            except OSError:
                if strict_root and directory == self.folder:
                    raise
                continue
        return index

    def candidates(self, preferred, names, size, report):
        for path in preferred:
            if expected_size(path, size):
                yield path
        if self.index is None:
            if report:
                report('Поиск в каталоге')
            self.index = self.scan()
        for name in dict.fromkeys(name.casefold() for name in names):
            for path in self.index.get((name, size), ()):
                if path not in preferred:
                    yield path


def mirror_base(address):
    if not address:
        return ""
    if not re.fullmatch(r"https://github\.com/[\w.-]+/[\w.-]+/releases/(?:tag|download)/[\w.-]+", address):
        raise ValueError("Укажите HTTPS-ссылку на конкретный GitHub Release, например https://github.com/OWNER/REPO/releases/tag/TAG")
    if any(segment in (".", "..") for segment in address.split("/")):
        raise ValueError("Invalid release path")
    return address.replace("/releases/tag/", "/releases/download/")


def copy_stream(source, out, transfer=None, offset=0, digest=None):
    if transfer is None and digest is None:
        shutil.copyfileobj(source, out, BUFFER)
        return
    for block in iter(lambda: source.read(BUFFER), b''):
        out.write(block)
        offset += len(block)
        if digest is not None:
            digest.update(block)
        if transfer:
            transfer(offset)


def copy_verified(src, dst, size, sha, transfer=None):
    if not src.is_file() or src.stat().st_size != size:
        raise ValueError(f"Missing or damaged: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".copying")
    try:
        digest = hashlib.sha256() if sha is not None else None
        with src.open('rb') as source, tmp.open('wb') as out:
            copy_stream(source, out, transfer, digest=digest)
            actual_size = out.tell()
        if actual_size != size or (digest is not None and digest.hexdigest() != sha):
            raise ValueError(f"Missing or damaged: {src}")
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def assemble(target, item, offline, release, report=None, *, local_models=None):
    if offline and local_models is None:
        local_models = ModelDirectory(offline, (item,))
    print(f"Installing {target.name} ({item['bytes'] / 1024**2:.1f} MiB)", flush=True)
    temp = target.with_name(target.name + ".assembling")
    cached = []
    try:
        with temp.open("wb") as out:
            for filename, size, sha in part_assets(item):
                offset = out.tell()
                part = None
                if local_models:
                    preferred = (offline / 'assets' / filename, offline / filename)
                    part = next((candidate for candidate in local_models.candidates(preferred, (filename,), size, report)
                                 if matches(candidate, size, sha)), None)
                if part is not None:
                    transfer = report('Каталог') if report else None
                elif release:
                    part = CACHE / "installer-downloads" / filename
                    transfer = report('GitHub Releases') if report else None
                    args = (release + '/' + filename, part, size, sha)
                    if transfer:
                        download(*args, transfer=lambda count: transfer(offset + count))
                    else:
                        download(*args)
                    cached.append(part)
                else:
                    raise ValueError(f"В каталоге отсутствует или повреждена часть {filename}.")
                with part.open("rb") as source:
                    copy_stream(source, out, transfer, offset)
        if not matches(temp, item["bytes"], item["sha256"]):
            for path in cached:
                path.unlink(missing_ok=True)
            raise ValueError(f"Reassembled file failed verification: {target}")
        os.replace(temp, target)
        for path in cached:
            path.unlink(missing_ok=True)
    finally:
        temp.unlink(missing_ok=True)


def export_parts(target, item, folder):
    folder.mkdir(parents=True, exist_ok=True)
    with target.open("rb") as src:
        for filename, size, sha in part_assets(item):
            dst = folder / filename
            if sha is not None and matches(dst, size, sha):
                src.seek(size, 1)
                continue
            out = tempfile.NamedTemporaryFile(dir=folder, delete=False)
            temp = Path(out.name)
            try:
                with out:
                    left = size
                    while left:
                        block = src.read(min(left, BUFFER))
                        if not block:
                            raise ValueError(f"Short source: {target}")
                        out.write(block)
                        left -= len(block)
                if not matches(temp, size, sha):
                    raise ValueError(f"Wrong part for {target}")
                os.replace(temp, dst)
            finally:
                temp.unlink(missing_ok=True)


def fetch_model(pkg, manifest, item, target, folder, release, official, report, *, local_models=None):
    size, sha = item['bytes'], item['sha256']
    if folder:
        if local_models is None:
            local_models = ModelDirectory(folder, (item,))
        cache_path = target.relative_to(CACHE)
        preferred = (folder / cache_path, folder / 'data/.cache' / cache_path, folder / 'local/.cache' / cache_path,
                     folder / '.cache' / cache_path, folder / pkg / item['path'])
        for path in local_models.candidates(preferred, model_file_names(item), size, report):
            transfer = report('Каталог') if report else None
            try:
                copy_verified(path, target, size, sha, transfer)
                return
            except ValueError:
                continue
    if folder or release:
        try:
            try:
                assemble(target, item, folder, release, report, local_models=local_models)
            except ValueError:
                if not (folder and release and size > GIB and sha not in PARTS):
                    raise
                assemble(target, item, None, release, report)
            return
        except (ValueError, OSError, subprocess.SubprocessError) as error:
            if not official:
                raise
            if isinstance(error, OSError) and error.errno is not None:
                raise
    if not official:
        raise ValueError("Укажите каталог моделей или релиз GitHub либо включите источники проектов.")
    transfer = report('Источник проекта') if report else None
    source = item.get('source', manifest)
    url = f"https://huggingface.co/{source['repository']}/resolve/{source['revision']}/{quote(item['path'])}"
    if transfer:
        download(url, target, size, sha, transfer=transfer)
    else:
        download(url, target, size, sha)


def expected_size(path, size):
    try:
        return path.is_file() and path.stat().st_size == size
    except OSError:
        return False


def model_files(package, manifest):
    folder = CACHE / (package + '-models') / manifest['revision']
    return [(folder / item['path'], item) for item in manifest['files']]


def install_models(packages, offline, release, bundle, *, official=None, progress=None, missing_only=False, check_cancelled=None):
    if official is None:
        official = not (offline or release)
    if offline and not offline.is_dir():
        if not (release or official):
            raise ValueError(f"Каталог моделей недоступен: {offline}")
        offline = None
    known = {}
    manifests = {pkg: manifest_for(pkg) for pkg in packages}
    targets = {pkg: model_files(pkg, manifest) for pkg, manifest in manifests.items()}
    local_models = ModelDirectory(offline, (item for files in targets.values() for _, item in files),
                                  check_cancelled) if offline else None
    total = sum(len(files) for files in targets.values())
    available = {item['sha256']: path for files in targets.values() for path, item in files
                 if expected_size(path, item['bytes'])}
    pending = {item['sha256']: item['bytes'] for files in targets.values() for path, item in files
               if item['sha256'] not in available or (bundle and not expected_size(path, item['bytes']))}
    total_bytes = sum(pending.values())
    completed_bytes = 0
    index = 0
    for pkg, manifest in manifests.items():
        print("Package", pkg, flush=True)
        label = CATALOG.get(pkg, pkg).removesuffix(' + Lightning')
        for target, f in targets[pkg]:
            index += 1
            size, sha = f['bytes'], f['sha256']
            def report(stage):
                def transferred(count):
                    done = completed_bytes + min(count, pending.get(sha, 0))
                    progress(index, total, label, f['path'], stage, count, size, done, total_bytes)
                transferred(0)
                return transferred

            verify = report('Проверка') if progress else None
            target.parent.mkdir(parents=True, exist_ok=True)
            valid = expected_size(target, size) if missing_only else matches(target, size, sha, verify)
            if not valid:
                cached = available.get(sha)
                if not bundle and sha not in known and cached is not None and cached != target:
                    if missing_only or matches(cached, size, sha, verify):
                        known[sha] = cached
                if sha in known:
                    tmp = target.with_name(target.name + ".link")
                    tmp.unlink(missing_ok=True)
                    try:
                        os.link(known[sha], tmp)
                    except OSError:
                        shutil.copyfile(known[sha], tmp)
                    os.replace(tmp, target)
                else:
                    if sha not in pending:
                        pending[sha] = size
                        total_bytes += size
                    fetch_model(pkg, manifest, f, target, offline, release, official, report if progress else None,
                                local_models=local_models)
            completed_bytes += pending.pop(sha, 0)
            if bundle:
                assets = bundle / "assets"
                if sha not in known:
                    export_parts(target, f, assets)
                if Path(f["path"]).name.lower().startswith(("readme", "license", "notice")):
                    shutil.copyfile(target, assets / (pkg + "-" + f["path"].replace("/", "-")))
            known[sha] = target
        if bundle:
            shutil.copyfile(manifest_path(pkg), assets / (pkg + "-manifest.json"))
            license_name = manifest["license"] + ".txt"
            license_file = HERE / license_name
            if license_file.is_file():
                shutil.copyfile(license_file, assets / license_name)


def runtime_file(item, offline, bundle, transfer=None):
    name, size, sha = item["name"], item["bytes"], item["sha256"]
    if offline:
        path = offline / "runtime" / name
        if not matches(path, size, sha):
            raise ValueError(f"Missing or damaged offline runtime: {path}")
        return path
    target = (bundle / "runtime" if bundle else CACHE / "installer-downloads") / name
    for local in (CACHE / name, CACHE / "flux-wheels" / name, CACHE / "installer-downloads" / name):
        if local != target and matches(local, size, sha):
            if not bundle:
                return local
            if not matches(target, size, sha):
                copy_verified(local, target, size, sha)
            return target
    print("Runtime", name, flush=True)
    if transfer:
        download(item['url'], target, size, sha, transfer=transfer)
    else:
        download(item['url'], target, size, sha)
    return target


def cuda_profile(value):
    if value != "auto":
        return value
    try:
        query = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                               capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return "cu118"
    capabilities = re.findall(r"^\s*(\d+)\.\d+\s*$", query.stdout, re.MULTILINE)
    return "cu128" if any(int(major) >= 10 for major in capabilities) else "cu118"


def comfy_source():
    return CACHE / Path(RUNTIME["comfy_source"]["name"]).stem


def setup_comfy_runtime(fetch, wheels):
    import zipfile
    source = comfy_source()
    if not (source / "comfy/sd.py").is_file():
        with tempfile.TemporaryDirectory(dir=CACHE) as folder:
            with zipfile.ZipFile(fetch(RUNTIME["comfy_source"])) as archive:
                archive.extractall(folder)
            os.replace(Path(folder) / source.name, source)
    if not wheels:
        return
    runtime = CACHE / "comfy-runtime"
    stamp = json.dumps([row["sha256"] for row in wheels])
    marker = runtime / "ready.json"
    if marker.is_file() and marker.read_text() == stamp:
        return
    with tempfile.TemporaryDirectory(dir=CACHE) as folder:
        new = Path(folder) / "new"
        new.mkdir()
        for row in wheels:
            with zipfile.ZipFile(fetch(row)) as wheel:
                wheel.extractall(new)
        (new / marker.name).write_text(stamp, encoding="utf-8")
        previous = Path(folder) / "previous"
        if runtime.exists():
            os.replace(runtime, previous)
        try:
            os.replace(new, runtime)
        except OSError:
            if previous.exists():
                os.replace(previous, runtime)
            raise


def prepare_fooocus_source():
    vendor = ROOT / "app/vendor/fooocus"
    files = sorted(path for path in vendor.rglob("*")
                   if path.is_file() and "__pycache__" not in path.relative_to(vendor).parts)
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(vendor).as_posix().encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    source = CACHE / f"Fooocus-Nova-{digest.hexdigest()[:16]}"
    if not source.is_dir():
        CACHE.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=CACHE) as folder:
            staged = Path(folder) / source.name
            shutil.copytree(vendor, staged, ignore=shutil.ignore_patterns("__pycache__"))
            try:
                os.replace(staged, source)
            except OSError:
                if not source.is_dir():
                    raise
    return source


def setup_classic_runtime(base, fetch):
    # Install into a short temporary path, then place the finished runtime in data/.
    cache_path = str(CACHE.resolve())
    long_cache = "\\\\?\\UNC\\" + cache_path[2:] if cache_path.startswith("\\\\") else "\\\\?\\" + cache_path
    destination = Path(long_cache) / base.relative_to(CACHE)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="fooocus-") as folder:
        work = Path(folder)
        staging = work / "python"
        with zipfile.ZipFile(fetch(CLASSIC_RUNTIME["python"])) as archive:
            archive.extractall(staging)
        (staging / "python310._pth").write_text("python310.zip\n.\nLib/site-packages\nimport site\n", encoding="ascii")
        packages = CLASSIC_RUNTIME["packages"]
        pip_wheel = fetch(next(row for row in packages if row["name"].startswith("pip-")))
        runner_dir = work / "pip-runner"
        with zipfile.ZipFile(pip_wheel) as archive:
            archive.extractall(runner_dir)
        python = str(staging / "python.exe")
        runner = "import runpy,sys;sys.path.insert(0,sys.argv.pop(1));runpy.run_module('pip',run_name='__main__')"
        command = [python, "-B", "-c", runner, str(runner_dir), "--disable-pip-version-check", "install",
                   "--prefix", str(staging), "--no-index", "--no-deps", "--no-compile", "--ignore-installed"]
        env = {**os.environ, "TEMP": folder, "TMP": folder}
        wheels = [str(fetch(row)) for row in packages if row["name"].endswith(".whl")]
        subprocess.run(command + ["--only-binary=:all:", *wheels], env=env, check=True)
        sources = [str(fetch(row)) for row in packages if not row["name"].endswith(".whl")]
        if sources:
            subprocess.run(command + ["--no-build-isolation", *sources], env=env, check=True)
        subprocess.run([python, "-B", "-c", "import torch, torchvision, gradio, cv2, onnxruntime"], check=True)
        with tempfile.TemporaryDirectory(dir=long_cache) as pending:
            ready = Path(pending) / "python"
            shutil.move(staging, ready)
            os.replace(ready, destination)


def setup_runtime(packages, opts, progress=None, *, modern_required=False):
    windows = os.name == 'nt'
    comfy = bool(COMFY_MODELS.intersection(packages))
    lama_enabled = windows and getattr(opts, "lama_cuda", False)
    modern = windows and (modern_required or bool(set(packages) & MODERN))
    cuda = cuda_profile(opts.cuda) if modern or lama_enabled else None
    modern = modern or (lama_enabled and cuda == "cu128")
    translation = windows and 'translate-ru-en' in packages
    rows = [RUNTIME["python"], CLASSIC_RUNTIME["python"], *CLASSIC_RUNTIME["packages"]]
    lama_cuda = RUNTIME["lama_cuda_cu128" if cuda == "cu128" else "lama_cuda"] if lama_enabled else None
    if lama_cuda:
        rows.append(lama_cuda)
    if translation:
        rows.append(RUNTIME["sentencepiece"])
    if modern:
        rows += RUNTIME["modern"] + RUNTIME[cuda]
    comfy_wheels = [*RUNTIME["comfy"], RUNTIME["comfy_audio"][cuda]] if comfy and windows else []
    if comfy:
        rows += [RUNTIME["comfy_source"], *comfy_wheels]
    if opts.bundle:
        for row in rows:
            runtime_file(row, None, opts.bundle)
        return
    def fetch(row):
        transfer = progress(row) if progress else None
        return runtime_file(row, opts.offline, None, transfer)
    prepare_fooocus_source()
    if comfy:
        setup_comfy_runtime(fetch, comfy_wheels)
    if os.name != 'nt':
        return
    if lama_cuda:
        wheel = fetch(lama_cuda)
        if opts.offline:
            copy_verified(wheel, CACHE / "installer-downloads" / lama_cuda["name"],
                          lama_cuda["bytes"], lama_cuda["sha256"])
    base = CACHE / "windows/python_embeded"
    if not (base / "python.exe").is_file():
        setup_classic_runtime(base, fetch)
    python = str(base / "python.exe")
    pip = [python, "-s", "-m", "pip", "--disable-pip-version-check", "install", "--no-index", "--no-deps"]
    cv_version = base / "Lib/site-packages/opencv_contrib_python_headless-4.10.0.84.dist-info/METADATA"
    if not cv_version.is_file():
        subprocess.run(pip + [str(fetch(RUNTIME["opencv"]))], check=True)
    (base / ".runtime-ready").touch()
    if translation:
        version = base / "Lib/site-packages/sentencepiece-0.2.1.dist-info/METADATA"
        if not version.is_file():
            subprocess.run(pip + [str(fetch(RUNTIME["sentencepiece"]))], check=True)
    if modern:
        portable = CACHE / "portable-runtime"
        stamp = runtime_stamp(cuda)
        marker = portable / "ready.json"
        if marker.is_file() and marker.read_text() == stamp:
            return
        wheels = [fetch(row) for row in RUNTIME["modern"] + RUNTIME[cuda]]
        with tempfile.TemporaryDirectory(dir=CACHE) as folder:
            staging = Path(folder) / "new"
            scripts = staging / "Scripts"
            scripts.mkdir(parents=True)
            with zipfile.ZipFile(fetch(RUNTIME["python"])) as z:
                z.extractall(scripts)
            (scripts / "python312._pth").write_text("python312.zip\n.\n../Lib/site-packages\nimport site\n")
            # Use the pinned pure-Python pip with the target interpreter so Requires-Python is evaluated on 3.12.
            pip_lib = Path(folder) / "pip-runner"
            shutil.copytree(base / "Lib/site-packages/pip", pip_lib / "pip", ignore=shutil.ignore_patterns("__pycache__"))
            runner = "import runpy,sys;sys.path.insert(0,sys.argv.pop(1));runpy.run_module('pip',run_name='__main__')"
            subprocess.run([str(scripts / "python.exe"), "-c", runner, str(pip_lib), "--disable-pip-version-check",
                            "install", "--target", str(staging / "Lib/site-packages"), "--no-index", "--no-deps",
                            "--no-compile", "--only-binary=:all:", *map(str, wheels)], check=True,
                           env={**os.environ, "TEMP": folder, "TMP": folder})
            subprocess.run([str(scripts / "python.exe"), "-c", "import torch, torchvision, transformers, diffusers, peft, gguf"], check=True)
            (staging / "ready.json").write_text(stamp)
            previous = Path(folder) / "previous"
            if portable.exists():
                os.replace(portable, previous)
            try:
                os.replace(staging, portable)
            except OSError:
                if previous.exists():
                    os.replace(previous, portable)
                raise

def runtime_stamp(cuda):
    return json.dumps([row["sha256"] for row in (RUNTIME["python"], *RUNTIME["modern"], *RUNTIME[cuda])])


def bundle_app(bundle):
    dest = bundle / "App"
    vendor = ROOT / "app/vendor/fooocus"
    names = ["Fooocus-Nova.bat", "README.md", "LICENSE",
             "devtools/release/build_windows.py"]
    suffixes = {".py", ".ps1", ".cmd", ".json", ".txt", ".md", ".cjs", ".svg", ".js", ".css",
                ".jpg", ".jpeg", ".webp", ".yaml", ".yml", ".sh", ".ipynb", ".csv", ".mp3"}
    excluded = {"local", ".git", ".gitignore", "agents.md", "__pycache__", "node_modules"}
    names += [p.relative_to(ROOT) for directory in ("app", "docs", "installer", "devtools/reference")
              for p in (ROOT / directory).rglob("*")
              if p.is_file()
              and not any(part.casefold() in excluded for part in p.relative_to(ROOT).parts)
              and (p.suffix.lower() in suffixes or not p.suffix and p.is_relative_to(vendor))]
    names += [manifest_path(name).relative_to(ROOT) for name in selection(['all'])]
    for name in names:
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)


def download_juggernaut(progress):
    """Fetch the pinned RunDiffusion checkpoint separately from the package catalog."""
    target = ROOT / "data/models/checkpoints" / SDXL_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    size, digest = SDXL_DOWNLOAD["bytes"], SDXL_DOWNLOAD["sha256"]
    url = f"{SDXL_DOWNLOAD['source']}/resolve/{SDXL_DOWNLOAD['revision']}/{SDXL_FILE}"

    def report(count, source="RunDiffusion"):
        progress(1, 1, SDXL_NAME, target.name, source, count, size, count, size)

    def verify(count):
        report(count, "Проверка")

    if target.exists():
        if matches(target, size, digest, progress=verify):
            return
        raise ValueError(f"Файл {target.name} уже существует и отличается от {SDXL_NAME}. "
                         "Переместите его из data/models/checkpoints перед установкой.")
    part = target.with_name(target.name + ".part")
    received = part.stat().st_size if part.is_file() else 0
    if received > size:
        received = 0
    if shutil.disk_usage(target.parent).free < size - received:
        raise ValueError(f"Для {SDXL_NAME} освободите место на диске. Осталось скачать {(size - received) / GIB:.2f} ГиБ.")
    report(received)
    try:
        download(url, target, size, digest, transfer=report, verify_progress=verify)
    except ValueError as error:
        raise ValueError(f"Размер или SHA-256 файла {SDXL_NAME} не совпадает. Повторите загрузку.") from error


def preload_models(packages, folder, release, official, status_path, *, with_runtime=False, missing_only=False,
                   cuda='auto', cancel_file=None, lama_device=None, download_selection=None):
    def publish(state, **details):
        if status_path is None:
            return
        status_path.parent.mkdir(parents=True, exist_ok=True)
        temp = status_path.with_name(f'{status_path.name}.{os.getpid()}.tmp')
        try:
            if download_selection:
                details['download_selection'] = download_selection
            temp.write_text(json.dumps(dict(pid=os.getpid(), state=state, **details), ensure_ascii=False), encoding='utf-8')
            for attempt in range(10):
                try:
                    os.replace(temp, status_path)
                    return
                except PermissionError:
                    if attempt == 9:
                        raise
                    time.sleep(0.02)
        finally:
            temp.unlink(missing_ok=True)

    last_report = 0
    sample = None
    rate = 0
    latest = {}

    def check_cancelled():
        if cancel_file is not None and cancel_file.is_file():
            raise DownloadCancelled

    def progress(current, total, model, filename, source, file_done, file_size, done, total_bytes):
        nonlocal last_report, sample, rate, latest
        latest = dict(current=current, total=total, model=model, filename=filename, source=source,
                      file_done=file_done, file_size=file_size, done_bytes=done, total_bytes=total_bytes)
        check_cancelled()
        now = time.monotonic()
        key = (model, filename, source)
        if sample and sample[0] == key and now - last_report < 0.4:
            return
        if sample is None or sample[0] != key or file_done < sample[2]:
            sample = (key, now, file_done)
        else:
            interval = now - sample[1]
            if interval >= 0.5:
                instant = (file_done - sample[2]) / interval
                rate = 0.75 * rate + 0.25 * instant if rate else instant
                sample = (key, now, file_done)
        active = source != 'Проверка' and file_done > 0
        last_report = now
        publish('running', **latest,
                bytes_per_second=rate if active else 0,
                remaining_seconds=(total_bytes - done) / rate if active and rate > 0 and total_bytes else None)

    def runtime_progress(item):
        def transferred(count):
            progress(1, 1, 'Среда выполнения', item['name'], 'Библиотеки', count, item['bytes'], count, item['bytes'])
        transferred(0)
        return transferred

    publish('running')
    try:
        check_cancelled()
        if download_selection == SDXL_SELECTION:
            with installation_lock():
                download_juggernaut(progress)
        elif lama_device is not None:
            sys.path.insert(0, str(ROOT))
            from app.classic import lama_cuda
            lama_cuda.prepare(str(folder or ''), release, official, lama_device, progress=runtime_progress)
        else:
            with installation_lock():
                if with_runtime:
                    offline_only = not (official or release)
                    offline = folder if offline_only else None
                    if offline_only and not offline:
                        raise ValueError('Для установки среды укажите каталог офлайн-комплекта.')
                    setup_runtime(packages, SimpleNamespace(bundle=None, offline=offline, cuda=cuda), runtime_progress)
                    rate = 0
                    sample = None
                    check_cancelled()
                install_models(packages, folder, release, None, official=official, progress=progress,
                               missing_only=missing_only, check_cancelled=check_cancelled)
        check_cancelled()
    except DownloadCancelled:
        publish('cancelled', **latest)
        return
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        publish('error', message=str(error))
        raise
    publish('ready', **latest)


def import_sdxl(folder):
    imported = False
    for item in REFERENCE['reference_files']:
        source = folder / item['path']
        if not source.is_file():
            continue
        dest = CACHE / 'sdxl-local' / item['path']
        size, sha = item['bytes'], item['sha256']
        if not matches(dest, size, sha):
            if not matches(source, size, sha):
                raise ValueError(f'Некорректный файл Fooocus: {source}')
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(source, dest)
            except OSError:
                copy_verified(source, dest, size, sha)
        imported = True
    if not imported:
        raise ValueError(f'В {folder} нет файлов из манифеста Fooocus.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=[])
    parser.add_argument("--release", default="")
    parser.add_argument("--cuda", choices=("auto", "cu118", "cu128"), default="auto")
    parser.add_argument("--lama-cuda", action="store_true", help="Include the Windows Big-LaMa CUDA runtime")
    parser.add_argument("--sdxl", type=Path)
    parser.add_argument("--models-only", action="store_true")
    parser.add_argument('--app-only', action='store_true')
    parser.add_argument('--with-runtime', action='store_true')
    parser.add_argument('--missing-only', action='store_true')
    parser.add_argument('--exact-models', action='store_true')
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--no-official", action="store_true")
    parser.add_argument("--status-file", type=Path)
    parser.add_argument("--cancel-file", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--download-selection", choices=("all", "compatible", "selected", "automatic", "verify", SDXL_SELECTION),
                        help=argparse.SUPPRESS)
    parser.add_argument("--lama-device", type=int, help=argparse.SUPPRESS)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--offline", type=Path)
    group.add_argument("--bundle", type=Path)
    group.add_argument("--export-release", type=Path)
    opts = parser.parse_args()
    if opts.download_selection == SDXL_SELECTION:
        if (not opts.models_only or opts.models or opts.sdxl or opts.lama_device is not None
                or opts.folder or opts.release or opts.no_official or opts.bundle or opts.offline or opts.export_release
                or opts.app_only or opts.with_runtime or opts.lama_cuda):
            parser.error(f"{SDXL_NAME} requires a separate download from RunDiffusion")
        preload_models([], None, "", True, opts.status_file, cancel_file=opts.cancel_file,
                       download_selection=SDXL_SELECTION)
        return
    if (opts.cancel_file is not None or opts.lama_device is not None or opts.download_selection) and not opts.models_only:
        parser.error("--cancel-file, --lama-device and --download-selection require --models-only")
    if opts.lama_cuda and (opts.models_only or opts.export_release):
        parser.error("--lama-cuda is available for standard and offline runtime installation")
    if opts.app_only:
        if opts.models or opts.models_only or opts.bundle or opts.export_release:
            parser.error('--app-only installs the application without model weights')
        with installation_lock():
            setup_runtime([], opts)
            if opts.sdxl:
                import_sdxl(opts.sdxl)
        return
    packages = [] if opts.lama_device is not None else selection(opts.models, exact=opts.exact_models)
    print(f"Selected {len(packages)} packages, {model_size(packages) / GIB:.2f} GiB of unique model files.", flush=True)
    release = mirror_base(opts.release)
    if opts.offline and release:
        parser.error("Choose offline or release as source")
    if opts.sdxl and (opts.bundle or opts.export_release):
        parser.error("Private SDXL files can only be imported locally")
    if opts.models_only:
        if opts.offline or opts.bundle or opts.export_release or opts.sdxl:
            parser.error("Use --folder and --release with --models-only")
        preload_models(packages, opts.folder, release, not opts.no_official, opts.status_file,
                       with_runtime=opts.with_runtime, missing_only=opts.missing_only, cuda=opts.cuda,
                       cancel_file=opts.cancel_file, lama_device=opts.lama_device, download_selection=opts.download_selection)
        return
    if opts.folder or opts.no_official or opts.status_file:
        parser.error("--folder, --no-official and --status-file require --models-only")
    with installation_lock():
        if not opts.export_release:
            setup_runtime(packages, opts)
        install_models(packages, opts.offline, release, opts.bundle or opts.export_release)
        if opts.bundle:
            bundle_app(opts.bundle)
            selection_file = opts.bundle / "selection.json"
            previous = json.loads(selection_file.read_text()) if selection_file.is_file() else []
            choices = set(previous + opts.models)
            listed = [name for name in CATALOG if name in choices or "all" in choices]
            selection_file.write_text(json.dumps(listed), encoding="utf-8")
        if opts.sdxl:
            import_sdxl(opts.sdxl)
    print("Ready:", ", ".join(packages), flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        sys.exit(str(error))
