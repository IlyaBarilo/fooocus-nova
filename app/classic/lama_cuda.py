"""Use the CUDA ONNX Runtime in a separate process from the CPU installation."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import zipfile


MINIMUM_GIB = 4
BACKEND = "CUDAExecutionProvider"
ERROR = "Big-LaMa CUDA недоступна. Проверьте драйвер NVIDIA и совместимость CUDA, cuDNN и ONNX Runtime."


class Unavailable(RuntimeError):
    """The CUDA worker could not start or complete inference."""


def windows_runtime(device_index):
    from installer import install
    import torch

    modern = torch.cuda.get_device_capability(device_index)[0] >= 10
    item = install.RUNTIME['lama_cuda_cu128' if modern else 'lama_cuda']
    version = item['name'].split('-')[1]
    target = install.CACHE / f'lama-ort-cuda-{version}'
    python = install.CACHE / 'portable-runtime/Scripts/python.exe' if modern else Path(sys.executable)
    return modern, item, target, python


def runtime_ready(device_index):
    if os.name != 'nt':
        try:
            import onnxruntime as ort
        except ImportError:
            return False
        return BACKEND in ort.get_available_providers()
    from installer import install
    modern, _, target, python = windows_runtime(device_index)
    marker = python.parents[1] / 'ready.json'
    return target.is_dir() and (not modern or (
        python.is_file() and marker.is_file() and marker.read_text() == install.runtime_stamp('cu128')
    ))


def prepare(directory, release, official, device_index, *, progress=None):
    if os.name != 'nt':
        if runtime_ready(device_index):
            return
        raise RuntimeError(ERROR + " Установите совместимый onnxruntime-gpu в окружении Fooocus Nova.")

    from installer import install
    modern, item, target, python = windows_runtime(device_index)
    directory = directory.strip().strip('"')
    local_folder = install.ROOT / Path(directory).expanduser() if directory else None
    with install.installation_lock():
        if modern:
            marker = python.parents[1] / 'ready.json'
            if not (python.is_file() and marker.is_file() and marker.read_text() == install.runtime_stamp('cu128')):
                offline = local_folder if local_folder and (local_folder / 'runtime').is_dir() else None
                if offline is None and not official:
                    raise ValueError('Для Big-LaMa CUDA нужен комплект среды CUDA 12.8 или официальные источники.')
                opts = SimpleNamespace(cuda='cu128', offline=offline, bundle=None)
                try:
                    install.setup_runtime([], opts, progress, modern_required=True)
                except ValueError:
                    if offline is None or not official:
                        raise
                    opts.offline = None
                    install.setup_runtime([], opts, progress, modern_required=True)
        if target.is_dir():
            return
        name, size, sha = item['name'], item['bytes'], item['sha256']
        source = None
        if local_folder:
            local = local_folder / 'runtime' / name
            if install.matches(local, size, sha):
                source = local
        if source is None:
            for candidate in (install.CACHE / name, install.CACHE / 'installer-downloads' / name):
                if install.matches(candidate, size, sha):
                    source = candidate
                    break
        if source is None:
            source = install.CACHE / 'installer-downloads' / name
            mirror = install.mirror_base(release.strip().rstrip('/'))
            transfer = progress(item) if progress else None
            if mirror:
                try:
                    install.download(f'{mirror}/{install.asset(sha)}', source, size, sha, transfer=transfer)
                except (OSError, RuntimeError, ValueError):
                    if not official:
                        raise
            if not install.matches(source, size, sha):
                if not official:
                    raise ValueError(f'Добавьте {name} в папку runtime или включите официальные источники.')
                install.download(item['url'], source, size, sha, transfer=transfer)
        with tempfile.TemporaryDirectory(dir=target.parent) as temp:
            stage = Path(temp) / 'runtime'
            with zipfile.ZipFile(source) as wheel:
                wheel.extractall(stage)
            os.replace(stage, target)


def predict(model, inputs, device_index):
    import numpy as np

    if os.name == 'nt':
        _, _, runtime, python = windows_runtime(device_index)
    else:
        runtime, python = '', sys.executable
    with tempfile.TemporaryDirectory(prefix='fooocus-lama-') as folder:
        job = Path(folder)
        np.savez(job / 'inputs.npz', **inputs)
        try:
            child = subprocess.run(
                [str(python), '-s', '-X', 'utf8', __file__, str(model), str(job), str(device_index), str(runtime)],
                capture_output=True, text=True, encoding='utf-8', errors='replace',
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
            )
        except OSError as error:
            print(error, file=sys.stderr, flush=True)
            raise Unavailable(ERROR) from error
        if child.returncode:
            print(child.stderr or child.stdout, file=sys.stderr, flush=True)
            raise Unavailable(ERROR)
        return np.load(job / 'result.npy', allow_pickle=False)


def run_worker(model, job, device_index, runtime):
    import numpy as np
    import torch  # Load the CUDA and cuDNN libraries from the installed PyTorch.

    if not torch.cuda.is_available():
        raise RuntimeError(ERROR)
    if runtime:
        sys.path.insert(0, runtime)
    import onnxruntime as ort

    session = ort.InferenceSession(
        model, providers=[(BACKEND, {'device_id': device_index, 'cudnn_conv_algo_search': 'HEURISTIC'}),
                          'CPUExecutionProvider'],
    )
    if session.get_providers()[0] != BACKEND:
        raise RuntimeError(ERROR)
    session.disable_fallback()
    with np.load(job / 'inputs.npz', allow_pickle=False) as inputs:
        prediction = session.run(None, dict(inputs))[0]
    np.save(job / 'result.npy', prediction, allow_pickle=False)


if __name__ == '__main__':
    run_worker(sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
