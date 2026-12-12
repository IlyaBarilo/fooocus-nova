"""Run Fooocus Nova from the same Git checkout as this Colab launcher."""
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from threading import Event, Thread
import time


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'data/.cache'
TOOLS = CACHE / 'colab-tools'
UV = TOOLS / 'bin/uv'
LOG = CACHE / 'colab-server.log'
READY = CACHE / 'colab-server-ready.json'
DOWNLOAD = ROOT / 'data/runtime/classic/model-download.json'
TORCH = {'torch': '2.7.1', 'torchvision': '0.22.1', 'torchaudio': '2.7.1'}
# Gradio 3.41.2 needs NumPy 1.x and Pillow < 11.
PACKAGES = {
    'accelerate': '1.12.0', 'altair': '5.0.1', 'anyio': '3.7.1', 'einops': '0.8.1',
    'fastapi': '0.101.0', 'gradio': '3.41.2', 'httpx': '0.27.0', 'huggingface-hub': '0.36.2',
    'numpy': '1.26.4', 'opencv-contrib-python-headless': '4.10.0.84', 'Pillow': '10.4.0',
    'psutil': '6.0.0', 'pydantic': '2.10.6', 'python-multipart': '0.0.20', 'PyYAML': '6.0.2',
    'safetensors': '0.7.0', 'scipy': '1.15.3', 'sentencepiece': '0.2.1', 'timm': '1.0.7',
    'torchsde': '0.2.6', 'transformers': '4.57.6',
}
GPU_PACKAGES = {
    'comfy-aimdo': '0.4.10', 'comfy-kitchen': '0.2.10', 'diffusers': '0.37.1',
    'gguf': '0.19.0', 'peft': '0.17.1',
}


def elapsed(started):
    minutes, seconds = divmod(int(time.monotonic() - started), 60)
    return f'{minutes}:{seconds:02d}'


def run_step(stage, args, *, env=None):
    print(stage, flush=True)
    started = time.monotonic()
    done = Event()

    def report_waiting():
        while not done.wait(20):
            print(f'{stage} · прошло {elapsed(started)}', flush=True)

    reporter = Thread(target=report_waiting, daemon=True)
    reporter.start()
    try:
        with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              encoding='utf-8', errors='replace', env=env) as process:
            try:
                for line in process.stdout:
                    print(line, end='', flush=True)
                code = process.wait()
            except KeyboardInterrupt:
                process.terminate()
                raise
        if code:
            raise RuntimeError(f'{stage} · код ошибки {code}. Подробности выше.')
        print(f'{stage} · готово за {elapsed(started)}', flush=True)
    finally:
        done.set()
        reporter.join()


def environment():
    native = sys.version_info[:2] == (3, 12)
    if native:
        try:
            for name in TORCH:
                version(name)
            return CACHE / 'colab-env', None
        except PackageNotFoundError:
            pass
    smi = shutil.which('nvidia-smi')
    devices = subprocess.run([smi, '-L'], capture_output=True, text=True) if smi else None
    profile = 'cu128' if devices and devices.returncode == 0 and 'GPU ' in devices.stdout else 'cpu'
    return CACHE / f"colab-env-{'native' if native else 'managed'}-{profile}", profile


def create_environment(venv, profile):
    if sys.version_info[:2] == (3, 12):
        options = ['--system-site-packages'] if profile is None else []
        run_step('Создание окружения Python 3.12', [sys.executable, '-m', 'venv', *options, venv])
        return
    if not UV.is_file():
        run_step('Установка uv для подготовки Python', [
            sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check',
            '--no-deps', '--target', TOOLS, 'uv==0.8.15',
        ])
    env = {**os.environ, 'UV_PYTHON_INSTALL_DIR': str(TOOLS / 'python'), 'UV_CACHE_DIR': str(TOOLS / 'cache')}
    run_step('Установка Python 3.12 и создание окружения', [
        UV, 'venv', '--managed-python', '--python', '3.12', '--seed', venv,
    ], env=env)


def installed_versions(python, names):
    probe = """
from importlib.metadata import PackageNotFoundError, version
import json
import sys

installed = {}
for name in sys.argv[1:]:
    try:
        installed[name] = version(name)
    except PackageNotFoundError:
        pass
print(json.dumps(installed))
"""
    return json.loads(subprocess.check_output([python, '-c', probe, *names], text=True))


def install(stage, python, packages, *options):
    arguments = [*options, *(f'{name}=={value}' for name, value in packages.items())]
    if UV.is_file():
        env = {
            **os.environ, 'UV_CACHE_DIR': str(TOOLS / 'cache'), 'UV_CONCURRENT_DOWNLOADS': '4',
            'UV_CONCURRENT_INSTALLS': '1', 'UV_CONCURRENT_BUILDS': '1', 'UV_NO_PROGRESS': '1',
        }
        try:
            run_step(stage + ' · uv', [UV, 'pip', 'install', '--python', python, *arguments], env=env)
            return
        except RuntimeError as error:
            print(f'Установка через uv прервана. Повтор через pip. {error}', flush=True)
    run_step(stage, [python, '-m', 'pip', 'install', '--disable-pip-version-check', '--prefer-binary', *arguments])


def prepare_python():
    venv, profile = environment()
    python = venv / 'bin/python'
    if python.is_file():
        print('Найдено готовое окружение Python', flush=True)
    else:
        create_environment(venv, profile)

    if profile:
        installed = installed_versions(python, TORCH)
        device = 'GPU' if profile == 'cu128' else 'CPU'
        if all(installed.get(k, '').partition('+')[0] == v for k, v in TORCH.items()) and (
                installed['torch'].partition('+')[2] == profile):
            print(f'Найден готовый PyTorch для {device}', flush=True)
        else:
            print('Первая установка PyTorch может занять несколько минут.', flush=True)
            install(f'Установка PyTorch для {device}', python, TORCH,
                    '--index-url', f'https://download.pytorch.org/whl/{profile}')

    print('Проверка PyTorch и доступного устройства', flush=True)
    info = json.loads(subprocess.check_output([python, '-c', """
import json
from importlib.metadata import version
import torch, torchaudio, torchvision
print(json.dumps({
    'versions': {name: version(name) for name in ('torch', 'torchvision', 'torchaudio')},
    'cuda': torch.version.cuda if torch.cuda.is_available() else None,
    'device': torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU',
}))
"""], text=True))
    packages = PACKAGES.copy()
    if info['cuda']:
        packages.update(GPU_PACKAGES)
    cuda = tuple(map(int, (info['cuda'] or '0.0').split('.')[:2]))
    packages['onnxruntime-gpu' if (12, 8) <= cuda < (13, 0) else 'onnxruntime'] = '1.21.1'
    if installed_versions(python, packages) == packages:
        print('Найдены все зависимости Fooocus Nova', flush=True)
    else:
        constraints = venv / 'torch-constraints.txt'
        constraints.write_text(''.join(f'{k}=={v}\n' for k, v in info['versions'].items()), encoding='utf-8')
        install('Установка или обновление зависимостей Fooocus Nova', python, packages, '-c', constraints)
    print(f'Fooocus Nova запускается. Устройство: {info["device"]}.', flush=True)
    if not info['cuda']:
        print('Режим CPU. Доступны вкладки «Удалить» и «Увеличить».', flush=True)
    return python


def read_status(path):
    try:
        status = json.loads(path.read_text(encoding='utf-8'))
        return status if isinstance(status, dict) else {}
    except (OSError, ValueError):
        return {}


def download_caption(status):
    state = status.get('state')
    if state == 'error':
        return 'Модели · Ошибка · ' + str(status.get('message', 'подробности в журнале загрузчика'))
    if state in ('ready', 'cancelled'):
        return 'Модели · ' + ('Прервано' if state == 'cancelled' else 'Готово')
    parts = ['Модели']
    if status.get('current') and status.get('total'):
        parts.append(f"{status['current']}/{status['total']}")
    parts.extend(str(status[name]) for name in ('model', 'filename', 'source') if status.get(name))
    if total := status.get('file_size'):
        parts.append(f"{(status.get('file_done') or 0) / 1e6:.1f} из {total / 1e6:.1f} МБ")
    if speed := status.get('bytes_per_second'):
        parts.append(f'{speed / 1e6:.1f} МБ/с')
    if status.get('remaining_seconds') is not None:
        minutes, seconds = divmod(max(0, round(status['remaining_seconds'])), 60)
        parts.append(f'осталось примерно {minutes}:{seconds:02d}')
    return ' · '.join(parts) if len(parts) > 1 else 'Модели · Подготовка к загрузке'


def show_server_log(log):
    notices = ('Running on local URL:', 'To create a public link, set `share=True`')
    for line in log:
        if not line.lstrip().startswith(notices):
            print(line, end='', flush=True)


def follow_server(server, open_window, *, reconnect=False):
    started = time.monotonic()
    next_report = started + 20
    ready = False
    previous = read_status(DOWNLOAD)
    last_download = float('-inf')
    with LOG.open(encoding='utf-8', errors='replace') as log:
        if reconnect:
            log.seek(0, os.SEEK_END)
        while server.poll() is None:
            show_server_log(log)
            now = time.monotonic()
            if not ready:
                marker = read_status(READY)
                port = marker.get('port')
                if marker.get('pid') == server.pid and isinstance(port, int) and 1 <= port <= 65535:
                    ready = True
                    print('Откройте Fooocus Nova в отдельной вкладке.', flush=True)
                    open_window(port, anchor_text='Открыть Fooocus Nova', skip_warning=True)
                    print('Журнал Fooocus Nova · обновляется во время работы', flush=True)
                elif now >= started + 120:
                    raise RuntimeError('Fooocus Nova не запустился за 2 минуты. Подробности в журнале выше.')
                elif now >= next_report:
                    print(f'Запуск интерфейса Fooocus Nova · прошло {elapsed(started)}', flush=True)
                    next_report = now + 20
            status = read_status(DOWNLOAD)
            changed = any(status.get(k) != previous.get(k) for k in (
                'pid', 'state', 'model', 'filename', 'source', 'message'))
            if status.get('state') and (changed or (status['state'] == 'running' and status != previous
                                                    and now - last_download >= 10)):
                print(f'[{time.strftime("%H:%M:%S")}] {download_caption(status)}', flush=True)
                previous, last_download = status, now
            time.sleep(0.5)
        show_server_log(log)
    if not ready or server.returncode:
        raise RuntimeError(f'Fooocus Nova завершился с кодом {server.returncode}. Подробности в журнале выше.')
    print('Работа Fooocus Nova завершена.', flush=True)


def start_server(python):
    READY.unlink(missing_ok=True)
    env = {
        **os.environ, 'MPLBACKEND': 'Agg', 'FOOOCUS_NOVA_COLAB': '1',
        'GRADIO_SERVER_PORT': '7865', 'GRADIO_NUM_PORTS': '100', 'NOVA_COLAB_READY_FILE': str(READY),
    }
    with LOG.open('w', encoding='utf-8') as log:
        return subprocess.Popen([python, '-u', '-X', 'utf8', ROOT / 'devtools/reference/reference.py', 'run'],
                                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env)


def stop_server(server):
    print('Перезапуск Fooocus Nova с обновлённым кодом', flush=True)
    try:
        if os.getpgid(server.pid) == server.pid:
            os.killpg(server.pid, signal.SIGTERM)
        else:
            server.terminate()
        server.wait(timeout=10)
    except ProcessLookupError:
        pass
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait()


def main(session, open_window):
    revision = subprocess.check_output(['git', '-C', ROOT, 'rev-parse', 'HEAD'], text=True).strip()
    print(f'Fooocus Nova · коммит {revision[:12]} · Python в Colab {sys.version.split()[0]}', flush=True)
    # Keep the process handle in the notebook kernel, not in a cached launcher module.
    server = session.get('nova_server')
    running = server is not None and server.poll() is None
    reconnect = running and session.get('nova_server_revision') == revision
    if not reconnect:
        if running:
            stop_server(server)
        server = start_server(prepare_python())
        session.update(nova_server=server, nova_server_revision=revision)
    try:
        follow_server(server, open_window, reconnect=reconnect)
    except KeyboardInterrupt:
        print('Просмотр журнала остановлен. Файл журнала', LOG, flush=True)


if __name__ == '__main__':
    from google.colab import output
    from IPython import get_ipython

    main(get_ipython().user_ns, output.serve_kernel_port_as_window)
