"""Replace release files after the desktop server exits and roll back on startup failure."""

import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.request import build_opener, ProxyHandler
import webbrowser
from zipfile import ZipFile

import psutil


LEGACY_INSTALLER = Path('Install-Fooocus-Nova.bat')
MANAGED = tuple(map(Path, (
    'app', 'installer', 'manifests', 'docs', 'devtools/reference', 'devtools/release/build_windows.py',
    'README.md', 'LICENSE', 'Fooocus-Nova.bat',
))) + (LEGACY_INSTALLER,)
BUILD_INFO = Path('app/classic/build_info.json')
LAUNCHER = Path('devtools/reference/reference.py')


def versioned_archive(path):
    with ZipFile(path) as archive:
        return json.loads(archive.read(f'{path.stem}/{BUILD_INFO.as_posix()}'))['release_tag']


def stage_archive(path, staging, tag):
    if versioned_archive(path) != tag:
        raise ValueError('Версия внутри ZIP не совпадает с версией выпуска.')
    with ZipFile(path) as archive:
        for item in archive.infolist():
            parts = item.filename.removesuffix('/').split('/')
            if (parts[0] != path.stem or len(parts) < 2 or stat.S_ISLNK(item.external_attr >> 16)
                    or any(not part or part.endswith(('.', ' ')) or ':' in part or '\\' in part
                           or Path(part).is_reserved() for part in parts)):
                raise ValueError('Некорректный путь в Windows ZIP.')
            relative = Path(*parts[1:])
            if not any(relative.is_relative_to(group) for group in MANAGED):
                raise ValueError(f'В архиве есть путь вне файлов программы: {relative}.')
            if item.is_dir():
                continue
            target = staging / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(item) as source, target.open('xb') as destination:
                shutil.copyfileobj(source, destination)
    if not all((staging / path).is_file() for path in (LAUNCHER, BUILD_INFO, Path('Fooocus-Nova.bat'))):
        raise ValueError('В ZIP отсутствуют файлы запуска Fooocus Nova.')


def move_file(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    source.replace(destination)


def stop_process(process):
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def start_server(root, port, log_path):
    with log_path.open('w', encoding='utf-8') as log:
        return subprocess.Popen(
            [sys.executable, '-s', '-u', str(root / LAUNCHER), 'run', '--port', str(port)],
            cwd=root, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )


def wait_for_server(process, port, tag, *, timeout=90):
    url = f'http://127.0.0.1:{port}/config'
    opener = build_opener(ProxyHandler({}))
    expected_title = f'Fooocus Nova {tag[1:]}'
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f'Сервер завершился с кодом {process.returncode}.')
        try:
            with opener.open(url, timeout=1) as response:
                config = json.load(response)
            if config.get('title') == expected_title and process.poll() is None:
                return
        except HTTPError as error:
            if error.code == 401:
                # Password-protected local Gradio can serve /config only after login.
                try:
                    connections = psutil.Process(process.pid).net_connections(kind='tcp')
                    if any(c.status == psutil.CONN_LISTEN and c.laddr.port == port for c in connections):
                        return
                except psutil.Error:
                    pass
        except (OSError, ValueError):
            pass
        time.sleep(0.5)
    raise TimeoutError('Сервер не открыл интерфейс за отведённое время.')


def save_result(attempt, message):
    print(message, flush=True)
    latest = attempt.parent.parent / 'last-update.txt'
    temp = attempt / 'result.txt'
    temp.write_text(message, encoding='utf-8')
    temp.replace(latest)


def install_and_restart(root, attempt, port, previous_tag, tag, host='127.0.0.1'):
    staging, backup, rejected = (attempt / name for name in ('staging', 'backup', 'rejected'))
    groups = [path for path in MANAGED if (staging / path).exists()
              or (path == LEGACY_INSTALLER and (root / path).is_file())]
    new_server = None
    moved = []
    try:
        for relative in groups:
            target = root / relative
            if target.exists():
                move_file(target, backup / relative)
            moved.append(relative)
            if (staging / relative).exists():
                move_file(staging / relative, target)
        new_server = start_server(root, port, attempt / 'new-server.log')
        wait_for_server(new_server, port, tag)
    except Exception as error:
        stop_process(new_server)
        print(f'Не удалось запустить {tag}: {error}', flush=True)
        for relative in reversed(moved):
            target = root / relative
            if not (staging / relative).exists() and target.exists():
                move_file(target, rejected / relative)
            if (backup / relative).exists():
                move_file(backup / relative, target)
        restored = start_server(root, port, attempt / 'restored-server.log')
        try:
            wait_for_server(restored, port, previous_tag)
        except (OSError, RuntimeError) as error:
            stop_process(restored)
            raise RuntimeError(f'Файлы версии {previous_tag[1:]} восстановлены, но сервер не запустился: {error}') from error
        message = f'Обновление до {tag[1:]} не запустилось. Восстановлена версия {previous_tag[1:]}'
        message += f'. Журналы сохранены в {attempt}.'
    else:
        message = f'Установлена версия {tag[1:]}. Резервная копия сохранена в {backup}.'
    save_result(attempt, message)
    try:
        browser_host = '[::1]' if host == '::1' else host
        webbrowser.open(f'http://{browser_host}:{port}/')
    except (OSError, webbrowser.Error) as error:
        print(f'Не удалось открыть браузер: {error}', flush=True)


def main():
    root, attempt = map(Path, sys.argv[1:3])
    pid, started, port = int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
    previous_tag, tag, host = sys.argv[6:9]
    try:
        server = psutil.Process(pid)
        if server.create_time() != started:
            raise RuntimeError('Не удалось определить исходный процесс Fooocus Nova.')
        (attempt / 'ready').touch()
        server.wait(timeout=30)
        install_and_restart(root, attempt, port, previous_tag, tag, host)
    except Exception as error:
        save_result(attempt, f'Обновление остановлено. {error} Файлы операции и журнал сохранены в {attempt}.')
        raise


if __name__ == '__main__':
    main()
