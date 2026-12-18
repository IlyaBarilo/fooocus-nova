"""Run Fooocus Nova in one Windows console across server restarts and updates."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import webbrowser


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.classic.ui_text import APP_TITLE
from installer import apply_update, desktop_session, windows_job


class Server:
    def __init__(self, port):
        self.port = port
        self.runtime = ROOT / desktop_session.RUNTIME
        self.process = self.job = self.session = None

    def start(self, tag=None):
        print('Запуск локального сервера...', flush=True)
        self.session = TemporaryDirectory(prefix='desktop-', dir=self.runtime, ignore_cleanup_errors=True)
        try:
            self.job = windows_job.WindowsJob()
            env = dict(os.environ, **{desktop_session.ENV: self.session.name})
            env.setdefault('PYTHONIOENCODING', 'utf-8')
            args = [sys.executable, '-s', '-u', str(ROOT / apply_update.LAUNCHER), 'run', '--port', str(self.port)]
            self.process = subprocess.Popen(args, cwd=ROOT, env=env, stdin=subprocess.PIPE)
            self.job.add(self.process)
            with self.process.stdin as pipe:
                pipe.write(b'1')
            self.wait_until_ready(tag)
            print('Fooocus Nova готов к работе.', flush=True)
        except BaseException:
            self.close()
            raise

    def wait_until_ready(self, tag):
        ready = Path(self.session.name) / desktop_session.READY
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f'Сервер завершился с кодом {self.process.returncode}.')
            if ready.is_file():
                if tag and ready.read_text(encoding='utf-8') != f'Fooocus Nova {tag[1:]}':
                    raise RuntimeError('Запущена другая версия Fooocus Nova.')
                return
            time.sleep(0.2)
        raise TimeoutError('Сервер не открыл интерфейс за отведённое время.')

    def next_request(self):
        request = Path(self.session.name) / desktop_session.REQUEST
        while self.process.poll() is None:
            if request.is_file():
                details = json.loads(request.read_text(encoding='utf-8'))
                # Let Gradio return the confirmation and the downloader save its cancellation state.
                time.sleep(3 if details.get('cancel_download') else 1)
                return details
            time.sleep(0.2)
        raise RuntimeError(f'Сервер завершился с кодом {self.process.returncode}.')

    def close(self):
        if self.job is not None:
            self.job.close()
            self.job = None
        if self.process is not None:
            if self.process.stdin and not self.process.stdin.closed:
                self.process.stdin.close()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            self.process = None
        if self.session is not None:
            self.session.cleanup()
            self.session = None


def update(server, request):
    attempt = Path(request['attempt'])
    command = [sys.executable, '-s', '-u', '-X', 'utf8', str(attempt / 'apply_update.py'), str(ROOT), str(attempt),
               request['previous_tag'], request['tag']]
    # File replacement must finish or roll back even if the console is closed.
    with (attempt / 'updater.log').open('w', encoding='utf-8') as log, subprocess.Popen(
        command, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, encoding='utf-8',
        creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP,
    ) as helper:
        try:
            for line in helper.stdout:
                message = json.loads(line)
                if 'result' in message:
                    print(message['result'], flush=True)
                    continue
                tag = message['boot']
                print(f'Запуск Fooocus Nova {tag[1:]}...', flush=True)
                error = None
                try:
                    server.start(tag)
                except (OSError, RuntimeError) as failure:
                    error = str(failure)
                    print(error, flush=True)
                helper.stdin.write(json.dumps({'error': error}) + '\n')
                helper.stdin.flush()
        finally:
            helper.stdin.close()
        if helper.wait() or server.process is None:
            raise RuntimeError(f'Не удалось обновить приложение. Журнал: {attempt / "updater.log"}')


def run(server, open_browser):
    if open_browser:
        print('Проверка запущенного экземпляра Fooocus Nova...', flush=True)
        from devtools.reference.reference import open_running_project

        if open_running_project(server.port):
            print('Fooocus Nova уже работает. Интерфейс открыт в браузере.', flush=True)
            return
    try:
        with desktop_session.exclusive(ROOT / desktop_session.UPDATE_LOCK):
            pass
    except PermissionError as error:
        raise RuntimeError('Подождите, пока завершится восстановление или установка обновления.') from error

    server.start()
    if open_browser:
        try:
            webbrowser.open(f'http://127.0.0.1:{server.port}/')
        except (OSError, webbrowser.Error) as error:
            print(f'Не удалось открыть браузер: {error}', flush=True)
    while True:
        request = server.next_request()
        server.close()
        action = request['action']
        if action == 'shutdown':
            return
        if action == 'restart':
            print('Перезапуск Fooocus Nova...', flush=True)
            server.start()
        elif action == 'update':
            update(server, request)
        else:
            raise ValueError(f'Неизвестная команда: {action}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=7865)
    parser.add_argument('--open-browser', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--project-ui', action='store_true', help=argparse.SUPPRESS)
    params = parser.parse_args()
    if not 1 <= params.port <= 65535:
        parser.error('port must be between 1 and 65535')

    print(APP_TITLE, flush=True)
    server = Server(params.port)
    # Keep one launcher per installation and port even between server processes.
    with ExitStack() as stack:
        try:
            stack.enter_context(desktop_session.exclusive(server.runtime / f'desktop-{params.port}.lock'))
        except PermissionError:
            from devtools.reference.reference import open_running_project
            if not params.open_browser or not open_running_project(params.port):
                print('Fooocus Nova уже запускается или перезапускается.', flush=True)
            return 0
        try:
            run(server, params.open_browser)
        except KeyboardInterrupt:
            return 0
        except (OSError, RuntimeError, ValueError) as error:
            print(error, file=sys.stderr, flush=True)
            return 1
        finally:
            server.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
