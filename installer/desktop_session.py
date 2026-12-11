"""Commands shared by the Windows console launcher and its local web server."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
from threading import Lock


ENV = 'FOOOCUS_NOVA_DESKTOP_SESSION'
REQUEST = 'request.json'
READY = 'ready.txt'
RUNTIME = Path('data/runtime/classic')
UPDATE_LOCK = RUNTIME / 'release-update.lock'
request_lock = Lock()


def directory():
    value = os.environ.get(ENV)
    return Path(value) if os.name == 'nt' and value else None


def admit_server():
    # The launcher closes this pipe if it cannot attach the server to its Windows job.
    return directory() is None or sys.stdin.read(1) == '1'


def marker():
    session = directory()
    return f'nova-session-{session.name}' if session else None


def startup_status(message):
    if directory() is not None:
        print(message, flush=True)


def mark_ready(title):
    session = directory()
    pending = session / 'ready.tmp'
    pending.write_text(title, encoding='utf-8')
    pending.replace(session / READY)


@contextmanager
def exclusive(path):
    import msvcrt

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as stream:
        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        yield


def request(action, **details):
    session = directory()
    if session is None:
        raise RuntimeError('Запустите приложение через Fooocus-Nova.bat.')
    path = session / REQUEST
    pending = path.with_suffix('.tmp')
    with request_lock:
        if path.exists():
            raise RuntimeError('Выключение или перезапуск уже выполняется.')
        try:
            pending.write_text(json.dumps({'action': action, **details}), encoding='utf-8')
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)
