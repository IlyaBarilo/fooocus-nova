"""Check and download published Fooocus Nova Windows releases."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from threading import Lock, Timer
import time
from uuid import uuid4

import psutil

from app.classic.release_version import read_release_version, version_from_tag
from installer import apply_update, install


REPOSITORY = 'IlyaBarilo/fooocus-nova'
LATEST = f'https://api.github.com/repos/{REPOSITORY}/releases/latest'
DOWNLOADS = f'https://github.com/{REPOSITORY}/releases/download'
UPDATE_DIR = install.ROOT / 'updates'
download_lock = Lock()
restart_process = None


@dataclass(frozen=True)
class WindowsRelease:
    tag: str
    version: str
    size: int | None

    @property
    def filename(self):
        return f'Fooocus-Nova-Windows-{self.tag}.zip'

    @property
    def path(self):
        return UPDATE_DIR / self.tag / self.filename

    def newer_than(self, installed):
        if installed is None:
            return True

        def parts(version):
            return tuple(map(int, (version + '.0.0.0').split('.')[:4]))

        return parts(self.version) > parts(installed)


def read_github(address, *, missing_ok=False):
    curl = 'curl.exe' if os.name == 'nt' else 'curl'
    try:
        response = subprocess.run(
            [curl, '--silent', '--show-error', '--location', '--max-time', '15', '--max-filesize', '1048576',
             '--user-agent', 'Fooocus-Nova', '--write-out', '\n%{http_code}', address],
            capture_output=True, timeout=20, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )
    except subprocess.TimeoutExpired as error:
        raise TimeoutError('GitHub не ответил вовремя.') from error
    if response.returncode:
        raise OSError(response.stderr.decode('utf-8', errors='replace').strip() or f'Ошибка соединения ({response.returncode}).')
    content, _, status = response.stdout.rpartition(b'\n')
    if status == b'404' and missing_ok:
        return None
    if status != b'200':
        raise OSError(f'GitHub ответил HTTP {status.decode("ascii", errors="replace")}.')
    return content


def latest_release():
    response = read_github(LATEST, missing_ok=True)
    if response is None:
        return None
    release = json.loads(response)
    tag = release['tag_name']
    version = version_from_tag(tag)
    archive = f'Fooocus-Nova-Windows-{tag}.zip'
    assets = {asset['name']: asset for asset in release['assets'] if asset.get('state') == 'uploaded'}
    size = assets.get(archive, {}).get('size')
    if archive + '.sha256' not in assets or type(size) is not int or size <= 0:
        size = None
    return WindowsRelease(tag, version, size)


def checksum_digest(text, filename):
    checksum = text.split()
    if (len(checksum) != 2 or not re.fullmatch(r'[0-9a-fA-F]{64}', checksum[0])
            or checksum[1] != filename):
        raise ValueError('Некорректная контрольная сумма пакета.')
    return checksum[0].lower()


def download_release(release, transfer=None) -> Path:
    if release.size is None:
        raise ValueError('Windows-пакет и контрольная сумма ещё не опубликованы.')
    address = f'{DOWNLOADS}/{release.tag}/{release.filename}'
    with download_lock:
        checksum = read_github(address + '.sha256').decode('ascii')
        digest = checksum_digest(checksum, release.filename)
        target = release.path
        try:
            install.download(address, target, release.size, digest, transfer=transfer)
        except ValueError as error:
            raise ValueError('Контрольная сумма SHA-256 скачанного пакета не совпала.') from error
        target.with_suffix('.zip.sha256').write_text(checksum, encoding='ascii')
        return target


def last_install_result():
    try:
        return (UPDATE_DIR / 'last-update.txt').read_text(encoding='utf-8')
    except OSError:
        return ''


def install_after_restart(release, port, host='127.0.0.1'):
    global restart_process
    installed = read_release_version()
    root = install.ROOT
    if os.name != 'nt' or installed is None or (root / '.git').exists():
        raise ValueError('Установка обновлений доступна в Windows-сборке.')
    if release is None or release.size is None or not release.newer_than(installed):
        raise ValueError('Сначала скачайте более новую версию.')
    if host not in ('127.0.0.1', 'localhost', '::1'):
        host = '127.0.0.1'

    with download_lock:
        if restart_process is not None and restart_process.poll() is None:
            raise ValueError('Обновление уже выполняется.')
        archive = release.path
        checksum = archive.with_suffix('.zip.sha256').read_text(encoding='ascii')
        if not install.matches(archive, release.size, checksum_digest(checksum, release.filename)):
            raise ValueError('ZIP изменился. Скачайте обновление снова.')

        for path in apply_update.MANAGED:
            if (root / path).resolve() != root / path:
                raise ValueError(f'Путь {path} перенаправлен за пределы ожидаемой структуры сборки.')
        attempt = archive.parent / f'install-{uuid4().hex[:12]}'
        apply_update.stage_archive(archive, attempt / 'staging', release.tag)
        helper = attempt / 'apply_update.py'
        shutil.copyfile(apply_update.__file__, helper)
        log_path = attempt / 'updater.log'
        process = psutil.Process()
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
        with log_path.open('w', encoding='utf-8') as log:
            restart_process = subprocess.Popen(
                [sys.executable, '-s', '-u', '-X', 'utf8', str(helper), str(root), str(attempt),
                 str(process.pid), str(process.create_time()), str(port), f'v{installed}', release.tag, host],
                cwd=root, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, creationflags=flags,
            )
        until = time.monotonic() + 8
        while time.monotonic() < until and restart_process.poll() is None:
            if (attempt / 'ready').is_file():
                Timer(1.0, os._exit, args=(0,)).start()
                return
            time.sleep(0.1)
        apply_update.stop_process(restart_process)
        raise RuntimeError(f'Не удалось запустить помощник обновления. Журнал: {log_path}')
