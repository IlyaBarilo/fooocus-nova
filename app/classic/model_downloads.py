"""Start the model installer separately from Fooocus and display its progress."""

from dataclasses import dataclass, field
from html import escape
from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Event, Lock
import time
from uuid import uuid4

import psutil

from app.classic import flux_jobs
from installer import install
import lama_cuda
import model_picker
from ui_text import APP_NAME


ROOT = install.ROOT
INSTALLER = ROOT / 'installer/install.py'
STATUS = ROOT / 'data/runtime/classic/model-download.json'
LOG = STATUS.with_suffix('.log')
DISABLED = STATUS.with_name('no-automatic-model-downloads')
MISSING = ('Автоматическое скачивание выключено. '
           'Подготовьте файлы модели в разделе «Настройки → Модели».')
SIZE_GIB = install.model_size(install.selection(['all'])) / install.GIB
SDXL_SIZE = install.SDXL_DOWNLOAD['bytes']
PURPOSES = {
    'flux': 'GGUF Q4_K_M · генерация изображений и правка по тексту',
    'zimage': 'GGUF Q4_K_M · быстрая генерация изображений по тексту',
    'zimage-base': 'Сложные сцены, иллюстрации и фотореализм',
    'boogu-turbo-fp8': 'Фотореализм, иллюстрации и надписи',
    'ernie-image-turbo': 'Плакаты, инфографика и сложная компоновка текста',
    'qwen2512': 'Генерация по тексту и работа с надписями',
    'qwen': 'Правка изображений по тексту с кистью или для всего кадра',
    'lama': 'Удаление объектов под маской',
    'swin2sr-x2': 'Увеличение чётких фото и иллюстраций вдвое',
    'swin2sr-x4': 'Увеличение чётких фото и иллюстраций вчетверо',
    'swin2sr-lightweight': 'Быстрое увеличение картинок и превью вдвое',
    'swin2sr-realworld': 'Увеличение фото с шумом, размытием или следами сжатия',
    'swin2sr-jpeg': 'Увеличение JPEG и сглаживание артефактов сжатия',
    'realesrgan-photo': 'Увеличение фотографий и восстановление текстур',
    'realesrgan-anime': 'Увеличение аниме, комиксов и рисунков с чёткими контурами',
    'nomosuni-span': 'Двукратное увеличение фото, в том числе сжатых JPEG',
    'translate-ru-en': 'Локальный перевод русских запросов на английский',
}
GPU_MINIMUMS = {package: model_picker.MINIMUM[name] for name, package in flux_jobs.PACKAGES.items()}
GPU_MINIMUMS['qwen'] = model_picker.MINIMUM[model_picker.EDIT_QWEN]
DEVICES = {
    **{package: model_picker.vram_label(minimum) for package, minimum in GPU_MINIMUMS.items()},
    'lama': f'CPU / GPU ({lama_cuda.MINIMUM_GIB} ГБ VRAM)',
    'translate-ru-en': 'CPU',
}
start_lock = Lock()
ensure_lock = Lock()
active_job = None


class Cancelled(RuntimeError):
    """The operation that asked for a model must finish without running."""


@dataclass(frozen=True)
class DownloadJob:
    process: subprocess.Popen
    cancel_file: Path
    download_selection: str | None
    automatic: bool = False
    cancel_requested: Event = field(default_factory=Event)


@dataclass(frozen=True)
class CatalogPreview:
    directory: str
    available: bool = False
    files: dict[tuple[str, int], tuple[str, ...]] = field(default_factory=dict)

    def paths(self, names, size):
        return tuple(path for name in names for path in self.files.get((name.casefold(), size), ()))


def directory_path(directory):
    directory = directory.strip().strip('"')
    return ROOT / Path(directory).expanduser() if directory else None


def scan_catalog(directory):
    try:
        folder = directory_path(directory)
        if folder is None:
            return CatalogPreview(directory)
        items = [item for package in install.selection(['all'])
                 for item in install.manifest_for(package)['files']]
        source = install.ModelDirectory(folder, items)
        source.keys.add((install.SDXL_FILE.casefold(), SDXL_SIZE))
        matches = source.scan(strict_root=True)
    except (OSError, RuntimeError, ValueError):
        return CatalogPreview(directory)
    files = {key: tuple(path.relative_to(folder).as_posix() for path in paths) for key, paths in matches.items()}
    return CatalogPreview(directory, True, files)


def download_remaining(target, size):
    try:
        completed = target.stat().st_size if target.is_file() else 0
        if completed == size:
            return 0
        partial = target.with_name(target.name + '.part').stat().st_size
        if partial <= size:
            return size - partial
    except OSError:
        pass
    return size


def catalog_remaining(catalog, target, item, mirror, official):
    size = item['bytes']
    if catalog.paths(install.model_file_names(item), size):
        return 0
    parts = [(name, part_size) for name, part_size, _ in install.part_assets(item)
             if not catalog.paths((name,), part_size)]
    if mirror:
        return sum(download_remaining(install.CACHE / 'installer-downloads' / name, part_size)
                   for name, part_size in parts)
    if official and parts:
        return download_remaining(target, size)
    return sum(part_size for _, part_size in parts)


def catalog_files_html(paths):
    if not paths:
        return '<small>Файлы не найдены</small>'
    files = ''.join(f'<li>{escape(path)}</li>' for path in sorted(paths, key=str.casefold))
    expanded = ' open' if len(paths) == 1 else ''
    return (f'<details{expanded}><summary>Найдено файлов — {len(paths)}</summary>'
            f'<ul class="model-catalog-files">{files}</ul></details>')


def catalog_report(catalog, all_models, compatible_models, can_download):
    if catalog is None:
        return ''
    count = sum(map(len, catalog.files.values()))
    status = (f'Найдено файлов в каталоге и его подпапках — {count}.'
              if catalog.available else 'Каталог недоступен. Проверьте путь и права доступа.')
    remainder = 'По оценке осталось скачать' if can_download else 'Не хватает файлов'
    return (f'<p><strong>{status}</strong> {remainder} для всех моделей — <strong>{display_size(all_models[1])}</strong>, '
            f'для подходящих — <strong>{display_size(compatible_models[1])}</strong>.</p>'
            '<p>Файлы подобраны по имени и размеру. При установке сверяется SHA-256. '
            'Общие файлы учитываются в общем объёме один раз.</p>')


def display_size(size):
    if size < 1024:
        return f'{size} Б'
    if size >= install.GIB:
        return f'{size / install.GIB:.2f} ГБ'
    if size >= 1024**2:
        return f'{size / 1024**2:.1f} МБ'
    return f'{size / 1024:.1f} КБ'


def compatible_packages(device_mib):
    return [package for package in install.CATALOG
            if model_picker.fits_vram(device_mib, GPU_MINIMUMS.get(package, 0))]


def license_link(manifest, text=None):
    license_file = next((item for item in manifest['files']
                         if item['path'].upper() in ('LICENSE', 'LICENSE.MD', 'LICENSE.TXT')), None)
    source = license_file.get('source', manifest) if license_file else manifest
    root = f'https://huggingface.co/{source["repository"]}'
    revision = source['revision']
    url = f'{root}/blob/{revision}/{license_file["path"]}' if license_file else f'{root}/tree/{revision}'
    return f'<a href="{escape(url)}" target="_blank" rel="noopener noreferrer">{escape(text or manifest["license"])}</a>'


def inventory(sdxl_checkpoint=None, *, compatible=(), sdxl_required=0, sdxl_minimum=model_picker.MINIMUM[flux_jobs.SDXL],
              sdxl_setup=False,
              catalog=None, mirror=False, official=True, running=False, selected_cancelled=False):
    rows = []
    states = {}
    manifests = {}
    source = catalog or CatalogPreview('')

    def unavailable(minimum):
        if minimum:
            return f'<small class="model-inventory-unavailable">Недоступна · нужно {minimum} ГБ VRAM</small>'
        return ''

    for package in install.selection(['all']):
        manifest = install.manifest_for(package)
        manifests[package] = manifest
        files = []
        for path, item in install.model_files(package, manifest):
            ready = install.expected_size(path, item['bytes'])
            remaining = 0 if ready else catalog_remaining(source, path, item, mirror, official)
            files.append((item, ready, remaining))
        states[package] = files

    def remaining_files(assets):
        needed = {item['sha256']: None for item, ready, _ in assets if ready}
        for item, _, remaining in assets:
            needed.setdefault(item['sha256'], remaining)
        return needed

    missing = set()
    for package, label in install.CATALOG.items():
        packages = install.selection([package])
        assets = [file for name in packages for file in states[name]]
        files = {item['sha256']: item['bytes'] for item, _, _ in assets}
        installed = all(ready for _, ready, _ in assets)
        if not installed:
            missing.add(package)
        status = 'Загружено' if installed else 'Не загружено'
        if package not in compatible:
            status += unavailable(GPU_MINIMUMS.get(package, 0))
        size = display_size(sum(files.values()))
        purpose = PURPOSES.get(package, '')
        links = [license_link(manifests[name], None if name == package else
                              'Qwen3-4B' if name == install.SHARED_ENCODER else 'Адаптер') for name in packages]
        remainder = 'К скачиванию' if mirror or official else 'Не хватает'
        needed = remaining_files(assets)
        catalog_info = f'<strong>{remainder} — {display_size(sum(size or 0 for size in needed.values()))}</strong>'
        if catalog and catalog.available:
            paths = set()
            for item, _, _ in assets:
                paths.update(catalog.paths(install.model_file_names(item), item['bytes']))
                for name, part_size, _ in install.part_assets(item):
                    paths.update(catalog.paths((name,), part_size))
            catalog_info += catalog_files_html(paths)
        checkbox = (f'<input type="checkbox" data-model-package="{escape(package)}" '
                    f'data-model-files="{escape(json.dumps(needed, separators=(",", ":")))}"'
                    f'{" disabled" if installed else ""}>')
        rows.append(f'<tr><th scope="row"><label class="model-inventory-choice">{checkbox}'
                    f'<span>{escape(label)}</span></label></th><td>{escape(purpose)}</td>'
                    f'<td>{DEVICES.get(package, "CPU / GPU (8 ГБ VRAM)")}</td><td>{size}</td>'
                    f'<td>{" · ".join(links)}</td><td>{status}</td><td class="model-catalog-cell">{catalog_info}</td></tr>')

    def summary(packages):
        assets = [file for name in install.selection(list(packages)) for file in states[name]] if packages else []
        return len(missing.intersection(packages)), sum(size or 0 for size in remaining_files(assets).values())

    total = len(rows)
    sdxl_label = flux_jobs.SDXL
    sdxl_name = install.SDXL_NAME
    sdxl_size = display_size(SDXL_SIZE)
    sdxl_status = 'Не загружено'
    sdxl_catalog = 'Локальные веса'
    if sdxl_setup:
        disabled = ' disabled' if running or not official else ''
        sdxl_catalog = (f'<button type="button" class="sdxl-install"{disabled}>'
                        f'Установить {install.SDXL_NAME}</button>')
        if not official:
            sdxl_catalog += '<small>Включите «Использовать источники проектов».</small>'
    if sdxl_checkpoint is not None:
        try:
            sdxl_size = display_size(sdxl_checkpoint.stat().st_size)
        except OSError:
            pass
        else:
            sdxl_status = 'Загружено'
            if sdxl_checkpoint.name.casefold() == install.SDXL_FILE.casefold():
                sdxl_catalog = 'Установлено'
            else:
                sdxl_name = sdxl_checkpoint.name
    if catalog and catalog.available and not sdxl_setup:
        sdxl_catalog += catalog_files_html(catalog.paths((install.SDXL_FILE,), SDXL_SIZE))
    rows.insert(0, f'<tr><th scope="row">{sdxl_label}<br><small>{escape(sdxl_name)}</small></th>'
                   f'<td>Генерация изображений и правка в {APP_NAME}'
                   f'<br><small>{install.SDXL_NAME} загружается отдельно из репозитория RunDiffusion.</small></td>'
                   f'<td>{model_picker.vram_label(sdxl_minimum)}</td><td>{sdxl_size}</td>'
                   f'<td><a href="{install.SDXL_DOWNLOAD["source"]}#commercial-use" '
                   'target="_blank" rel="noopener noreferrer">Условия RunDiffusion</a><br>'
                   f'<a href="{install.SDXL_DOWNLOAD["license"]}" target="_blank" rel="noopener noreferrer">'
                   'CreativeML Open RAIL-M</a><br>'
                   '<small>Для платного API требуется разрешение RunDiffusion. Для своего чекпойнта смотрите условия автора.</small></td>'
                   f'<td>{sdxl_status}{unavailable(sdxl_required)}</td><td class="model-catalog-cell">{sdxl_catalog}</td></tr>')
    return (f'<div class="model-inventory-scroll"><table class="model-inventory"><thead>'
            '<tr><th scope="col">Модель</th><th scope="col">Назначение</th><th scope="col">Устройство</th>'
            '<th scope="col">Размер</th>'
            '<th scope="col">Лицензия</th><th scope="col">Состояние</th><th scope="col">Каталог и загрузка</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>'
            f'<p>Загружено {total - len(missing)} из {total} пакетов загрузчика · '
            f'Полный набор {SIZE_GIB:.1f} ГБ уникальных файлов.</p>'
            '<button type="button" id="model-download-selected" class="primary" disabled '
            f'data-busy="{int(running)}" data-cancelled="{int(selected_cancelled)}" '
            f'data-online="{int(mirror or official)}">Скачать выбранные · 0 Б</button>',
            summary(install.CATALOG), summary(compatible))


def selected_packages(names):
    if not isinstance(names, list) or not all(isinstance(name, str) and name in install.CATALOG for name in names):
        raise ValueError('Выберите модели из списка.')
    return install.selection(names) if names else []


def button_label(summary, *, compatible=False, catalog=False):
    count, size = summary
    if not count:
        return 'Скачать подходящие · всё загружено' if compatible else 'Проверить скачанные модели'
    group = 'подходящие' if compatible else 'все'
    if catalog and not size:
        return f'Установить {group} ({count}) · 0 Б к скачиванию'
    return f'Скачать {group} ({count}) · {display_size(size)}'


def resume_button_label(state, summary, *, catalog=False):
    remaining = summary[1]
    if not catalog and state.get('total_bytes') and state.get('model') != 'Среда выполнения':
        received = state.get('done_bytes', 0)
        if state.get('source') == 'Каталог':
            # A local copy stages the current file and discards it on cancellation.
            received = max(0, received - state.get('file_done', 0))
        remaining = max(0, state['total_bytes'] - received)
    return f'Продолжить загрузку · осталось {display_size(remaining)}'


def status():
    try:
        state = json.loads(STATUS.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        state = {}
    if (state.get('state') == 'cancelled' and state.get('download_selection') == 'all'
            and state.get('source') == 'Проверка' and state.get('total_bytes') == 0):
        state['download_selection'] = 'verify'
    job = active_job
    if job is not None:
        process = job.process
        running = process.poll() is None
        if job.cancel_requested.is_set():
            if state.get('pid') != process.pid:
                state = {}
            if running:
                phase = 'cancelling'
            else:
                job.cancel_file.unlink(missing_ok=True)
                phase = 'cancelled'
            return {**state, 'state': phase, 'pid': process.pid, 'download_selection': job.download_selection}
        if state.get('pid') != process.pid:
            if running:
                state = {'state': 'running', 'pid': process.pid, 'download_selection': job.download_selection}
            elif process.returncode:
                operation = 'проверку моделей' if job.download_selection == 'verify' else 'загрузчик'
                return {'state': 'error', 'pid': process.pid, 'download_selection': job.download_selection,
                        'message': f'Не удалось запустить {operation}. Подробности в data/runtime/classic/model-download.log.'}
        if running and state.get('state') == 'running':
            return {**state, 'cancel_token': job.cancel_file.stem}
    if state.get('state') == 'running':
        try:
            if str(INSTALLER) in psutil.Process(state['pid']).cmdline():
                return state
        except (psutil.Error, KeyError, TypeError, ValueError):
            pass
        operation = 'Проверка прервана.' if state.get('download_selection') == 'verify' else 'Загрузка прервана.'
        return {**state, 'state': 'error', 'message': operation + ' Нажмите кнопку ещё раз.'}
    return state


def packages_ready(packages):
    return all(install.expected_size(path, item['bytes']) for package in packages
               for path, item in install.model_files(package, install.manifest_for(package)))


def runtime_missing(packages, *, check_core=True):
    needs_modern = bool(install.MODERN.intersection(packages)) and not flux_jobs.runtime_ready(packages, check_core=check_core)
    needs_translation = 'translate-ru-en' in packages and find_spec('sentencepiece') is None
    return needs_modern or needs_translation


def automatic_disabled():
    return DISABLED.is_file()


def set_automatic_disabled(disabled):
    with start_lock:
        if disabled:
            DISABLED.parent.mkdir(parents=True, exist_ok=True)
            DISABLED.touch()
            job = active_job
            if job is not None and job.automatic and job.process.poll() is None:
                _request_cancel(job)
        else:
            DISABLED.unlink(missing_ok=True)


def _request_cancel(job):
    job.cancel_file.touch()
    job.cancel_requested.set()


def cancel(token):
    with start_lock:
        job = active_job
        if token and job is not None and status().get('cancel_token') == token:
            _request_cancel(job)


def _launch(args, download_selection, *, automatic=False):
    global active_job
    cancel_file = STATUS.with_name(f'{uuid4().hex}.cancel')
    command = [sys.executable, '-u', '-X', 'utf8', str(INSTALLER), '--models-only',
               '--status-file', str(STATUS), '--cancel-file', str(cancel_file), *args]
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open('w', encoding='utf-8') as log:
        process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    active_job = DownloadJob(process, cancel_file, download_selection, automatic=automatic)
    return active_job


def start_sdxl(*, automatic):
    with start_lock:
        if automatic and automatic_disabled():
            raise ValueError(MISSING)
        if status().get('state') in ('running', 'cancelling'):
            raise ValueError('Дождитесь окончания текущей загрузки или проверки моделей.')
        return _launch(['--download-selection', install.SDXL_SELECTION], install.SDXL_SELECTION, automatic=automatic)


def start(directory, address, official, packages=None, *, lama_device=None, download_selection=None, automatic=False):
    with start_lock:
        if automatic:
            if automatic_disabled():
                raise ValueError(MISSING)
            download_selection = 'automatic'
        if status().get('state') in ('running', 'cancelling'):
            return
        folder = directory_path(directory)
        release = install.mirror_base(address.strip().rstrip('/'))
        if not (folder or release or official or download_selection == 'verify'):
            raise ValueError('Укажите каталог или релиз GitHub либо включите источники проектов.')
        requested = install.selection(['all']) if packages is None else list(packages)
        args = []
        if lama_device is not None:
            args.extend(['--lama-device', str(lama_device)])
        else:
            args.extend(['--models', *(requested if packages is not None else ['all'])])
        if packages is not None and lama_device is None:
            args.extend(['--exact-models', '--missing-only'])
        if download_selection != 'verify' and runtime_missing(requested):
            args.append('--with-runtime')
        if folder:
            args.extend(['--folder', str(folder)])
        if release:
            args.extend(['--release', release])
        if not official:
            args.append('--no-official')
        if download_selection is not None:
            args.extend(['--download-selection', download_selection])
        return _launch(args, download_selection, automatic=automatic)


def ensure(packages, directory, release, official, *, lama_device=None):
    if lama_device is not None and os.name != 'nt':
        if automatic_disabled() and not lama_cuda.runtime_ready(lama_device):
            raise ValueError(MISSING)
        lama_cuda.prepare(directory, release, official, lama_device)
        return
    if not packages and lama_device is None:
        return

    def ready():
        if lama_device is not None:
            return lama_cuda.runtime_ready(lama_device)
        return not runtime_missing(packages) and packages_ready(packages)

    with ensure_lock:
        while True:
            if ready():
                return
            if automatic_disabled():
                raise ValueError(MISSING)
            if os.name != 'nt' and runtime_missing(packages, check_core=False):
                raise ValueError('Установите зависимости выбранной функции в текущем Python. '
                                 'Для генераторов см. app/flux/requirements.txt и app/flux/comfy-requirements.txt. '
                                 'Для перевода нужен SentencePiece.')
            job = start(directory, release, official, packages, lama_device=lama_device, automatic=True)
            if job is None:
                while status().get('state') in ('running', 'cancelling'):
                    time.sleep(0.25)
                continue
            returncode = job.process.wait()
            with start_lock:
                state = status()
                cancelled = job.cancel_requested.is_set() or (
                    state.get('pid') == job.process.pid and state.get('state') == 'cancelled'
                )
                if not cancelled and returncode:
                    message = state.get('message') or f'Загрузчик модели завершился с кодом {returncode}.'
                    try:
                        log_tail = LOG.read_text(encoding='utf-8', errors='replace')[-8000:].strip()
                    except OSError:
                        log_tail = ''
                    if log_tail:
                        print(log_tail, file=sys.stderr, flush=True)
                    raise ValueError(message)
            if cancelled:
                raise Cancelled('Загрузка отменена. Повторите действие, чтобы продолжить.')
            if not ready():
                raise ValueError('Загрузка завершилась, но часть файлов недоступна. Проверьте журнал загрузки.')
            return


def remaining_time(seconds):
    if seconds is None:
        return 'рассчитывается'
    minutes, seconds = divmod(max(0, round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f'{hours} ч {minutes} мин'
    if minutes:
        return f'{minutes} мин {seconds} с'
    return f'{seconds} с'


def presentation(state, *, compact=False):
    phase = state.get('state')
    verification = state.get('download_selection') == 'verify'
    automatic = state.get('download_selection') == 'automatic'
    checking_file = state.get('source') == 'Проверка'
    volume = state.get('total_bytes', 0)
    done = state.get('done_bytes', 0)
    if volume:
        done = min(done, volume)
    received = f'Получено {display_size(done)}'
    if volume:
        received += f' из {display_size(volume)}'
    if phase == 'running':
        token = state.get('cancel_token')
        cancel_label = 'Отменить проверку' if verification else 'Отменить загрузку'
        if automatic:
            cancel_label = 'Отменить'
        button = (f'<button type="button" class="model-download-cancel" data-download-cancel="{escape(token)}">'
                  f'{cancel_label}</button>' if token else '')
        current, total = state.get('current', 0), state.get('total', 0)
        if total:
            stage = 'Сверка SHA-256' if checking_file else state['source']
            summary = f"{current}/{total} файлов · {state['model']}"
            text = escape(f"{summary} · {state['filename']} · {stage}")
            file_size, file_done = state.get('file_size', 0), state.get('file_done', 0)
            details = ''
            if volume and not checking_file:
                details = received
                if state.get('bytes_per_second'):
                    details += f' · {display_size(state["bytes_per_second"])}/с'
                details += f' · Осталось: {remaining_time(state.get("remaining_seconds"))}'
            caption = f'{details or stage} · {summary}'
            if file_size:
                count = 'Проверено в текущем файле' if checking_file else 'Текущий файл'
                file_progress = f'{count} — {display_size(file_done)} из {display_size(file_size)}'
                details = '<br>'.join(filter(None, (details, file_progress)))
                if automatic:
                    caption = f'{file_progress} · {caption}'
            if checking_file:
                progress_value, progress_max = current - 1 + (file_done / file_size if file_size else 0), total
            else:
                progress_value, progress_max = (done, volume) if volume else (current - 1, total)
            label = ' aria-label="Сверка файлов"' if checking_file else ' aria-label="Загрузка модели"'
            progress = f'<progress value="{progress_value}" max="{progress_max}"{label if compact else ""}></progress>'
            if compact:
                description = f'{text} · {details.replace("<br>", " · ")}' if details else text
                return (f'<div data-download-running role="status">{progress}'
                        f'<p class="workspace-download-summary" title="{description}">{escape(caption)}</p>{button}</div>')
            return (f'<div data-download-running role="status">'
                    f'{progress}<p>{text}</p><p>{details}</p>{button}</div>')
        preparation = 'Подготовка проверки моделей…' if verification else 'Подготовка загрузчика моделей…'
        return (f'<div data-download-running role="status">'
                f'<p class="workspace-download-summary">{preparation}</p>{button}</div>')
    if phase == 'cancelling':
        message = 'Останавливаем проверку…' if verification else f'Останавливаем загрузку… · {received}'
        return f'<div data-download-running role="status"><p class="workspace-download-summary">{message}</p></div>'
    if phase == 'cancelled':
        if verification:
            return '<div role="status"><p>Проверка отменена.</p></div>'
        return f'<div role="status"><p>Загрузка отменена.</p><p>{received}</p></div>'
    if phase == 'ready':
        if state.get('download_selection') == install.SDXL_SELECTION:
            return f'<div role="status">{install.SDXL_NAME} установлена. SHA-256 проверена.</div>'
        outcome = 'Проверка моделей завершена.' if verification else 'Выбранные пакеты готовы.'
        return f'<div role="status">{outcome}</div>'
    if phase == 'error':
        return f'<div role="status">{escape(state["message"])}</div>'
    return ''


POLL = """() => {
    if (!window.fooocusDownloadCancel) {
        window.fooocusDownloadCancel = true;
        document.addEventListener('click', event => {
            const button = event.target.closest('[data-download-cancel]');
            if (!button) return;
            button.disabled = true;
            window.fooocusDownloadToken = button.dataset.downloadCancel;
            document.getElementById('model-download-cancel-trigger')?.click();
        });
    }
    const inventory = document.getElementById('model-download-inventory');
    if (inventory && !inventory.dataset.selectionReady) {
        inventory.dataset.selectionReady = 'true';
        const checked = new Set();
        let submitted = [];
        const choices = () => [...inventory.querySelectorAll('input[data-model-package]')];
        const formatSize = bytes => {
            if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(2)} ГБ`;
            if (bytes >= 1024 ** 2) return `${(bytes / 1024 ** 2).toFixed(1)} МБ`;
            if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} КБ`;
            return `${bytes} Б`;
        };
        const updateSelection = () => {
            const button = inventory.querySelector('#model-download-selected');
            if (!button) return;
            const selected = [];
            const files = new Map();
            for (const input of choices()) {
                const id = input.dataset.modelPackage;
                if (input.disabled) {
                    checked.delete(id);
                    submitted = submitted.filter(packageId => packageId !== id);
                }
                input.checked = checked.has(id);
                if (!input.checked) continue;
                selected.push(id);
                for (const [hash, remaining] of Object.entries(JSON.parse(input.dataset.modelFiles))) {
                    // A complete shared file can serve every selected package.
                    if (remaining === null || !files.has(hash)) files.set(hash, remaining);
                }
            }
            const bytes = [...files.values()].reduce((total, size) => total + (size ?? 0), 0);
            const count = selected.length ? ` (${selected.length})` : '';
            let label = `Скачать выбранные${count} · ${formatSize(bytes)}`;
            if (selected.length && !bytes) label = `Установить выбранные${count} · 0 Б к скачиванию`;
            if (bytes && button.dataset.online === '0') label = `Установить выбранные${count} · не хватает ${formatSize(bytes)}`;
            if (bytes && button.dataset.online === '1' && button.dataset.cancelled === '1'
                && submitted.length === selected.length && submitted.every((id, index) => id === selected[index])) {
                label = `Продолжить загрузку${count} · осталось ${formatSize(bytes)}`;
            }
            button.disabled = !selected.length || button.dataset.busy === '1';
            if (button.textContent !== label) button.textContent = label;
        };
        inventory.addEventListener('change', event => {
            if (!event.target.matches('input[data-model-package]')) return;
            const id = event.target.dataset.modelPackage;
            if (event.target.checked) checked.add(id);
            else checked.delete(id);
            updateSelection();
        });
        inventory.addEventListener('click', event => {
            if (!event.target.closest('#model-download-selected')) return;
            const selected = choices().filter(input => input.checked && !input.disabled).map(input => input.dataset.modelPackage);
            if (!selected.length) return;
            submitted = selected;
            window.fooocusSelectedModels = selected;
            document.getElementById('model-download-selected-trigger')?.click();
        });
        new MutationObserver(updateSelection).observe(inventory, {childList: true, subtree: true});
        updateSelection();
    }
    const refresh = () => document.getElementById('model-download-poll')?.click();
    refresh();
    clearInterval(window.fooocusModelDownloadPoll);
    window.fooocusModelDownloadPoll = setInterval(refresh, 1000);
}"""
