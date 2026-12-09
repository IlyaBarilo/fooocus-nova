"""History thumbnails, per-frame metadata, and retention for Fooocus outputs."""
from datetime import datetime
from html import escape
import json
import os
from pathlib import Path
import tempfile
from threading import RLock, Thread
import time
from urllib.parse import quote, unquote

from PIL import Image, PngImagePlugin

import output_history
import flux_jobs
from ui_text import APP_TITLE, mode_name


log_lock = RLock()
KEEP_ALL_HISTORY = Path(__file__).resolve().parents[2] / 'local/runtime/classic/keep-all-history'
retention_thread = None


def save_fooocus_frame(pixels, metadata, metadata_parser=None, output_format=None):
    """Keep the upstream Fooocus image formats and store parameters with the frame."""
    import args_manager
    from modules import config
    from modules.flags import OutputFormat
    from modules.meta_parser import get_exif
    from modules.util import generate_temp_filename

    save_to_history = not args_manager.args.disable_image_log
    folder = config.path_outputs if save_to_history else config.temp_path
    output_format = output_format or config.default_output_format
    _, filename, _ = generate_temp_filename(folder=folder, extension=output_format)
    path = Path(filename)
    image = Image.fromarray(pixels)
    options = {}
    if metadata_parser is not None:
        parameters = metadata_parser.to_string(metadata.copy())
        scheme = metadata_parser.get_scheme().value
        if output_format == OutputFormat.PNG.value and parameters:
            pnginfo = PngImagePlugin.PngInfo()
            pnginfo.add_text('parameters', parameters)
            pnginfo.add_text('fooocus_scheme', scheme)
            options['pnginfo'] = pnginfo
        elif output_format in (OutputFormat.JPEG.value, OutputFormat.WEBP.value):
            exif = get_exif(parameters, scheme)
            exif[0x0131] = APP_TITLE  # EXIF Software
            options['exif'] = exif
    if output_format == OutputFormat.JPEG.value:
        options.update(quality=95, optimize=True, progressive=True)
    elif output_format == OutputFormat.WEBP.value:
        options.update(quality=95, lossless=False)

    with log_lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path, **options)
        if save_to_history:
            values = {key: value for _, key, value in metadata}
            sidecar = path.with_suffix(path.suffix + '.history.json')
            write_text(sidecar, json.dumps({'fooocus': values}, ensure_ascii=False))
    return filename


def write_text(path, text):
    handle = tempfile.NamedTemporaryFile('w', dir=path.parent, encoding='utf-8', delete=False)
    temp = Path(handle.name)
    try:
        with handle:
            handle.write(text)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def prompt_rows(prompts):
    rows = {}
    if 'original' in prompts:
        rows['Исходный запрос'] = prompts['original']
    if 'submitted' in prompts and prompts['submitted'] != prompts.get('original'):
        rows['Английский перевод'] = prompts['submitted']
    effective = prompts.get('effective')
    if effective is not None:
        rows['Запрос, переданный модели'] = '\n'.join(effective) if isinstance(effective, list) else effective
    return rows


def vram_text(metrics):
    peak, total = metrics.get('peak_vram_bytes'), metrics.get('total_vram_bytes')
    if peak is None or not total:
        return 'нет данных'
    return f'{peak / 2**30:.1f} из {total / 2**30:.1f} ГБ'


def upscale_rows(metrics, size):
    if not isinstance(metrics, dict) or 'seconds' not in metrics or 'device' not in metrics:
        return {}
    width = metrics.get('width', size[0])
    height = metrics.get('height', size[1])
    rows = {'Итоговое разрешение': f'{width} × {height}',
            'Время обработки': f'{metrics["seconds"]:.1f} с', 'Устройство': metrics['device']}
    if metrics['device'] == 'GPU':
        rows['VRAM'] = vram_text(metrics)
    return rows


def record(root, key, metrics=None, prompts=None):
    path = output_history.image_path(root, key)
    with Image.open(path) as image:
        width, height = image.size
    if prompts:
        prompts = dict(prompts)
        if 'effective' not in prompts:
            embedded = flux_jobs.read_metadata(path) or {}
            if 'effective_prompt' in embedded:
                prompts['effective'] = embedded['effective_prompt']
    with log_lock:
        sidecar = path.with_suffix(path.suffix + '.history.json')
        data = json.loads(sidecar.read_text(encoding='utf-8')) if sidecar.exists() else {}
        if metrics is not None:
            data['generation'] = dict(metrics, width=width, height=height)
        if prompts:
            data['prompts'] = prompts
        write_text(sidecar, json.dumps(data, ensure_ascii=False, indent=2))


def today_only():
    return not KEEP_ALL_HISTORY.is_file()


def delete_history(root, *, before=None, confirmed_count=None):
    root = Path(root).resolve()
    with log_lock:
        paths = [root / key for key in output_history.list_images(root, before=before)]
        if confirmed_count is not None:
            count = sum(not path.is_symlink() for path in paths)
            if count and count != confirmed_count:
                return count
        return _delete_history_paths(paths)


def _delete_history_paths(paths):
    removed = failed = 0
    days = set()
    incomplete_days = set()
    for path in paths:
        if path.is_symlink():
            incomplete_days.add(path.parent)
            continue
        days.add(path.parent)
        try:
            path.unlink()
        except OSError:
            incomplete_days.add(path.parent)
            failed += 1
            continue
        removed += 1
        try:
            path.with_suffix(path.suffix + '.history.json').unlink(missing_ok=True)
        except OSError:
            failed += 1
    for day in days - incomplete_days:
        daily = day / 'log.html'
        try:
            if (not daily.is_symlink() and daily.is_file()
                    and b'<!--fooocus-log-split-->' in daily.read_bytes()):
                daily.unlink()
        except OSError:
            failed += 1
    return removed, failed


def delete_previous_days(root):
    with log_lock:
        return delete_history(root, before=datetime.now().date().isoformat()) if today_only() else (0, 0)


def set_today_only(root, enabled, *, confirmed_count=0):
    """Return the count awaiting confirmation or the result of the cleanup."""
    with log_lock:
        if enabled:
            before = datetime.now().date().isoformat()
            root = Path(root).resolve()
            paths = [root / key for key in output_history.list_images(root, before=before)]
            if not today_only():
                count = sum(not path.is_symlink() for path in paths)
                if count and count != confirmed_count:
                    return count
            KEEP_ALL_HISTORY.unlink(missing_ok=True)
            return _delete_history_paths(paths)
        KEEP_ALL_HISTORY.parent.mkdir(parents=True, exist_ok=True)
        KEEP_ALL_HISTORY.touch()
        return 0, 0


def start_retention(root):
    global retention_thread

    def run():
        while True:
            time.sleep(60)
            try:
                delete_previous_days(root)
            except OSError as error:
                print(f'Очистка истории: {error}', flush=True)

    with log_lock:
        if retention_thread is None:
            delete_previous_days(root)
            retention_thread = Thread(target=run, daemon=True)
            retention_thread.start()


def thumbnails(root, selected):
    buttons = []
    for key in output_history.list_images(root):
        path = (Path(root) / key).resolve()
        url = quote(path.as_posix(), safe='/:')
        label = escape(key, quote=True)
        try:
            timestamp = frame_date(path)
        except OSError:
            continue
        pressed = 'true' if key == selected else 'false'
        buttons.append(f'<button type="button" data-frame="{label}" title="{label}" aria-pressed="{pressed}">'
                       f'<img src="file={url}" loading="lazy" alt=""><span>{timestamp}</span></button>')
    return '<div class="history-list">' + ''.join(buttons) + '</div>' if buttons else 'История пока пуста.'


def frame_date(path):
    try:
        stamp = datetime.strptime(path.name[:19], '%Y-%m-%d_%H-%M-%S')
    except ValueError:
        stamp = datetime.fromtimestamp(path.stat().st_mtime)
    return stamp.strftime('%d.%m.%Y %H:%M:%S')


def original_parameters(path, image):
    from modules.meta_parser import read_info_from_image
    parameters, _ = read_info_from_image(image)
    if isinstance(parameters, dict):
        return parameters
    if isinstance(parameters, str):
        return {'Параметры Fooocus': parameters}
    daily = path.with_name('log.html')
    if daily.is_file():
        marker = f'<div id="{path.name.replace(".", "_")}" class="image-container">'
        _, found, entry = daily.read_text(encoding='utf-8').partition(marker)
        if found:
            before_button, button, encoded = entry.partition("to_clipboard('")
            if button and '<div id=' not in before_button:
                data = json.loads(unquote(encoded.split("'", 1)[0]))
                if isinstance(data, dict):
                    return data
    return {}


def details(path, key):
    sidecar = path.with_suffix(path.suffix + '.history.json')
    saved = json.loads(sidecar.read_text(encoding='utf-8')) if sidecar.is_file() else {}
    fooocus = saved.pop('fooocus', None)
    with Image.open(path) as image:
        size = image.size
        rows = {'Дата и время': frame_date(path), 'Размер': f'{image.width} × {image.height}'}
        parameters = flux_jobs.read_metadata(path) or (fooocus if fooocus is not None else original_parameters(path, image))
    parameters.update(saved)
    if parameters.get('operation') == 'upscale':
        upscale = upscale_rows(parameters.pop('upscale', {}), size)
        if upscale:
            rows.pop('Размер')
            rows.update(upscale)
    generation = parameters.pop('generation', {})
    prompts = parameters.pop('prompts', {})
    effective = parameters.pop('effective_prompt', None)
    if effective is not None:
        prompts.setdefault('effective', effective)
    rows.update(prompt_rows(prompts))
    if 'original' in prompts:
        parameters.pop('prompt', None)
        parameters.pop('instruction', None)
        parameters.pop('Prompt', None)
    if 'mode' in generation:
        generation['mode'] = mode_name(generation['mode'])
    labels = {'model': 'Модель', 'status': 'Статус', 'mode': 'Режим', 'steps': 'Шаги', 'seed': 'Начальное число',
              'prompt': 'Промпт', 'negative_prompt': 'Негативный промпт', 'instruction': 'Запрос правки',
              'base_model': 'Модель', 'operation': 'Операция', 'parent': 'Исходный кадр',
              'styles': 'Стили', 'performance': 'Режим', 'prompt_expansion': 'Расширение запроса Fooocus',
              'resolution': 'Разрешение', 'guidance_scale': 'Следование запросу (CFG)', 'sharpness': 'Резкость',
              'adm_guidance': 'Параметры ADM', 'refiner_model': 'Модель доработки',
              'refiner_switch': 'Момент перехода к доработке', 'refiner_swap_method': 'Способ перехода к доработке',
              'overwrite_switch': 'Шаг перехода к доработке', 'adaptive_cfg': 'Имитация CFG', 'clip_skip': 'Пропуск CLIP',
              'sampler': 'Сэмплер', 'scheduler': 'Планировщик', 'vae': 'VAE', 'freeu': 'FreeU', 'version': 'Версия',
              'metadata_scheme': 'Формат метаданных', 'revision': 'Ревизия модели'}
    rows.update({label: generation[key] for key, label in labels.items() if key in generation})
    for field in ('seconds', 'batch_count'):
        value = generation.get(field)
        if value is not None:
            name, display = ('Время генерации', f'{value:.1f} с') if field == 'seconds' else ('Кадров в запуске', value)
            rows[name] = display
    if generation.get('total_vram_bytes'):
        rows['Пик VRAM'] = vram_text(generation)
    for field, value in parameters.items():
        if field not in ('width', 'height'):
            if field in ('mode', 'performance'):
                value = mode_name(value)
            label = labels.get(field, field)
            if field.startswith('lora_combined_'):
                label = 'LoRA ' + field.removeprefix('lora_combined_')
            rows.setdefault(label, value)
    if output_history.WORKING_KEY.fullmatch(key):
        rows['Статус'] = 'Рабочий кадр'
    return '<table class="history-details">' + ''.join(
        f'<tr><th scope="row">{escape(str(label))}</th><td>{escape(str(value))}</td></tr>'
        for label, value in rows.items()
    ) + '</table>'


SETUP = """() => {
    document.getElementById('history-workspace').addEventListener('click', event => {
        const button = event.target.closest('button[data-frame]');
        if (!button) return;
        const field = document.querySelector('#history-selection textarea');
        field.value = button.dataset.frame;
        field.dispatchEvent(new Event('input', {bubbles:true}));
    });
}"""
