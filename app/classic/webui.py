# Adapted from lllyasviel/Fooocus 2.5.5 (GPL-3.0). Added local image history
# and FLUX generation with transfer to the original inpaint canvas in December 2026.
import gradio as gr
from html import escape
import subprocess
import diagnostics
from generation_status import GenerationStatus, VramUsage, duration, result_details
import sdxl_checkpoints
import sdxl_setup
import output_history
import image_log
import flux_jobs
import history_edits
import lama_cuda
import history_upscale
import model_picker
import model_downloads
import ui_preferences
import ui_theme
import ui_text
from app.classic import hardware_debug, release_updates, ui_desktop, windows_asyncio
from installer import desktop_session, install
import removal_brush
import frame_import
import edit_canvas
import workspace_layout
import viewport_navigation
import prompt_translation
from pathlib import Path
import numpy as np
from ldm_patched.modules import model_management as memory
from PIL import Image
import random
import re
import os
import json
import sys
from threading import Lock
import time
import traceback
from zipfile import BadZipFile
import torch
import shared
import modules.config
import modules.html
import modules.async_worker as worker
import modules.constants as constants
import modules.flags as flags
import modules.gradio_hijack as grh
import modules.style_sorter as style_sorter
import modules.meta_parser
import args_manager
import copy

from modules.sdxl_styles import legal_style_names
from modules.ui_gradio_extensions import reload_javascript
from modules.auth import auth_enabled, check_auth
from modules.util import is_json

ENGLISH_LETTER = re.compile(r'[A-Za-z]')
ENGLISH_PROMPT_HINT = 'Опишите запрос по-английски. Русские надписи для изображения можно оставить в кавычках.'
CPU_WORKSPACE_HINT = 'Режим CPU. Для генерации и правки по тексту нужна CUDA. Доступны вкладки «Удалить» и «Увеличить».'


def has_english_letters(text):
    return bool(ENGLISH_LETTER.search(text or ''))


def prompt_is_ready(text, automatic):
    return bool((text or '').strip()) if automatic else has_english_letters(text)


def prompt_language_controls(text, automatic):
    enabled = prompt_is_ready(text, automatic)
    if automatic and prompt_translation.needs_translation(text or '') and model_downloads.automatic_disabled():
        packages = [prompt_translation.PACKAGE]
        if not model_downloads.packages_ready(packages) or model_downloads.runtime_missing(packages):
            return gr.update(interactive=False), gr.update(value=f'Перевод недоступен. {model_downloads.MISSING}', visible=True)
    return gr.update(interactive=enabled), gr.update(value=ENGLISH_PROMPT_HINT,
        visible=not automatic and not enabled and bool(prompt_translation.RUSSIAN_LETTER.search(text or '')))


def check_download_access(directory):
    remote = args_manager.args.share or args_manager.args.listen not in (None, '', '127.0.0.1', '::1', 'localhost')
    if directory.strip() and remote and not auth_enabled:
        raise gr.Error(f'Для доступа к каталогу откройте {ui_text.APP_NAME} локально или настройте вход с паролем.')


def ensure_models(packages, sources):
    check_download_access(sources[0])
    try:
        model_downloads.ensure(packages, *sources)
    except (OSError, ValueError, model_downloads.Cancelled) as error:
        raise gr.Error(str(error)) from error


def prepare_prompt(text, automatic, previous, sources):
    if not (text or '').strip():
        raise gr.Error('Введите запрос.')
    if not automatic and not has_english_letters(text):
        raise gr.Error(ENGLISH_PROMPT_HINT)
    if previous and text == previous['submitted']:
        return previous
    try:
        if automatic and prompt_translation.needs_translation(text):
            print('Перевод запроса на английский', flush=True)
            ensure_models([prompt_translation.PACKAGE], sources)
            submitted = prompt_translation.translate(text)
            print('Перевод запроса завершён', flush=True)
        else:
            submitted = text
    except (OSError, RuntimeError, ValueError) as error:
        raise gr.Error(str(error)) from error
    return {'original': text, 'submitted': submitted}


def operation_progress(percent, title, *, finished=False, error=False):
    text = escape(title)
    if finished:
        role = 'alert' if error else 'status'
        content = (f'<div class="loader-container">'
                   f'<span class="finished-progress" role="{role}" title="{text}">{text}</span></div>')
    else:
        content = modules.html.make_progress_html(percent, text)
    return gr.update(value=content, visible=True)


def task_progress(operation):
    """Log the same stages as the UI, once per change and at most every 10 s while waiting."""
    if not colab and operation != 'Создание':
        return operation_progress
    last_stage, last_report = None, 0

    def report(percent, title, *, finished=False, error=False):
        nonlocal last_stage, last_report
        now = time.monotonic()
        stage = re.split(r' · (?:Прошло |Осталось|Ожидаемое время|VRAM:)', title, maxsplit=1)[0]
        if finished or stage != last_stage or now - last_report >= 10:
            last_stage, last_report = stage, now
            prefix = 'Итог · ' if finished else ''
            message = title.removeprefix(operation + ' · ').replace('Пик VRAM:', 'VRAM:')
            if finished and 'Использовано CPU' in message:
                message += ' · VRAM: 0 ГБ (CPU)'
            print(f'[{time.strftime("%H:%M:%S")}] {prefix}{operation} · {message}', flush=True)
        return operation_progress(percent, title, finished=finished, error=error)

    return report


def scaled_resolution(ratio, scale):
    width, height = map(int, ratio.split()[0].split('×'))
    percent = int(scale.rstrip('%'))
    return width * percent // 100, height * percent // 100


def get_task(generator, *args):
    require_model(generator)
    args = list(args)
    args.pop(0)
    scale = args.pop(0)

    task = worker.AsyncTask(args=args)
    width, height = scaled_resolution(task.aspect_ratios_selection, scale)
    task.aspect_ratios_selection = modules.config.add_ratio(f'{width}*{height}')
    task.generator = generator
    if generator == flux_jobs.SDXL and not sdxl_checkpoints.available(modules.config, task.base_model_name):
        raise gr.Error('Подключите полный чекпойнт SDXL в разделе «Настройки → Модели».')
    if task.performance_selection.value not in generation_modes(generator):
        raise gr.Error(f'Для выбранной скорости нужны дополнительные файлы. {model_downloads.MISSING}')
    task.history_parent = None
    return task

def generate_clicked(task: worker.AsyncTask, *, edit_started_at=None):
    if task is None or not task.args:
        yield gr.update(), gr.update(), gr.update(), gr.update()
        return
    import ldm_patched.modules.model_management as model_management

    with model_management.interrupt_processing_mutex:
        model_management.interrupt_processing = False

    execution_start_time = time.perf_counter()
    finished = False
    failure = None
    model = task.base_model_name if task.generator == flux_jobs.SDXL else task.generator
    mode = task.performance_selection.value if edit_started_at is not None else None
    status = GenerationStatus(task, model_management.get_torch_device(), model, started_at=edit_started_at, mode=mode)
    report = task_progress('Редактирование' if edit_started_at is not None else 'Создание')

    status.sample()
    yield report(0, status.caption()), \
        gr.update(visible=True, value=None), \
        gr.update(visible=False, value=None), \
        gr.update(visible=False)

    if task.last_stop == 'stop':
        task.yields.append(('finish', []))
    else:
        worker.async_tasks.append(task)

    while not finished:
        time.sleep(0.01)
        if time.monotonic() - status.last_sample >= 1:
            status.sample()
            yield report(status.percent, status.caption()), \
                gr.update(), gr.update(), gr.update()
        if len(task.yields) > 0:
            flag, product = task.yields.pop(0)
            if flag == 'error':
                failure = product or 'Подробности в журнале приложения.'
            if flag == 'preview':

                # help bad internet connection by skipping duplicated preview
                if len(task.yields) > 0:  # if we have the next item
                    if task.yields[0][0] == 'preview':   # if the next item is also a preview
                        # print('Skipped one preview for better internet connection.')
                        continue

                percentage, title, image = product
                status.update_progress(percentage, title)
                yield report(percentage, status.caption()), \
                    gr.update(visible=True, value=image) if image is not None else gr.update(), \
                    gr.update(), \
                    gr.update(visible=False)
            if flag == 'results':
                yield gr.update(visible=True), \
                    gr.update(visible=True), \
                    gr.update(visible=True, value=product), \
                    gr.update(visible=False)
            if flag == 'finish':
                if task.history_parent:
                    for child in product:
                        if isinstance(child, str):
                            try:
                                output_history.record_parent(modules.config.path_outputs, child, task.history_parent,
                                                             operation=task.edit_operation,
                                                             details={"checkpoint": task.base_model_name})
                            except (OSError, ValueError) as error:
                                gr.Warning(f'Не удалось сохранить связь с исходником: {error}')
                task.gallery_keys = [history_key(item) for item in product]
                if task.history_parent and args_manager.args.disable_image_log:
                    task.gallery_keys = []
                    for child in product:
                        if isinstance(child, str):
                            with Image.open(child) as image:
                                task.gallery_keys.append(output_history.save_working_frame(image, task.history_parent))

                outcome = 'Ошибка' if failure else 'Остановлено' if task.last_stop == 'stop' else 'Завершено'
                summary = status.render(f'{outcome}: {failure}' if failure else outcome)
                if not args_manager.args.disable_image_log:
                    metrics = dict(model=str(model), status=outcome, seconds=status.elapsed,
                                   peak_vram_bytes=status.vram.peak if status.vram.total else None,
                                   total_vram_bytes=status.vram.total or None, batch_count=len(product))
                    for child, key in zip(product, task.gallery_keys):
                        if not key:
                            continue
                        try:
                            prompts = dict(task.prompt_history)
                            effective = task.effective_prompts.get(str(child))
                            if effective is not None:
                                prompts['effective'] = effective
                            image_log.record(modules.config.path_outputs, key, metrics, prompts)
                        except (OSError, ValueError) as error:
                            gr.Warning(f'Не удалось обновить журнал кадра: {error}')
                if product:
                    summary += f' · {result_details(product, modules.config.path_outputs)}'
                yield report(100 if outcome == 'Завершено' else status.percent,
                             summary, finished=True, error=bool(failure)), \
                    gr.update(visible=False), \
                    gr.update(visible=False), \
                    gr.update(visible=True, value=product)
                finished = True

                # delete Fooocus temp images, only keep gradio temp images
                if args_manager.args.disable_image_log:
                    for filepath in product:
                        if isinstance(filepath, str) and os.path.exists(filepath):
                            os.remove(filepath)

    execution_time = time.perf_counter() - execution_start_time
    print(f'Total time: {execution_time:.2f} seconds')
    return


reload_javascript()

title = ui_text.APP_TITLE
colab = os.environ.get('FOOOCUS_NOVA_COLAB') == '1'
local_sdxl = (os.name == 'nt' and not colab and not args_manager.args.share
              and args_manager.args.listen in (None, '', *ui_desktop.LOCAL_ADDRESSES))

def history_key(item):
    if isinstance(item, (str, Path)):
        root = Path(modules.config.path_outputs).resolve()
        try:
            key = (root / item).resolve().relative_to(root).as_posix()
            return output_history.image_path(root, key).relative_to(root).as_posix()
        except (ValueError, OSError):
            pass
    return None


def installed_model(name):
    if name == flux_jobs.SDXL:
        return bool(sdxl_checkpoints.choices(modules.config))
    if name == model_picker.EDIT_QWEN:
        return flux_jobs.runtime_ready() and model_downloads.packages_ready(['qwen'])
    return flux_jobs.installed(name)


operation_device = memory.get_torch_device()
cpu_mode = operation_device.type == 'cpu'
detected_vram_mib = memory.total_vram if operation_device.type == 'cuda' else 0
device_mib = hardware_debug.ACTIVE.vram_mib(detected_vram_mib)
compatible_downloads = model_downloads.compatible_packages(device_mib)
cuda_capability = torch.cuda.get_device_capability(operation_device) if operation_device.type == 'cuda' else None
sdxl_vram = model_picker.sdxl_minimum(cuda_capability)
model_minimums = {**model_picker.MINIMUM, flux_jobs.SDXL: sdxl_vram}
create_names = [*flux_jobs.PACKAGES, flux_jobs.SDXL]
edit_names = [flux_jobs.FLUX, model_picker.EDIT_QWEN, flux_jobs.SDXL]
downloadable_models = {*flux_jobs.PACKAGES, model_picker.EDIT_QWEN}
removal_minimums = {
    history_edits.AUTO_MODEL: 0, history_edits.BIG_LAMA: 0,
    history_edits.BIG_LAMA_CUDA: lama_cuda.MINIMUM_GIB, history_edits.TELEA: 0,
}
upscale_minimums = dict.fromkeys(history_upscale.MODELS, 0)
upscale_minimums.update(dict.fromkeys(history_upscale.FOOOCUS_MODES, sdxl_vram))
if cpu_mode:
    upscale_minimums[history_upscale.FOOOCUS_FAST] = 0
editor_vram_available = any(model_picker.fits_vram(device_mib, model_minimums[name]) for name in edit_names)


def editor_installed(name, inpaint_engine):
    if name == flux_jobs.SDXL and inpaint_engine not in (None, 'None'):
        weights = Path(modules.config.path_inpaint)
        patch = ('inpaint.fooocus.patch' if inpaint_engine == 'v1'
                 else f'inpaint_{inpaint_engine.replace(".", "")}.fooocus.patch')
        if not all((weights / f).is_file() for f in ('fooocus_inpaint_head.pth', patch)):
            return False
    return installed_model(name)


def model_states(names, inpaint_engine=None):
    disabled = model_downloads.automatic_disabled()
    states = model_picker.options(names, device_mib, lambda name: editor_installed(name, inpaint_engine),
                                  () if disabled else downloadable_models, minimums=model_minimums)
    if disabled:
        for name, state in states.items():
            if name in downloadable_models and not state['ready']:
                state['hint'] += ' ' + model_downloads.MISSING
    return states


def require_model(name, inpaint_engine=None):
    if name not in model_picker.MINIMUM:
        hint = 'Выберите доступную модель.'
        if model_downloads.automatic_disabled():
            hint += ' ' + model_downloads.MISSING
        raise gr.Error(hint)
    state = model_states([name], inpaint_engine)[name]
    if not state["enabled"]:
        if (local_sdxl and name == flux_jobs.SDXL and inpaint_engine not in (None, 'None')
                and installed_model(name) and not state['ready']):
            raise gr.Error('Для кисти нужны отдельные веса Fooocus Inpaint. Без маски можно изменить весь кадр.')
        raise gr.Error(state["hint"])


create_states = model_states(create_names)


def editor_profiles():
    editors = model_states(edit_names)
    minimum = min(model_minimums[name] for name, state in editors.items()
                  if state['ready'] or name in downloadable_models)
    automatic = {'enabled': bool(model_picker.first_available(editors)), 'vram': model_picker.vram_label(minimum),
                 'hint': 'Авто выбирает доступный редактор. ' + model_picker.vram_hint(device_mib, minimum)}
    return {history_edits.AUTO_MODEL: automatic, **editors}


def generation_modes(engine):
    modes = list(flux_jobs.SPEED_STEPS) if engine in flux_jobs.PACKAGES else flags.Performance.values()
    if not model_downloads.automatic_disabled():
        return modes
    if engine == flux_jobs.QWEN and not model_downloads.packages_ready(['qwen2512-lightning']):
        return ['Quality']
    if engine == flux_jobs.SDXL:
        return [mode for mode in modes if not (lora := flags.PerformanceLoRA[flags.Performance(mode).name].value)
                or (Path(modules.config.paths_loras[0]) / lora).is_file()]
    return modes


def editor_modes(model):
    if model_downloads.automatic_disabled() and not model_downloads.packages_ready(['qwen-lightning']):
        if model == history_edits.AUTO_MODEL:
            automatic = [model_picker.first_available(model_states(edit_names, engine), preferred=flux_jobs.FLUX)
                         for engine in (None, modules.config.default_inpaint_engine_version)]
            if model_picker.EDIT_QWEN in automatic:
                return ['Quality']
        elif model == model_picker.EDIT_QWEN:
            return ['Quality']
    return ['Speed', 'Quality']


def removal_profiles():
    disabled = model_downloads.automatic_disabled()
    lama_ready = not disabled or model_downloads.packages_ready(['lama'])
    cuda_ready = lama_ready and (not disabled or (operation_device.type == 'cuda' and
                                                 lama_cuda.runtime_ready(operation_device.index)))
    ready = {history_edits.AUTO_MODEL: True, history_edits.BIG_LAMA: lama_ready,
             history_edits.BIG_LAMA_CUDA: cuda_ready, history_edits.TELEA: True}
    removers = model_picker.options(removal_minimums, device_mib, ready.get, minimums=removal_minimums)
    cuda = removers[history_edits.BIG_LAMA_CUDA]['enabled']
    removers[history_edits.AUTO_MODEL].update(
        vram='CUDA → CPU' if cuda else 'CPU',
        hint='«Авто» выбирает Big-LaMa CUDA или CPU. Если файлов Big-LaMa нет и скачивание выключено, используется OpenCV Telea.',
    )
    for name, state in removers.items():
        if not ready[name]:
            state['hint'] += ' ' + model_downloads.MISSING
        elif not disabled and name in (history_edits.BIG_LAMA, history_edits.BIG_LAMA_CUDA):
            state['hint'] += ' Веса загрузятся при первом запуске.'
    return removers


def upscale_available(choice):
    choice = history_upscale.MODE_BY_OPTION.get(choice, choice)
    if choice not in upscale_minimums or not model_picker.fits_vram(device_mib, upscale_minimums[choice]):
        return False
    if not model_downloads.automatic_disabled():
        return True
    if choice in history_upscale.MODELS:
        return model_downloads.packages_ready([history_upscale.MODELS[choice][0]])
    weights = Path(modules.config.path_upscale_models) / history_upscale.FOOOCUS_WEIGHT
    return weights.is_file() and (choice == history_upscale.FOOOCUS_FAST or installed_model(flux_jobs.SDXL))


def available_upscales():
    return [label for label in history_upscale.GROUP_BY_LABEL if upscale_available(label)]


def picker_settings():
    generators = model_states(create_names)
    editors = editor_profiles()
    checkpoint = sdxl_checkpoints.selected(modules.config)
    disabled = model_downloads.automatic_disabled()
    download = model_downloads.status() if local_sdxl and not checkpoint else {}
    for options in (generators, editors):
        state = options[flux_jobs.SDXL]
        if checkpoint or local_sdxl:
            state['checkpoint'] = sdxl_setup.checkpoint_label(checkpoint)
            state['hint'] = f"{state['checkpoint']}. {state['hint']}"
        if not checkpoint and local_sdxl and model_picker.fits_vram(device_mib, sdxl_vram):
            if disabled:
                state['hint'] = model_downloads.MISSING
            elif download.get('state') in ('running', 'cancelling'):
                state['hint'] = 'Дождитесь окончания загрузки или проверки моделей.'
            else:
                state.update(setup=sdxl_setup.setup_action(download),
                             hint=f'Скачать и установить {install.SDXL_NAME} из репозитория RunDiffusion.')
    for rank, (name, purpose) in enumerate(model_picker.GENERATOR_RANKING.items(), start=1):
        generators[name].update(rank=rank, purpose=purpose)
    generators[flux_jobs.SDXL]['hint'] += ' В рейтинге оценивался SDXL Base 1.0.'
    generators[flux_jobs.ZIMAGE_BASE]['purpose'] = 'Сложные сцены, иллюстрации и фотореализм'
    for engine, package in flux_jobs.COMFY_ENGINES.items():
        generators[engine]['purpose'] = model_downloads.PURPOSES[package]
    return json.dumps({
        'radios': {'create-models': generators, 'edit-models': editors, 'removal-models': removal_profiles()},
        'automatic_disabled': disabled,
        'upscalers': available_upscales(),
        'qwen_modes': generation_modes(flux_jobs.QWEN),
        'qwen_edit_modes': editor_modes(model_picker.EDIT_QWEN),
        'translation_ready': model_downloads.packages_ready([prompt_translation.PACKAGE])
        and not model_downloads.runtime_missing([prompt_translation.PACKAGE]),
    })


def upscale_description(choice):
    if not choice and model_downloads.automatic_disabled():
        return model_downloads.MISSING
    text = history_upscale.DESCRIPTIONS.get(choice, '')
    if choice in history_upscale.MODELS:
        device = history_upscale.tiled_device(operation_device, detected_vram_mib)
        if device.type == 'cuda':
            return (f'{text} Для GPU нужно {history_upscale.GPU_PROFILE_GIB} ГБ VRAM. '
                    'На этом компьютере используется GPU.')
        return f'{text} На этом компьютере используется CPU.'
    if choice in history_upscale.FOOOCUS_MODES:
        return (f'{text} {model_picker.vram_hint(device_mib, upscale_minimums[choice])} '
                'Нужны локальные веса Fooocus. Масштаб для маленьких кадров может меняться.')
    return text


def vram_overview():
    device = f'Видеопамять CUDA — {detected_vram_mib / 1024:.1f} ГБ.' if detected_vram_mib else 'Режим CPU.'
    override = (f' Для проверки доступности моделей задано **{device_mib / 1024:g} ГБ**.'
                if device_mib != detected_vram_mib else '')
    return (f'**{device}**{override}\n\n'
            'FLUX.2 Klein 4B, Z-Image Turbo и оба Qwen требуют **8 ГБ** для генерации или правки. '
            'Z-Image Base и Boogu Turbo FP8 — **16 ГБ**. ERNIE-Image-Turbo — **24 ГБ**. '
            f'SDXL для генерации, правки и увеличения с дорисовкой — **{sdxl_vram} ГБ** для этого профиля. '
            f'Fooocus ×2 · быстро — **{model_picker.vram_label(upscale_minimums[history_upscale.FOOOCUS_FAST])}**. '
            f'Swin2SR, Real-ESRGAN и NomosUni используют GPU с **{history_upscale.GPU_PROFILE_GIB} ГБ VRAM** '
            f'или CPU. Big-LaMa на GPU — **{lama_cuda.MINIMUM_GIB} ГБ VRAM**, также доступен CPU. '
            'OpenCV Telea, перевод и просмотр работают на CPU.\n\n'
            'Размеры и память отображаются в привычных обозначениях Windows. Шаг расчёта — 1024.')


def uses_telea(choice):
    return choice == history_edits.TELEA


def model_inventory(**sources):
    config = modules.config
    checkpoint = sdxl_checkpoints.checkpoint_path(config, sdxl_checkpoints.selected(config))
    sdxl_required = 0 if model_picker.fits_vram(device_mib, sdxl_vram) else sdxl_vram
    return model_downloads.inventory(checkpoint, compatible=compatible_downloads, sdxl_required=sdxl_required,
                                     sdxl_minimum=sdxl_vram, sdxl_setup=local_sdxl, **sources)


default_engine = model_picker.first_available(create_states, preferred=flux_jobs.FLUX)
upscale_choices = available_upscales()
default_upscale_mode = 'Swin2SR Lightweight ×2' if cpu_mode else history_upscale.DEFAULT
upscale_default = history_upscale.WORKSPACE_LABELS[default_upscale_mode]
if upscale_default not in upscale_choices:
    upscale_default = next(iter(upscale_choices), None)
shared.gradio_root = gr.Blocks(title=title, css=frame_import.CSS + removal_brush.CSS + workspace_layout.CSS
                             + ui_text.CONNECTION_NOTICE_CSS + sdxl_setup.CSS
                               + viewport_navigation.CSS + ui_theme.CSS + (ui_text.COLAB_UPLOAD_CSS if colab else '') + """
:is(#create-models, #edit-models, #removal-models) .wrap {
    display:grid; grid-template-columns:repeat(auto-fit, minmax(min(150px, 100%), 1fr)); gap:8px;
}
label.model-unavailable { opacity:.5; cursor:not-allowed }
:is(#create-models, #edit-models, #removal-models) label:has(> .model-vram) {
    display:grid; grid-template-columns:auto minmax(0,1fr); gap:2px 6px; min-width:0;
}
.model-vram { grid-column:2; color:var(--body-text-color-subdued); font-size:.75rem; line-height:1.2 }
#create-models label:has(> .model-purpose) { align-content:start }
#create-models label:has(> .model-purpose) > span { margin-inline-start:0 }
#create-models .model-purpose { grid-column:2; color:var(--body-text-color-subdued); font-size:.75rem; line-height:1.25 }
.style_selections_tab:has(#show-style-previews input:checked) .wrap[data-testid="checkbox-group"] {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(min(96px, 100%), 1fr));
    gap: 6px;
    width: 100%;
    box-sizing: border-box;
    align-content: start;
}
.style_selections_tab:has(#show-style-previews input:checked) .style_selections label {
    position: relative;
    min-width: 0;
    padding: 5px;
    align-items: flex-start;
}
.style_selections_tab:has(#show-style-previews input:checked) .style_selections label input {
    position: absolute;
    top: 5px;
    left: 5px;
    z-index: 1;
}
.style_selections_tab:has(#show-style-previews input:checked) .style_selections label span {
    width: 100%;
    margin: 0;
    text-align: center;
    overflow-wrap: anywhere;
}
.style_selections_tab:has(#show-style-previews input:checked) .style_selections label:not(.has-style-sample) span {
    padding-top: 20px;
}
.style_selections_tab:has(#show-style-previews input:checked) label.has-style-sample span::before {
    content: "";
    display: block;
    width: 100%;
    height: 84px;
    margin-bottom: 4px;
    background: var(--style-sample) center / contain no-repeat;
}
body:has(#show-style-previews input:checked) #stylePreviewOverlay { display: none }
""").queue()

with shared.gradio_root:
    currentTask = gr.State(worker.AsyncTask(args=[]))
    advanced_checkbox = gr.Checkbox(label='Экспертный режим', value=modules.config.default_advanced_checkbox,
                                    elem_id='show-workspace-advanced')
    with gr.Row():
        with gr.Column(scale=2):
            with gr.Tabs(elem_id='workspace-tabs'):
                with gr.Tab('Создать', id='create'), gr.Row(elem_classes='workspace-row'):
                    with gr.Column(scale=2, elem_classes='workspace-controls'):
                        with gr.Row(elem_classes='workspace-progress'):
                            progress_window = grh.Image(label='Предпросмотр', show_label=True, visible=False, height=768,
                                                        show_download_button=False,
                                                        elem_classes=['main_view'], elem_id='creation-preview')
                            progress_gallery = gr.Gallery(label='Готовые изображения', show_label=True, object_fit='contain',
                                                          height=768, visible=False, show_download_button=False,
                                                          elem_classes=['main_view', 'image_gallery'],
                                                          elem_id='generation-gallery')
                            gallery = gr.Gallery(label='Галерея', show_label=False, object_fit='contain', visible=True, height=768,
                                                 show_download_button=False,
                                                 elem_classes=['main_view', 'final_gallery', 'image_gallery'],
                                                 elem_id='final_gallery')
                        with gr.Column(elem_classes='workspace-status'):
                            progress_html = gr.HTML(visible=False, elem_id='progress-bar', elem_classes='progress-bar')
                            create_download = gr.HTML(elem_classes=['workspace-download-status', 'quiet-update'])
                        with gr.Row(elem_id='creation-prompt-actions'):
                            with gr.Column(scale=17):
                                prompt = gr.Textbox(show_label=False, placeholder="Введите запрос или вставьте параметры.", elem_id='positive_prompt',
                                                    autofocus=True, lines=3)
                                create_prompt_history = gr.State(None)
                                prompt_hint = gr.Markdown(CPU_WORKSPACE_HINT if cpu_mode else ENGLISH_PROMPT_HINT,
                                                          visible=cpu_mode, elem_id='create-language-hint')

                                default_prompt = modules.config.default_prompt
                                if isinstance(default_prompt, str) and default_prompt != '':
                                    shared.gradio_root.load(lambda: default_prompt, outputs=prompt)

                            with gr.Column(scale=3, min_width=0):
                                generate_button = gr.Button(label="Сгенерировать", value="Сгенерировать", elem_classes='type_row',
                                                            elem_id='generate_button', interactive=False)
                                reset_button = gr.Button(label="Подключиться снова", value="Подключиться снова", elem_classes='type_row', elem_id='reset_button', visible=False)
                                load_parameter_button = gr.Button(label="Загрузить параметры", value="Загрузить параметры", elem_classes='type_row', elem_id='load_parameter_button', visible=False)
                                skip_button = gr.Button(label="Пропустить", value="Пропустить", elem_classes='type_row_half', elem_id='skip_button', visible=False)
                                stop_button = gr.Button(label="Остановить", value="Остановить", elem_classes='type_row_half', elem_id='stop_button', visible=False)

                                def stop_clicked(currentTask):
                                    import ldm_patched.modules.model_management as model_management
                                    currentTask.last_stop = 'stop'
                                    if currentTask.processing and currentTask.generator == flux_jobs.SDXL:
                                        model_management.interrupt_current_processing()
                                    return currentTask

                                def skip_clicked(currentTask):
                                    import ldm_patched.modules.model_management as model_management
                                    currentTask.last_stop = 'skip'
                                    if currentTask.processing and currentTask.generator == flux_jobs.SDXL:
                                        model_management.interrupt_current_processing()
                                    return currentTask

                                stop_button.click(stop_clicked, inputs=currentTask, outputs=currentTask, queue=False, show_progress=False, _js='cancelGenerateForever')
                                skip_button.click(skip_clicked, inputs=currentTask, outputs=currentTask, queue=False, show_progress=False)
                        with gr.Row(elem_id='creation-options', elem_classes='advanced_check_row'):
                            auto_translate = gr.Checkbox(label='Автоматический перевод на английский', value=True,
                                                         container=False, elem_classes='min_check', elem_id='create-auto-translate')
                    advanced_column = gr.Column(scale=1, visible=modules.config.default_advanced_checkbox, elem_id='creation-settings')
                with gr.Tab('Редактировать', elem_id='edit-workspace'), gr.Row(elem_classes='workspace-row'):
                    with gr.Column(scale=2, elem_classes='workspace-controls'):
                        gr.HTML(frame_import.picker(allow_drop=not colab))
                        edit_preview = grh.Image(label='Выбранное изображение', interactive=False, height=768, show_download_button=False,
                                                 elem_id='edit_preview', elem_classes='workspace-image')
                        edit_mask = grh.Image(label='Закрасьте область для локальной правки', type='numpy', tool='sketch', brush_color='#FFFFFF',
                                              height=768, visible=False, brush_radius=24, show_download_button=False,
                                              elem_id='edit-brush', elem_classes='workspace-image')
                        with gr.Row(visible=False) as edit_brush_controls:
                            edit_diameter = gr.Slider(label='Диаметр кисти, пикс.', minimum=1, maximum=256,
                                                      step=1, value=24, interactive=True, elem_id='edit-diameter')
                            reset_edit_mask = gr.Button('Сбросить выделение', scale=0)
                        edit_diameter.change(lambda diameter: gr.update(brush_radius=diameter),
                                             edit_diameter, edit_mask, queue=False, show_progress=False)
                        reset_edit_mask.click(None, _js="""() => {
                            document.querySelector('#edit-brush button:is([aria-label="Clear"], [aria-label="Очистить"])')?.click();
                        }""", queue=False, show_progress=False)
                        with gr.Column(elem_classes='workspace-status'):
                            edit_progress = gr.HTML(visible=False, elem_id='edit-progress')
                            edit_download = gr.HTML(elem_classes=['workspace-download-status', 'quiet-update'])
                        with gr.Row(elem_id='editing-prompt-actions'):
                            edit_prompt = gr.Textbox(label='Опишите изменение', lines=2, scale=17, min_width=150)
                            edit_submit = gr.Button('Редактировать', variant='primary', interactive=False,
                                                    scale=3, min_width=200, elem_id='edit-submit')
                        edit_prompt_history = gr.State(None)
                        edit_running = gr.State(False)
                        edit_prompt_hint = gr.Markdown(CPU_WORKSPACE_HINT if cpu_mode else ENGLISH_PROMPT_HINT,
                                                       visible=cpu_mode, elem_id='edit-language-hint')
                        with gr.Row(elem_classes='advanced_check_row'):
                            edit_auto_translate = gr.Checkbox(label='Автоматический перевод на английский', value=True,
                                                              container=False, elem_classes='min_check', elem_id='edit-auto-translate')
                    with gr.Column(scale=1, visible=modules.config.default_advanced_checkbox, elem_id='editing-settings') as editing_column:
                        with gr.Tab('Настройки'):
                            editor_model = gr.Radio(label='Модель редактирования', choices=[history_edits.AUTO_MODEL, *edit_names],
                                                    value=history_edits.AUTO_MODEL if editor_profiles()[history_edits.AUTO_MODEL]['enabled'] else None,
                                                    elem_id='edit-models',
                                                    info='С выделением кисти правится только отмеченная область. '
                                                         'С пустой маской — весь кадр. В режиме «Авто» первым выбирается FLUX.2 Klein 4B.')
                            initial_editor_modes = editor_modes(history_edits.AUTO_MODEL)
                            editor_performance = gr.Radio(label='Режим обработки', choices=ui_text.mode_choices(initial_editor_modes),
                                                          value='Speed' if 'Speed' in initial_editor_modes and history_edits.ADAPTER.is_file() else 'Quality',
                                                          info='FLUX выполняет 2 шага в быстром режиме и 4 в режиме качества.')
                with gr.Tab('Удалить', elem_id='remove-workspace'), gr.Row(elem_classes='workspace-row'):
                    with gr.Column(scale=2, elem_classes='workspace-controls'):
                        gr.HTML(frame_import.picker(allow_drop=not colab))
                        with gr.Column(elem_id='removal-viewport', elem_classes='workspace-image'):
                            removal_preview = grh.Image(label='Выбранное изображение', interactive=False, height=768,
                                                        show_download_button=False,
                                                        elem_id='removal-image', elem_classes='workspace-image')
                            object_mask = gr.HTML('', elem_id='removal-overlay', elem_classes='quiet-update')
                        with gr.Column(elem_classes='workspace-status'):
                            gr.HTML('<div class="loader-container"><span>Удаление · Подготовка маски…</span></div>',
                                    elem_id='removal-pending')
                            removal_progress = gr.HTML(visible=False, elem_id='removal-progress', elem_classes='quiet-update')
                            removal_download = gr.HTML(elem_classes=['workspace-download-status', 'quiet-update'])
                            removal_poll = gr.Button(elem_id='poll-removal')
                        with gr.Row():
                            removal_diameter = gr.Slider(label='Диаметр кисти, пикс.', minimum=1, maximum=256,
                                                         step=1, value=24, interactive=True, elem_id='removal-diameter')
                            reset_removal = gr.Button('Сбросить выделение', scale=0)
                        removal_hint = gr.Markdown(visible=False)
                        mask_payload = gr.Textbox(visible=False)
                        apply_removal = gr.Button(elem_id='apply-removal')
                        removal_request = gr.Textbox(visible=False)
                        removal_request_expired = gr.Checkbox(value=False, visible=False)
                        removal_operation = gr.State(None)
                        removal_result = gr.State(None)
                    with gr.Column(scale=1, visible=modules.config.default_advanced_checkbox, elem_id='removal-settings') as removal_column:
                        with gr.Tab('Настройки'):
                            default_removal = model_picker.first_available(removal_profiles())
                            removal_model = gr.Radio(label='Модель удаления', choices=list(removal_minimums),
                                                     value=default_removal, elem_id='removal-models',
                                                     info='«Авто» выбирает CUDA или CPU. При отсутствии Big-LaMa и запрете скачивания доступна Telea.')
                            removal_radius = gr.Slider(label='Радиус заполнения Telea, пикс.', minimum=1, maximum=20,
                                                       step=1, value=history_edits.TELEA_RADIUS,
                                                       visible=uses_telea(default_removal), elem_id='removal-telea-radius')
                with gr.Tab('Увеличить', elem_id='upscale-workspace'):
                    gr.HTML(frame_import.picker(allow_drop=not colab))
                    upscale_preview = grh.Image(label='Выбранное изображение', interactive=False, height=768, show_download_button=False,
                                               elem_classes='workspace-image', elem_id='upscale-preview')
                    with gr.Column(elem_classes='workspace-status'):
                        upscale_progress = gr.HTML(visible=False, elem_id='upscale-progress')
                        upscale_download = gr.HTML(elem_classes=['workspace-download-status', 'quiet-update'])
                    upscale_running = gr.State(False)
                    upscale_task = gr.State(None)
                    with gr.Row():
                        upscale_model = gr.Dropdown(label='Модель и масштаб', choices=upscale_choices,
                                                    value=upscale_default, interactive=bool(upscale_choices), elem_id='upscale-model')
                        with gr.Column(scale=0, min_width=126, elem_id='upscale-action-buttons'):
                            upscale_submit = gr.Button(history_upscale.ACTION, variant='primary', interactive=False, elem_id='upscale-submit')
                            upscale_stop = gr.Button('Остановить', visible=False, elem_id='upscale-stop')
                    upscale_note = gr.Markdown(upscale_description(history_upscale.MODE_BY_OPTION.get(upscale_default)),
                                               elem_id='upscale-note')
                    restricted_upscales = [name for name, minimum in upscale_minimums.items()
                                           if not model_picker.fits_vram(device_mib, minimum)]
                    if restricted_upscales:
                        names = ', '.join(restricted_upscales)
                        unavailable = 'В режиме CPU недоступны' if cpu_mode else 'Недоступно на этой видеокарте'
                        gr.Markdown(f'{unavailable} — {names}. '
                                    f'Требуется {model_picker.vram_label(sdxl_vram)}.')
                with gr.Tab('История', elem_id='history-workspace', visible=not args_manager.args.disable_image_log) as history_tab:
                    history_list = gr.HTML(elem_classes='quiet-update')
                    history_selection = gr.Textbox(visible=False, elem_id='history-selection')
                    history_preview = grh.Image(label='Выбранный кадр', height=250, interactive=False,
                                                show_download_button=False, elem_id='history-preview')
                    history_metadata = gr.HTML(visible=False)
                    history_today_only = gr.Checkbox(
                        label='Хранить историю только за сегодня', value=image_log.today_only(),
                        container=False, elem_id='history-today-only')
                    with gr.Row():
                        refresh_history = gr.Button('Обновить список')
                        clear_history = gr.Button('Удалить всю историю', elem_id='clear-history')
                    with gr.Group(visible=False) as history_retention_confirmation:
                        history_retention_message = gr.Markdown(elem_classes='confirmation-message')
                        history_retention_count = gr.State(0)
                        with gr.Row():
                            confirm_history_retention = gr.Button('Включить и удалить', variant='stop',
                                                                 elem_id='confirm-history-retention')
                            cancel_history_retention = gr.Button('Отмена', elem_id='cancel-history-retention')
                    with gr.Group(visible=False) as history_clear_confirmation:
                        history_clear_message = gr.Markdown(elem_classes='confirmation-message')
                        history_clear_count = gr.State(0)
                        with gr.Row():
                            confirm_history_clear = gr.Button('Удалить', variant='stop', elem_id='confirm-history-clear')
                            cancel_history_clear = gr.Button('Отмена', elem_id='cancel-history-clear')
                with gr.Tab('Настройки', elem_id='app-settings'):
                    desktop_marker = desktop_session.marker()
                    can_manage_desktop = (desktop_marker is not None and not args_manager.args.share
                                          and args_manager.args.listen in (None, '', *ui_desktop.LOCAL_ADDRESSES))
                    app_update_lock = Lock()
                    with gr.Tabs(elem_id='app-settings-tabs'):
                        with gr.Tab('Модели', elem_id='model-download-settings'):
                            gr.Markdown(vram_overview(), elem_id='model-vram-overview')
                            download_disabled = gr.Checkbox(
                                label='Запретить автоматическое скачивание',
                                value=model_downloads.automatic_disabled(), elem_id='model-download-disabled',
                                info='Доступны функции с установленными файлами. Скачать модели вручную можно ниже.')
                            gr.Markdown('Каталог → GitHub Releases → источники проектов.')
                            download_folder = gr.Textbox(label='Каталог моделей', placeholder=r'D:\Модели или \\сервер\модели',
                                                         info='Обновите список, чтобы найти файлы в каталоге и его подпапках.',
                                                         elem_id='model-download-folder')
                            download_release = gr.Textbox(label='Выпуск на GitHub', placeholder='https://github.com/OWNER/REPO/releases/tag/TAG',
                                                          elem_id='model-download-release')
                            download_official = gr.Checkbox(label='Использовать источники проектов', value=True, elem_id='model-download-official')
                            download_sources = [download_folder, download_release, download_official]
                            download_refresh = gr.Button('Обновить список моделей', elem_id='model-download-refresh')
                            download_catalog_report = gr.HTML(elem_id='model-catalog-report', elem_classes='quiet-update')
                            listing, all_models, compatible_models = model_inventory()
                            download_inventory = gr.HTML(listing, elem_id='model-download-inventory', elem_classes='quiet-update')
                            gr.Markdown('При проверке Fooocus Nova читает содержимое файлов и сверяет контрольные суммы SHA-256. '
                                        'На большом наборе моделей это может занять несколько минут. '
                                        'Повреждённые файлы приложение попробует восстановить из выбранного источника.')
                            with gr.Row():
                                download_compatible = gr.Button(model_downloads.button_label(compatible_models, compatible=True),
                                                                variant='primary', interactive=bool(compatible_models[0]),
                                                                elem_id='model-download-compatible')
                                download_button = gr.Button(model_downloads.button_label(all_models), elem_id='model-download-start')
                            download_status = gr.HTML(elem_id='model-download-status', elem_classes='quiet-update')
                            download_poll = gr.Button(elem_id='model-download-poll')
                            download_cancel = gr.Button(elem_id='model-download-cancel-trigger')
                            download_selected = gr.Button(elem_id='model-download-selected-trigger')
                            download_packages = gr.JSON(visible=False)
                            download_token = gr.Textbox(visible=False)
                            download_version = gr.State(None)
                            download_catalog = gr.State(None)
                        with gr.Tab('Отладка', elem_id='app-debug-settings'):
                            gr.Markdown('Эти настройки применяются для отладки программы. Изменения вступают в силу после перезапуска Fooocus Nova.')
                            debug_cpu = gr.Checkbox(label='Режим CPU (отключить CUDA)', elem_id='debug-cpu-mode')
                            debug_vram = gr.Textbox(label='Видеопамять для проверки моделей, ГБ', placeholder='Определять автоматически',
                                                    info='Можно указать дробное значение. В режиме CPU значение игнорируется.',
                                                    elem_id='debug-vram')
                            debug_save = gr.Button('Сохранить', variant='primary', elem_id='debug-save')
                            debug_status = gr.Markdown(elem_id='debug-status')

                            def debug_settings():
                                profile = hardware_debug.load()
                                vram = '' if profile.vram_gib is None else str(profile.vram_gib)
                                return profile.cpu_only, vram

                            def save_debug_settings(cpu_only, vram):
                                try:
                                    profile = hardware_debug.save(cpu_only, vram)
                                except (OSError, ValueError) as error:
                                    raise gr.Error(str(error)) from error
                                if profile == hardware_debug.ACTIVE:
                                    return 'Сохранено. Эти настройки уже действуют.'
                                return 'Сохранено. Перезапустите Fooocus Nova, чтобы применить настройки.'

                            shared.gradio_root.load(debug_settings, outputs=[debug_cpu, debug_vram], queue=False, show_progress=False)
                            debug_save.click(save_debug_settings, [debug_cpu, debug_vram], debug_status,
                                             queue=False, show_progress=False, api_name=False)
                        with gr.Tab('Программа', visible=os.name == 'nt', elem_id='app-desktop-settings'):
                            desktop_signal = gr.Textbox(visible=False, elem_id=desktop_marker)
                            desktop_status = gr.Markdown(elem_id='desktop-status')
                            if not can_manage_desktop:
                                gr.Markdown('Для управления сервером откройте Fooocus-Nova.bat на этом компьютере.')
                            with gr.Row(visible=can_manage_desktop):
                                desktop_shutdown = gr.Button('Выключить', elem_id='desktop-shutdown')
                                desktop_restart = gr.Button('Перезапустить', elem_id='desktop-restart')
                            with gr.Group(visible=False) as desktop_confirmation:
                                desktop_warning = gr.Markdown(elem_classes='confirmation-message')
                                with gr.Row():
                                    desktop_confirm = gr.Button('Прервать и продолжить', variant='stop', elem_id='desktop-confirm')
                                    desktop_cancel = gr.Button('Отмена', elem_id='desktop-cancel')
                            desktop_pending = gr.State(None)

                            def desktop_activity(download, *, include_queue=True):
                                active = []
                                if worker.async_tasks or (include_queue and any(shared.gradio_root._queue.active_jobs)):
                                    active.append('обработка изображений')
                                if download.get('state') in ('running', 'cancelling'):
                                    active.append('загрузка или проверка моделей')
                                return active

                            def request_desktop_action(action, request: gr.Request, *, confirmed=False):
                                idle = gr.update()
                                default = (gr.update(visible=False), idle, None)
                                if not can_manage_desktop or not ui_desktop.local_request(request):
                                    raise gr.Error('Управление сервером доступно в локальном интерфейсе Windows.')
                                if app_update_lock.locked():
                                    raise gr.Error('Дождитесь завершения обновления.')
                                if action not in ('shutdown', 'restart'):
                                    return (*default, idle, idle, idle, idle)
                                download = model_downloads.status()
                                active = desktop_activity(download)
                                if active and not confirmed:
                                    verb = 'выключении' if action == 'shutdown' else 'перезапуске'
                                    warning = f'При {verb} Fooocus Nova будет прервана текущая операция — {" и ".join(active)}. Продолжить?'
                                    return (gr.update(visible=True), warning, action,
                                            idle, idle, idle, idle)
                                try:
                                    token = download.get('cancel_token')
                                    if token:
                                        model_downloads.cancel(token)
                                    desktop_session.request(action, cancel_download=bool(token))
                                except (OSError, RuntimeError) as error:
                                    raise gr.Error(str(error)) from error
                                message = 'Выключаю Fooocus Nova…' if action == 'shutdown' else 'Перезапускаю Fooocus Nova…'
                                disabled = gr.update(interactive=False)
                                return (*default, message, f'{action}:{desktop_marker}', disabled, disabled)

                            def shutdown_desktop(request: gr.Request):
                                return request_desktop_action('shutdown', request)

                            def restart_desktop(request: gr.Request):
                                return request_desktop_action('restart', request)

                            def confirm_desktop(action, request: gr.Request):
                                return request_desktop_action(action, request, confirmed=True)

                            desktop_outputs = [desktop_confirmation, desktop_warning, desktop_pending, desktop_status,
                                               desktop_signal, desktop_shutdown, desktop_restart]
                            desktop_shutdown.click(shutdown_desktop, outputs=desktop_outputs, queue=False,
                                                   show_progress=False, api_name=False)
                            desktop_restart.click(restart_desktop, outputs=desktop_outputs, queue=False,
                                                  show_progress=False, api_name=False)
                            desktop_confirm.click(confirm_desktop, desktop_pending, desktop_outputs, queue=False,
                                                  show_progress=False, api_name=False)
                            desktop_cancel.click(lambda: (gr.update(visible=False), None),
                                                 outputs=[desktop_confirmation, desktop_pending], queue=False, show_progress=False)
                            desktop_signal.change(None, desktop_signal, _js=ui_desktop.FOLLOW, queue=False, show_progress=False)
                        windows_release = (os.name == 'nt' and ui_text.APP_VERSION is not None
                                           and not (release_updates.install.ROOT / '.git').exists())
                        with gr.Tab('Обновление', visible=windows_release):
                            installed_version = (f'Установленная версия — **{ui_text.APP_VERSION}**.'
                                                 if ui_text.APP_VERSION else 'Запуск из исходников.')
                            can_install_update = windows_release and can_manage_desktop
                            update_release = gr.State(None)
                            update_status = gr.Markdown(installed_version, elem_id='app-update-status')
                            if windows_release:
                                shared.gradio_root.load(
                                    lambda: f'{installed_version}\n\n{release_updates.last_install_result()}'.rstrip(),
                                    outputs=update_status, queue=False, show_progress=False)
                            with gr.Row():
                                check_update = gr.Button('Проверить обновление', elem_id='app-update-check')
                                install_update = gr.Button('Скачать и установить', variant='primary', interactive=False,
                                                           elem_id='app-update-install')

                            def check_app_update():
                                disabled = gr.update(interactive=False)
                                if app_update_lock.locked():
                                    return gr.update(), gr.update(), disabled
                                try:
                                    release = release_updates.latest_release()
                                except (OSError, ValueError, KeyError, TypeError) as error:
                                    return None, f'{installed_version}\n\nНе удалось проверить обновление. {error}', disabled
                                if release is None:
                                    return None, f'{installed_version}\n\nНа GitHub ещё нет опубликованных выпусков.', disabled
                                latest = f'{installed_version}\n\nПоследняя версия — **{release.version}**.'
                                if not release.newer_than(ui_text.APP_VERSION):
                                    return None, f'{latest} Обновление не требуется.', disabled
                                if release.size is None:
                                    return None, f'{latest} Windows ZIP пока недоступен.', disabled
                                if not can_install_update:
                                    return None, f'{latest} Для установки запустите программу через Fooocus-Nova.bat.', disabled
                                size = model_downloads.display_size(release.size)
                                return release, f'{latest} Доступно обновление. Размер Windows ZIP — **{size}**.', gr.update(interactive=True)

                            def apply_app_update(release, request: gr.Request, progress=gr.Progress()):
                                idle = gr.update()
                                disabled = gr.update(interactive=False)
                                if not can_install_update or not ui_desktop.local_request(request):
                                    yield 'Запустите установленную Windows-версию через Fooocus-Nova.bat.', idle, idle, idle
                                    return
                                if release is None:
                                    yield 'Сначала проверьте наличие обновления.', idle, disabled, idle
                                    return
                                if not app_update_lock.acquire(blocking=False):
                                    yield idle, disabled, disabled, idle
                                    return
                                restart_scheduled = False
                                enabled = gr.update(interactive=True)
                                # This callback occupies the sole Gradio queue slot during the update.
                                busy_message = 'Дождитесь окончания обработки или загрузки моделей и повторите попытку.'
                                try:
                                    if desktop_activity(model_downloads.status(), include_queue=False):
                                        yield busy_message, enabled, enabled, idle
                                        return
                                    yield f'Скачиваю версию **{release.version}**…', disabled, disabled, idle
                                    try:
                                        release_updates.download_release(
                                            release, lambda done: progress((done, release.size), desc='Скачивание Windows ZIP'))
                                    except (OSError, ValueError) as error:
                                        yield f'Не удалось скачать версию **{release.version}**. {error}', enabled, enabled, idle
                                        return
                                    if desktop_activity(model_downloads.status(), include_queue=False):
                                        yield f'Версия **{release.version}** скачана. {busy_message}', enabled, enabled, idle
                                        return
                                    yield 'SHA-256 проверена. Подготавливаю установку…', disabled, disabled, idle
                                    try:
                                        release_updates.install_after_restart(release)
                                    except (OSError, ValueError, RuntimeError, BadZipFile, KeyError) as error:
                                        yield f'Не удалось начать установку. {error}', enabled, enabled, idle
                                        return
                                    restart_scheduled = True
                                    yield (f'Устанавливаю версию **{release.version}**. Fooocus Nova откроется после перезапуска.',
                                           disabled, disabled, f'update:{desktop_marker}')
                                finally:
                                    if not restart_scheduled:
                                        app_update_lock.release()

                            check_update.click(check_app_update, outputs=[update_release, update_status, install_update],
                                               queue=False, show_progress='minimal', api_name=False)
                            install_update.click(apply_app_update, update_release, [update_status, check_update, install_update, desktop_signal],
                                                 show_progress='minimal', api_name=False)
                        with gr.Tab('Статистика и логи'):
                            collect_stats = gr.Checkbox(label='Записывать время и память операций', value=diagnostics.enabled())
                            collect_stats.input(diagnostics.set_enabled, inputs=collect_stats, outputs=[], queue=False)
                            with gr.Row():
                                export_stats = gr.Button('Подготовить отчёт')
                                clear_stats = gr.Button('Удалить логи')
                            with gr.Group(visible=False) as clear_stats_confirmation:
                                gr.Markdown(f'Журналы операций {title} будут удалены с диска.',
                                            elem_classes='confirmation-message')
                                with gr.Row():
                                    confirm_clear_stats = gr.Button('Удалить', variant='stop', elem_id='confirm-clear-stats')
                                    cancel_clear_stats = gr.Button('Отмена', elem_id='cancel-clear-stats')
                            stats_text = gr.Textbox(label='Сводка для копирования', interactive=False, show_copy_button=True)
                            stats_zip = gr.File(label='Скачать ZIP с журналами', interactive=False)
                            export_stats.click(diagnostics.export_logs, inputs=[], outputs=[stats_text, stats_zip], queue=False)
                            clear_stats.click(lambda: gr.update(visible=True), outputs=clear_stats_confirmation, queue=False)
                            cancel_clear_stats.click(lambda: gr.update(visible=False), outputs=clear_stats_confirmation,
                                                     queue=False)

                            def reset_statistics():
                                try:
                                    diagnostics.clear_logs()
                                except OSError as error:
                                    raise gr.Error(f'Не удалось удалить логи: {error}') from error
                                return f'Журналы операций {title} очищены.', None, gr.update(visible=False)

                            confirm_clear_stats.click(reset_statistics, outputs=[stats_text, stats_zip, clear_stats_confirmation],
                                                      queue=False, api_name=False, show_progress=False)
            history_choice = gr.Textbox(label='Сохранённое изображение', visible=False, elem_id='current-frame')
            import_payload = gr.Textbox(visible=False)
            import_temporary = gr.Checkbox(value=False, visible=False)
            import_trigger = gr.Button(elem_id='import-current-frame')
            shared.gradio_root.load(None, queue=False, _js=frame_import.SETUP)
            shared.gradio_root.load(None, queue=False, _js=viewport_navigation.SETUP)
            shared.gradio_root.load(None, queue=False, _js=edit_canvas.SETUP)
            shared.gradio_root.load(None, queue=False, _js=workspace_layout.ACTION_SHORTCUT_SETUP)
            shared.gradio_root.load(None, queue=False,
                                    _js=workspace_layout.upscale_model_setup(history_upscale.GROUP_BY_LABEL))
            history_choice.change(None, inputs=history_choice, _js=viewport_navigation.FRAME_CHANGED,
                                  queue=False, show_progress=False)
            picker_config = gr.Textbox(value=picker_settings(), visible=False)
            shared.gradio_root.load(picker_settings, outputs=picker_config, queue=False).then(
                None, inputs=picker_config, _js=model_picker.browser_setup(), queue=False)
            picker_config.change(None, inputs=picker_config, _js=model_picker.browser_setup(), queue=False)
            gallery_keys = gr.State([])

            def generated_selection(task, previous):
                if task is None:
                    return gr.update(), gr.update()
                keys = getattr(task, 'gallery_keys', [])
                return keys, next((key for key in keys if key), previous)

            def select_gallery(keys, evt: gr.SelectData):
                if isinstance(evt.index, int) and 0 <= evt.index < len(keys) and keys[evt.index]:
                    return keys[evt.index]
                return gr.update()

            def display_history(key):
                if not key:
                    return gr.update(), gr.update()
                path = output_history.frame_path(modules.config.path_outputs, key)
                return [str(path)], [key]

            def show_history(selected):
                return image_log.thumbnails(modules.config.path_outputs, selected)

            def cleanup_history(selected, today_only=None, *, confirmed_count=0):
                root = modules.config.path_outputs
                try:
                    result = (image_log.delete_history(root, confirmed_count=confirmed_count) if today_only is None else
                              image_log.set_today_only(root, today_only, confirmed_count=confirmed_count))
                except OSError as error:
                    raise gr.Error(f'Не удалось обновить историю: {error}') from error
                pending = result if isinstance(result, int) else 0
                clear_pending = pending if today_only is None else 0
                retention_pending = pending if today_only is not None else 0
                updates = {history_clear_count: clear_pending,
                           history_clear_confirmation: gr.update(visible=bool(clear_pending)),
                           history_retention_count: retention_pending,
                           history_retention_confirmation: gr.update(visible=bool(retention_pending)),
                           history_today_only: image_log.today_only()}
                if clear_pending:
                    updates[history_clear_message] = (
                        f'Изображений к удалению — **{clear_pending}**. '
                        'Файлы и данные истории будут удалены с диска сразу после подтверждения.')
                    return updates
                if retention_pending:
                    updates[history_retention_message] = (
                        f'Изображений за прошлые дни к удалению — **{retention_pending}**. '
                        'Файлы будут удалены с диска сразу после подтверждения.')
                    return updates
                removed, failed = result
                if removed:
                    gr.Info(f'Удалено кадров — {removed}.')
                if failed:
                    gr.Warning(f'Не удалось удалить файлы — {failed}.')
                if selected:
                    try:
                        output_history.frame_path(root, selected)
                    except ValueError:
                        selected = None
                        updates.update({history_choice: None, gallery: [], gallery_keys: []})
                updates[history_list] = show_history(selected)
                return updates

            def load_history_retention():
                image_log.start_retention(modules.config.path_outputs)
                return image_log.today_only()

            def select_history_frame(key, current):
                path = output_history.image_path(modules.config.path_outputs, key)
                editor = (gr.update(), gr.update(), gr.update())
                if not output_history.is_history_entry(path):
                    return gr.update(), gr.update(), gr.update(), '', *editor
                if key == current:
                    editor = editor_canvas(key)
                return key, *display_history(key), '', *editor

            history_tab.select(show_history, history_choice, history_list, queue=False, show_progress=False)
            history_choice.change(show_history, history_choice, history_list, queue=False, show_progress=False)
            refresh_history.click(show_history, history_choice, history_list, queue=False, show_progress=False)
            cancel_history_clear.click(lambda: (gr.update(visible=False), 0),
                                       outputs=[history_clear_confirmation, history_clear_count], queue=False)
            cancel_history_retention.click(lambda: (gr.update(visible=False), 0),
                                           outputs=[history_retention_confirmation, history_retention_count], queue=False)
            cleanup_outputs = [history_list, history_choice, gallery, gallery_keys, history_today_only,
                               history_clear_confirmation, history_clear_message, history_clear_count,
                               history_retention_confirmation,
                               history_retention_message, history_retention_count]
            clear_history.click(cleanup_history, history_choice, cleanup_outputs,
                                queue=False, api_name=False, show_progress=False)
            confirm_history_clear.click(lambda selected, count: cleanup_history(selected, confirmed_count=count),
                                        [history_choice, history_clear_count], cleanup_outputs,
                                        queue=False, api_name=False, show_progress=False)
            confirm_history_retention.click(lambda selected, count: cleanup_history(selected, True, confirmed_count=count),
                                            [history_choice, history_retention_count], cleanup_outputs,
                                            queue=False, api_name=False, show_progress=False)
            history_today_only.input(cleanup_history, [history_choice, history_today_only], cleanup_outputs,
                                     queue=False, api_name=False, show_progress=False)
            if not args_manager.args.disable_image_log:
                shared.gradio_root.load(load_history_retention, outputs=history_today_only, queue=False, show_progress=False)
            history_selection.input(select_history_frame, [history_selection, history_choice],
                                    [history_choice, gallery, gallery_keys, history_selection,
                                     edit_preview, edit_mask, edit_brush_controls],
                                    queue=False, show_progress=False)
            shared.gradio_root.load(None, _js=image_log.SETUP, queue=False)
            gallery.select(select_gallery, gallery_keys, history_choice, queue=False)

            def import_frame(data, temporary):
                try:
                    key = frame_import.save(modules.config.path_outputs, data, temporary=temporary)
                except (ValueError, OSError, Image.DecompressionBombError) as error:
                    raise gr.Error('Не удалось открыть изображение. Выберите PNG, JPEG или WebP.') from error
                return key, *display_history(key)

            import_trigger.click(import_frame, [import_payload, import_temporary], [history_choice, gallery, gallery_keys],
                                 _js=frame_import.READ, queue=False)

            def editor_canvas(key):
                path = output_history.frame_path(modules.config.path_outputs, key) if key else None
                editable = bool(path) and editor_vram_available
                return (gr.update(value=str(path) if path and not editable else None, visible=not editable),
                        gr.update(value=str(path) if editable else None, visible=editable),
                        gr.update(visible=editable))

            history_choice.change(editor_canvas, history_choice, [edit_preview, edit_mask, edit_brush_controls],
                                  queue=False, show_progress=False)

            def preview_history(key, upscaling, upscaler):
                root = modules.config.path_outputs
                path = output_history.frame_path(root, key) if key else None
                image = str(path) if path else None
                history_image = None
                details = ''
                if path and not output_history.WORKING_KEY.fullmatch(key) and output_history.is_history_entry(path):
                    history_image = image
                    try:
                        details = image_log.details(path, key)
                    except (OSError, ValueError, TypeError) as error:
                        gr.Warning(f'Не удалось прочитать параметры кадра: {error}')
                enabled = gr.update(interactive=bool(image) and not upscaling and upscale_available(upscaler))
                return (history_image, image, image, removal_brush.frame(path, key),
                        enabled, gr.update(value=details, visible=bool(details)))

            def history_task_events(task, *, refresh=False, vram=None):
                last_update = time.monotonic()
                while True:
                    if vram is not None and getattr(task, 'generation_started', None) is not None:
                        vram.sample()
                    if task.yields:
                        flag, value = task.yields.pop(0)
                    elif refresh and time.monotonic() - last_update >= 1:
                        flag, value = 'tick', None
                    else:
                        time.sleep(0.1)
                        continue
                    last_update = time.monotonic()
                    yield flag, value
                    if flag == 'finish':
                        return

            history_choice.change(preview_history, [history_choice, upscale_running, upscale_model],
                                  [history_preview, upscale_preview, removal_preview, object_mask, upscale_submit,
                                   history_metadata], queue=False, show_progress=False)
        with advanced_column:
            with gr.Tab(label='Настройки'):
                generator_choice = gr.Radio(label='Генератор',
                                            choices=[*model_picker.GENERATOR_RANKING, flux_jobs.ZIMAGE_BASE, *flux_jobs.COMFY_ENGINES],
                                            value=default_engine,
                                            interactive=True, elem_id='create-models')
                flux_default = default_engine != flux_jobs.SDXL
                presets = {'1024*576': '16:9', '576*1024': '9:16', '768*960': '4:5', '960*768': '5:4',
                           '1024*512': '2:1', '512*1024': '1:2', '768*1024': '3:4', '1024*768': '4:3',
                           '1088*768': 'A4 горизонталь', '768*1088': 'A4 вертикаль'}
                square_value = modules.config.add_ratio('1024*1024')
                ratios = [('1:1 · 1024×1024', square_value)] + [
                    (f"{name} · {size.replace('*', '×')}", modules.config.add_ratio(size))
                    for size, name in presets.items()]
                modules.config.available_aspect_ratios_labels = [value for _, value in ratios]
                initial_modes = generation_modes(default_engine)
                initial_speed = 'Speed' if default_engine == flux_jobs.QWEN else (
                    'Quality' if flux_default else modules.config.default_performance)
                performance_selection = gr.Radio(label='Режим генерации', choices=ui_text.mode_choices(initial_modes),
                                                 value=initial_speed if initial_speed in initial_modes else 'Quality',
                                                 elem_classes=['performance_selection'])

                with gr.Accordion(label='Соотношение сторон', open=False, elem_id='aspect_ratios_accordion') as aspect_ratios_accordion:
                    aspect_ratios_selection = gr.Radio(label='Соотношение сторон', show_label=False,
                                                       choices=ratios, value=ratios[0][1],
                                                       info='Ширина × высота',
                                                       elem_classes='aspect_ratios')
                    for event in (aspect_ratios_selection.change, shared.gradio_root.load):
                        event(None, inputs=aspect_ratios_selection, queue=False, _js="""value => {
                            const heading = document.querySelector('#aspect_ratios_accordion div span');
                            if (heading) heading.textContent = 'Соотношение сторон ' + htmlDecode(value);
                        }""")

                resolution_scale = gr.Radio(label='Масштаб разрешения', choices=['50%', '75%', '100%', '150%'],
                                            value='100%', interactive=True, elem_id='resolution-scale')
                def resolution_text(ratio, scale):
                    width, height = scaled_resolution(ratio, scale)
                    return f'Итоговое разрешение: {width} × {height} пикс.'

                dimensions = gr.Markdown(resolution_text(square_value, '100%'), elem_id='scaled-resolution')
                resolution_inputs = [aspect_ratios_selection, resolution_scale]
                for control in resolution_inputs:
                    control.change(resolution_text, resolution_inputs, dimensions, queue=False, show_progress=False)

                image_number = gr.Slider(label='Количество изображений', minimum=1, maximum=modules.config.default_max_image_number, step=1, value=modules.config.default_image_number)

                output_format = gr.Radio(label='Формат файла',
                                         choices=flags.OutputFormat.list(),
                                         value=modules.config.default_output_format)

                negative_prompt = gr.Textbox(label='Негативный запрос', show_label=True, visible=not flux_default, placeholder="Введите запрос.",
                                             info='Опишите, чего нужно избежать на изображении.', lines=2,
                                             elem_id='negative_prompt',
                                             value=modules.config.default_prompt_negative)
                seed_random = gr.Checkbox(label='Случайное начальное число', value=True)
                image_seed = gr.Textbox(label='Начальное число', value=0, max_lines=1, visible=False) # workaround for https://github.com/gradio-app/gradio/issues/5354

                def random_checked(r):
                    return gr.update(visible=not r)

                def refresh_seed(r, seed_string):
                    if r:
                        return random.randint(constants.MIN_SEED, constants.MAX_SEED)
                    else:
                        try:
                            seed_value = int(seed_string)
                            if constants.MIN_SEED <= seed_value <= constants.MAX_SEED:
                                return seed_value
                        except ValueError:
                            pass
                        return random.randint(constants.MIN_SEED, constants.MAX_SEED)

                seed_random.change(random_checked, inputs=[seed_random], outputs=[image_seed],
                                   queue=False, show_progress=False)

            with gr.Tab(label='Стили', elem_classes=['style_selections_tab']):
                style_sorter.try_load_sorted_styles(
                    style_names=legal_style_names,
                    default_selected=modules.config.default_styles)

                show_style_previews = gr.Checkbox(label='Показывать превью', value=True,
                                                  elem_id='show-style-previews')
                style_search_bar = gr.Textbox(show_label=False, container=False,
                                              placeholder="Поиск стилей…",
                                              value="",
                                              label='Поиск стилей')
                style_selections = gr.CheckboxGroup(show_label=False, container=False,
                                                      choices=style_sorter.all_styles,
                                                      value=modules.config.default_styles,
                                                    label='Выбранные стили',
                                                    elem_classes=['style_selections'])
                gradio_receiver_style_selections = gr.Textbox(elem_id='gradio_receiver_style_selections', visible=False)

                sample_names = sorted(path.stem for path in Path('sdxl_styles/samples').glob('*.jpg'))
                shared.gradio_root.load(None, queue=False, _js="""
                    () => {
                        const root = document.querySelector('.gradio-container');
                        const template = document.querySelector('meta[name="samples-path"]')?.content;
                        if (!root || !template || root.stylePreviewObserver) return;
                        const samples = new Set(SAMPLE_NAMES);
                        function refresh(list) {
                            for (const label of list.querySelectorAll('label')) {
                                const span = label.querySelector('span');
                                if (!span) continue;
                                const name = span.dataset.originalText || span.textContent;
                                const slug = name.trim().toLowerCase().replaceAll(' ', '_');
                                const available = samples.has(slug);
                                label.classList.toggle('has-style-sample', available);
                                if (available) {
                                    const url = template.replace('fooocus_enhance.jpg', encodeURIComponent(slug) + '.jpg');
                                    label.style.setProperty('--style-sample', 'url(' + JSON.stringify(url) + ')');
                                } else {
                                    label.style.removeProperty('--style-sample');
                                }
                            }
                        }
                        const findList = () => root.querySelector('.style_selections');
                        let list = findList();
                        if (list) refresh(list);
                        const observer = new MutationObserver(changes => {
                            if (!list?.isConnected) {
                                list = findList();
                                if (list) refresh(list);
                            } else if (changes.some(change => list.contains(change.target))) {
                                refresh(list);
                            }
                        });
                        observer.observe(root, {childList: true, characterData: true, subtree: true});
                        root.stylePreviewObserver = observer;
                    }
                """.replace('SAMPLE_NAMES', json.dumps(sample_names)))

                shared.gradio_root.load(lambda: gr.update(choices=copy.deepcopy(style_sorter.all_styles)),
                                        outputs=style_selections, queue=False, show_progress=False)

                style_search_bar.change(style_sorter.search_styles,
                                        inputs=[style_selections, style_search_bar],
                                        outputs=style_selections,
                                        queue=False,
                                        show_progress=False).then(
                    None, _js='()=>{refresh_style_localization();}', queue=False)

                gradio_receiver_style_selections.input(style_sorter.sort_styles,
                                                       inputs=style_selections,
                                                       outputs=style_selections,
                                                       queue=False,
                                                       show_progress=False).then(
                    None, _js='()=>{refresh_style_localization();}', queue=False)

            # Keep pipeline inputs mounted without adding unused navigation tabs.
            with gr.Column(visible=False):
                base_model = gr.Dropdown(label='Локальный чекпойнт SDXL', choices=sdxl_checkpoints.choices(modules.config),
                                         value=sdxl_checkpoints.selected(modules.config), interactive=True)
                base_model.input(lambda name: sdxl_checkpoints.remember(modules.config, name),
                                 inputs=base_model, outputs=[], queue=False)

                def refresh_sdxl(current=None):
                    modules.config.update_files()
                    return gr.update(choices=sdxl_checkpoints.choices(modules.config),
                                     value=sdxl_checkpoints.selected(modules.config, current))

                shared.gradio_root.load(refresh_sdxl, outputs=base_model, queue=False, show_progress=False)

                with gr.Group(visible=not flux_default) as sdxl_models:
                    with gr.Row():
                        refiner_model = gr.Dropdown(label='Модель доработки (SDXL или SD 1.5)', choices=['None'] + modules.config.model_filenames, value=modules.config.default_refiner_model_name, show_label=True)

                    refiner_switch = gr.Slider(label='Момент перехода к доработке', minimum=0.1, maximum=1.0, step=0.0001,
                                               info='Используйте 0.4 для реалистичных моделей SD 1.5, '
                                                    '0.667 для аниме-моделей SD 1.5 '
                                                    'или 0.8 для моделей доработки SDXL. '
                                                    'Для переключения между двумя SDXL допустимо любое значение.',
                                               value=modules.config.default_refiner_switch,
                                               visible=modules.config.default_refiner_model_name != 'None')

                    refiner_model.change(lambda x: gr.update(visible=x != 'None'),
                                         inputs=refiner_model, outputs=refiner_switch, show_progress=False, queue=False)

                with gr.Group(visible=not flux_default) as sdxl_loras:
                    lora_ctrls = []

                    for i, (enabled, filename, weight) in enumerate(modules.config.default_loras):
                        with gr.Row():
                            lora_enabled = gr.Checkbox(label='Включить', value=enabled,
                                                       elem_classes=['lora_enable', 'min_check'], scale=1)
                            lora_model = gr.Dropdown(label=f'LoRA {i + 1}',
                                                     choices=['None'] + modules.config.lora_filenames, value=filename,
                                                     elem_classes='lora_model', scale=5)
                            lora_weight = gr.Slider(label='Вес', minimum=modules.config.default_loras_min_weight,
                                                    maximum=modules.config.default_loras_max_weight, step=0.01, value=weight,
                                                    elem_classes='lora_weight', scale=5)
                            lora_ctrls += [lora_enabled, lora_model, lora_weight]

                with gr.Row():
                    refresh_files = gr.Button(label='Обновить', value='\U0001f504 Обновить список файлов', variant='secondary', elem_classes='refresh_button')
            with gr.Column(visible=False) as advanced_controls, gr.Column(visible=not flux_default) as sdxl_advanced:
                guidance_scale = gr.Slider(label='Следование запросу (CFG)', minimum=1.0, maximum=30.0, step=0.01,
                                           value=modules.config.default_cfg_scale,
                                           info='Чем выше значение, тем сильнее влияние запроса.')
                sharpness = gr.Slider(label='Резкость изображения', minimum=0.0, maximum=30.0, step=0.001,
                                      value=modules.config.default_sample_sharpness,
                                      info='Чем выше значение, тем резче изображение и текстуры.')
                gr.HTML('<a href="https://github.com/lllyasviel/Fooocus/discussions/117" target="_blank">\U0001F4D4 Документация</a>')
                dev_mode = gr.Checkbox(label='Режим отладки', value=modules.config.default_developer_debug_mode_checkbox, container=False)

                with gr.Column(visible=modules.config.default_developer_debug_mode_checkbox) as dev_tools:
                    with gr.Tab(label='Инструменты отладки'):
                        adm_scaler_positive = gr.Slider(label='Коэффициент положительного ADM', minimum=0.1, maximum=3.0,
                                                        step=0.001, value=1.5, info='Множитель положительного ADM. Значение 1.0 отключает масштабирование.')
                        adm_scaler_negative = gr.Slider(label='Коэффициент отрицательного ADM', minimum=0.1, maximum=3.0,
                                                        step=0.001, value=0.8, info='Множитель отрицательного ADM. Значение 1.0 отключает масштабирование.')
                        adm_scaler_end = gr.Slider(label='Завершение действия ADM', minimum=0.0, maximum=1.0,
                                                   step=0.001, value=0.3,
                                                   info='На какой доле шагов прекращается действие ADM.')

                        refiner_swap_method = gr.Dropdown(label='Способ перехода к модели доработки', value=flags.refiner_swap_method,
                                                          choices=['joint', 'separate', 'vae'])

                        adaptive_cfg = gr.Slider(label='Имитация CFG с учётом TSNR', minimum=1.0, maximum=30.0, step=0.01,
                                                 value=modules.config.default_cfg_tsnr,
                                                 info='Имитация CFG по алгоритму Fooocus '
                                                      'действует, когда основной CFG выше этого значения.')
                        clip_skip = gr.Slider(label='Пропуск слоёв CLIP', minimum=1, maximum=flags.clip_skip_max, step=1,
                                                 value=modules.config.default_clip_skip,
                                                 info='Пропуск слоёв CLIP помогает избежать переобучения. Значение 1 оставляет все слои, рекомендуемое значение — 2.')
                        sampler_name = gr.Dropdown(label='Сэмплер', choices=flags.sampler_list,
                                                   value=modules.config.default_sampler)
                        scheduler_name = gr.Dropdown(label='Планировщик', choices=flags.scheduler_list,
                                                     value=modules.config.default_scheduler)
                        vae_name = gr.Dropdown(label='VAE', choices=[modules.flags.default_vae] + modules.config.vae_filenames,
                                                     value=modules.config.default_vae, show_label=True)

                        generate_image_grid = gr.Checkbox(label='Собирать изображения каждого запуска в сетку',
                                                          info='Экспериментальная функция. На некоторых компьютерах и при медленном соединении возможны задержки.',
                                                          value=False)

                        overwrite_step = gr.Slider(label='Задать число шагов вручную',
                                                   minimum=-1, maximum=200, step=1,
                                                   value=modules.config.default_overwrite_step,
                                                   info='Используйте −1 для автоматического значения. Параметр для отладки.')
                        overwrite_switch = gr.Slider(label='Задать шаг перехода к доработке вручную',
                                                     minimum=-1, maximum=200, step=1,
                                                     value=modules.config.default_overwrite_switch,
                                                     info='Используйте −1 для автоматического значения. Параметр для отладки.')
                        overwrite_width = gr.Slider(label='Задать ширину вручную',
                                                    minimum=-1, maximum=2048, step=1, value=-1,
                                                    info='Используйте −1 для автоматического значения. Параметр для отладки. '
                                                         'Нестандартные размеры могут снизить качество SDXL.')
                        overwrite_height = gr.Slider(label='Задать высоту вручную',
                                                     minimum=-1, maximum=2048, step=1, value=-1,
                                                     info='Используйте −1 для автоматического значения. Параметр для отладки. '
                                                          'Нестандартные размеры могут снизить качество SDXL.')
                        disable_preview = gr.Checkbox(label='Отключить предпросмотр', value=modules.config.default_black_out_nsfw,
                                                      interactive=not modules.config.default_black_out_nsfw,
                                                      info='Скрывает предпросмотр во время генерации.')
                        disable_intermediate_results = gr.Checkbox(label='Скрыть промежуточные результаты',
                                                      value=flags.Performance.has_restricted_features(modules.config.default_performance),
                                                      info='Показывает только готовые изображения.')

                        disable_seed_increment = gr.Checkbox(label='Сохранять начальное число для всех кадров',
                                                             info='Использует одно начальное число для всех кадров запуска.',
                                                             value=False)
                        read_wildcards_in_order = gr.Checkbox(label="Подставлять варианты из файлов по порядку", value=False)

                        black_out_nsfw = gr.Checkbox(label='Заменять материалы 18+ чёрным кадром', value=modules.config.default_black_out_nsfw,
                                                     interactive=not modules.config.default_black_out_nsfw,
                                                     info='При обнаружении материалов 18+ показывает чёрный кадр.')

                        black_out_nsfw.change(lambda x: gr.update(value=x, interactive=not x),
                                              inputs=black_out_nsfw, outputs=disable_preview, queue=False,
                                              show_progress=False)

                        if not args_manager.args.disable_metadata:
                            save_metadata_to_images = gr.Checkbox(label='Записывать метаданные в изображения', value=modules.config.default_save_metadata_to_images,
                                                                  info='Сохраняет параметры, по которым можно повторить генерацию.')
                            metadata_scheme = gr.Radio(label='Формат метаданных', choices=flags.metadata_scheme, value=modules.config.default_metadata_scheme,
                                                       info='Параметры запроса по изображению не сохраняются. Для совместимости с Civitai используйте PNG и A1111.',
                                                       visible=modules.config.default_save_metadata_to_images)

                            save_metadata_to_images.change(lambda x: gr.update(visible=x), inputs=[save_metadata_to_images], outputs=[metadata_scheme],
                                                           queue=False, show_progress=False)

                    with gr.Tab(label='Доработка кистью'):
                        debugging_inpaint_preprocessor = gr.Checkbox(label='Отладка подготовки кадра для кисти', value=False)
                        inpaint_disable_initial_latent = gr.Checkbox(label='Отключить исходное скрытое представление', value=False)
                        inpaint_engine = gr.Dropdown(label='Версия модели для кисти',
                                                     value=modules.config.default_inpaint_engine_version,
                                                     choices=flags.inpaint_engine_versions,
                                                     info='Для модели Fooocus используйте режим качества или скорости без ускоряющих LoRA.')
                        inpaint_strength = gr.Slider(label='Сила изменений по маске',
                                                     minimum=0.0, maximum=1.0, step=0.001, value=1.0,
                                                     info='Соответствует силе шумоподавления в A1111.')
                        inpaint_respective_field = gr.Slider(label='Область обработки',
                                                             minimum=0.0, maximum=1.0, step=0.001, value=0.618,
                                                             info='Задаёт область обработки. '
                                                                  'При 0 используется только маска. '
                                                                  'При 1 используется весь кадр.')
                        inpaint_ctrls = [debugging_inpaint_preprocessor, inpaint_disable_initial_latent, inpaint_engine,
                                         inpaint_strength, inpaint_respective_field]

                    with gr.Tab(label='FreeU'):
                        freeu_enabled = gr.Checkbox(label='Включить', value=False)
                        freeu_b1 = gr.Slider(label='B1', minimum=0, maximum=2, step=0.01, value=1.01)
                        freeu_b2 = gr.Slider(label='B2', minimum=0, maximum=2, step=0.01, value=1.02)
                        freeu_s1 = gr.Slider(label='S1', minimum=0, maximum=4, step=0.01, value=0.99)
                        freeu_s2 = gr.Slider(label='S2', minimum=0, maximum=4, step=0.01, value=0.95)
                        freeu_ctrls = [freeu_enabled, freeu_b1, freeu_b2, freeu_s1, freeu_s2]

                def dev_mode_checked(r):
                    return gr.update(visible=r)

                dev_mode.change(dev_mode_checked, inputs=[dev_mode], outputs=[dev_tools],
                                queue=False, show_progress=False)

                def refresh_files_clicked(current):
                    results = [refresh_sdxl(current)]
                    results += [gr.update(choices=['None'] + modules.config.model_filenames)]
                    results += [gr.update(choices=[flags.default_vae] + modules.config.vae_filenames)]
                    for i in range(modules.config.default_max_lora_number):
                        results += [gr.update(interactive=True),
                                    gr.update(choices=['None'] + modules.config.lora_filenames), gr.update()]
                    return results

                refresh_files_output = [base_model, refiner_model, vae_name]
                refresh_files.click(refresh_files_clicked, base_model, refresh_files_output + lora_ctrls,
                                    queue=False, show_progress=False).then(
                    picker_settings, outputs=picker_config, queue=False).then(
                    None, inputs=picker_config, _js=model_picker.browser_setup(), queue=False)

            with advanced_controls:
                flux_advanced = gr.Markdown('Режим, размер кадра и начальное число задаются во вкладке «Настройки».',
                                            visible=flux_default)

        advanced_checkbox.change(lambda enabled: [gr.update(visible=enabled) for _ in range(3)], advanced_checkbox,
                                 [advanced_column, editing_column, removal_column], queue=False, show_progress=False).then(
            None, _js='refresh_grid_delayed', queue=False, show_progress=False)

        workspace_downloads = [create_download, edit_download, removal_download, upscale_download]

        def download_view(previous, catalog, directory, release, official, *, refresh_inventory=False):
            state = model_downloads.status()
            phase, pid, selection = state.get('state'), state.get('pid'), state.get('download_selection')
            job = (phase, pid, selection)
            prior_job, prior_status, prior_progress, prior_sources, prior_disabled = previous or (None, '', '', None, None)
            running = phase in ('running', 'cancelling')
            changed = job != prior_job
            ready = bool(pid) and not running and changed
            checkpoint = gr.update()
            if (ready and selection == install.SDXL_SELECTION and phase == 'ready'
                    and (prior_job or not installed_model(flux_jobs.SDXL))):
                name = install.SDXL_FILE
                checkpoint = refresh_sdxl(name)
                if sdxl_checkpoints.available(modules.config, name):
                    sdxl_checkpoints.remember(modules.config, name)
            if ready and prior_job and selection == install.SDXL_SELECTION and phase == 'error':
                gr.Warning(state['message'])
            disabled = model_downloads.automatic_disabled()
            policy_changed = disabled != prior_disabled
            catalog = catalog if catalog and catalog.directory == directory.strip() else None
            sources = (catalog, release, official)
            listing, catalog_report = gr.update(), gr.update()
            button, compatible = gr.update(), gr.update()
            if changed or refresh_inventory or sources != prior_sources:
                try:
                    mirror = bool(model_downloads.install.mirror_base(release.strip().rstrip('/')))
                except ValueError:
                    mirror = False
                listing, all_models, compatible_models = model_inventory(
                    catalog=catalog, mirror=mirror, official=official, running=running,
                    selected_cancelled=phase == 'cancelled' and selection == 'selected')
                catalog_report = model_downloads.catalog_report(catalog, all_models, compatible_models, mirror or official)
                button = gr.update(value=model_downloads.button_label(all_models, catalog=bool(catalog)), interactive=not running)
                compatible = gr.update(value=model_downloads.button_label(compatible_models, compatible=True, catalog=bool(catalog)),
                                       interactive=not running and bool(compatible_models[0]))
                if phase == 'cancelled':
                    if selection == 'all':
                        button = gr.update(value=model_downloads.resume_button_label(state, all_models, catalog=bool(catalog)),
                                           interactive=True)
                    elif selection == 'compatible' and compatible.get('interactive'):
                        compatible = gr.update(value=model_downloads.resume_button_label(state, compatible_models, catalog=bool(catalog)),
                                               interactive=True)
            presentation = model_downloads.presentation(state)
            progress = model_downloads.presentation(state, compact=True) if running else ''
            progress_updates = [progress if progress != prior_progress else gr.update() for _ in workspace_downloads]
            return (presentation if presentation != prior_status else gr.update(),
                    *progress_updates, button, compatible, listing, (job, presentation, progress, sources, disabled),
                    picker_settings() if changed or refresh_inventory or policy_changed else gr.update(),
                    disabled if policy_changed else gr.update(),
                    catalog_report, checkpoint)

        def refresh_model_list(directory, release, official, previous):
            check_download_access(directory)
            catalog = model_downloads.scan_catalog(directory.strip()) if directory.strip() else None
            return (*download_view(previous, catalog, directory, release, official, refresh_inventory=True), catalog)

        def start_model_download(directory, release, official, previous, catalog, *, packages=None, selection=None):
            check_download_access(directory)
            try:
                if selection is None:
                    phase, _, last_selection = previous[0] if previous else (None, None, None)
                    if phase == 'cancelled' and last_selection == 'all':
                        selection = 'all'
                    else:
                        selection = 'all' if model_inventory()[1][0] else 'verify'
                job = model_downloads.start(directory, release, official, packages=packages, download_selection=selection)
            except (OSError, ValueError) as error:
                raise gr.Error(str(error)) from error
            return download_view(previous, catalog, directory, release, official, refresh_inventory=job is not None)

        def start_compatible_download(directory, release, official, previous, catalog):
            if not model_inventory()[2][0]:
                return download_view(previous, catalog, directory, release, official, refresh_inventory=True)
            packages = model_downloads.install.selection(compatible_downloads)
            return start_model_download(directory, release, official, previous, catalog,
                                        packages=packages, selection='compatible')

        def start_selected_download(names, directory, release, official, previous, catalog):
            try:
                packages = model_downloads.selected_packages(names)
            except ValueError as error:
                raise gr.Error(str(error)) from error
            if not packages or model_downloads.packages_ready(packages):
                return download_view(previous, catalog, directory, release, official, refresh_inventory=True)
            return start_model_download(directory, release, official, previous, catalog,
                                        packages=packages, selection='selected')

        def cancel_model_download(token, *view_inputs):
            try:
                model_downloads.cancel(token)
            except OSError as error:
                raise gr.Error(str(error)) from error
            return download_view(*view_inputs)

        download_outputs = [download_status, *workspace_downloads, download_button, download_compatible, download_inventory, download_version,
                            picker_config, download_disabled, download_catalog_report, base_model]
        refresh_inputs = [*download_sources, download_version]
        download_inputs = [*refresh_inputs, download_catalog]
        view_inputs = [download_version, download_catalog, *download_sources]
        download_refresh.click(refresh_model_list, refresh_inputs, [*download_outputs, download_catalog],
                               queue=False, show_progress='minimal', api_name=False)
        download_button.click(start_model_download, download_inputs, download_outputs,
                              queue=False, show_progress=False, api_name=False)
        download_compatible.click(start_compatible_download, download_inputs, download_outputs,
                                  queue=False, show_progress=False, api_name=False)
        download_selected.click(start_selected_download, [download_packages, *download_inputs], download_outputs,
                                _js='(_, ...inputs) => [window.fooocusSelectedModels ?? [], ...inputs]',
                                queue=False, show_progress=False, api_name=False)
        download_poll.click(download_view, view_inputs, download_outputs,
                            queue=False, show_progress=False, api_name=False)
        download_cancel.click(cancel_model_download, [download_token, *view_inputs], download_outputs,
                              _js='(_, ...inputs) => [window.fooocusDownloadToken, ...inputs]',
                              queue=False, show_progress=False, api_name=False)
        shared.gradio_root.load(None, _js=model_downloads.POLL, queue=False)

        if local_sdxl:
            sdxl_dispatch = gr.Button(elem_id='sdxl-dispatch')
            sdxl_origin = gr.Textbox(visible=False)

            def setup_sdxl(origin, previous, catalog, directory, release, official, request: gr.Request):
                if not ui_desktop.local_request(request):
                    raise gr.Error('Установить SDXL можно только на компьютере с Fooocus Nova.')
                if not official:
                    raise gr.Error('Включите «Использовать источники проектов» в разделе «Настройки → Модели».')
                try:
                    model_downloads.start_sdxl(automatic=origin != 'settings')
                except (OSError, ValueError) as error:
                    raise gr.Error(str(error)) from error
                return download_view(previous, catalog, directory, release, official, refresh_inventory=True)

            shared.gradio_root.load(None, _js=sdxl_setup.SETUP, queue=False)
            sdxl_dispatch.click(setup_sdxl, [sdxl_origin, *view_inputs], download_outputs, _js=sdxl_setup.SUBMIT,
                                queue=False, show_progress=False, api_name=False)

        state_is_generating = gr.State(False)

        load_data_outputs = [image_number, prompt, negative_prompt, style_selections,
                             performance_selection, overwrite_step, overwrite_switch, aspect_ratios_selection,
                             overwrite_width, overwrite_height, guidance_scale, sharpness, adm_scaler_positive,
                             adm_scaler_negative, adm_scaler_end, refiner_swap_method, adaptive_cfg, clip_skip,
                             base_model, refiner_model, refiner_switch, sampler_name, scheduler_name, vae_name,
                             seed_random, image_seed, inpaint_engine, generate_button,
                             load_parameter_button] + freeu_ctrls + lora_ctrls

        def load_project_parameters(raw, is_generating):
            values = modules.meta_parser.load_parameter_button_click(raw, is_generating, flags.inpaint_option_default)
            # The pinned parser returns controls from the original Fooocus form.
            del values[0]
            first_removed = load_data_outputs.index(inpaint_engine) + 1
            del values[first_removed:first_removed + 2 + modules.config.default_enhance_tabs]
            index = load_data_outputs.index(style_selections)
            if isinstance(values[index], list):
                values[index] = [style for style in values[index] if style in style_sorter.all_styles]
            return values

        def change_generator(engine, speed):
            text_engine = engine in flux_jobs.PACKAGES
            speeds = generation_modes(engine)
            fallback = ('Speed' if engine == flux_jobs.QWEN else 'Quality') if text_engine else modules.config.default_performance
            perf = gr.update(choices=ui_text.mode_choices(speeds),
                             value=speed if speed in speeds else fallback if fallback in speeds else 'Quality')
            visibility = gr.update(visible=not text_engine)
            return perf, visibility, visibility, visibility, visibility, gr.update(visible=text_engine)

        generator_choice.change(change_generator, [generator_choice, performance_selection],
                                [performance_selection, negative_prompt, sdxl_models, sdxl_loras, sdxl_advanced, flux_advanced], queue=False,
                                _js=ui_preferences.remembered_speed('speed'))
        def upscale_frame_size(key):
            if not key:
                return None
            try:
                with Image.open(output_history.frame_path(modules.config.path_outputs, key)) as source:
                    return source.size
            except (OSError, ValueError):
                return None

        def describe_upscale(key, choice):
            choice = history_upscale.MODE_BY_OPTION.get(choice, choice)
            description = upscale_description(choice)
            size = upscale_frame_size(key)
            if size is None:
                return description
            width, height = size
            resolution = f'**Текущий кадр — {width} × {height} пикс.**'
            if choice in history_upscale.MODELS:
                target_width, target_height = history_upscale.target_size((width, height), choice)
                resolution += f' · Ожидаемый размер — {target_width} × {target_height} пикс.'
            return f'{description}\n\n{resolution}'

        def set_automatic_downloads_disabled(disabled):
            try:
                model_downloads.set_automatic_disabled(disabled)
            except OSError as error:
                raise gr.Error(str(error)) from error
            return picker_settings()

        download_disabled.input(set_automatic_downloads_disabled, download_disabled, picker_config,
                                queue=False, show_progress=False, api_name=False)
        shared.gradio_root.load(model_downloads.automatic_disabled, outputs=download_disabled,
                                queue=False, show_progress=False, api_name=False)

        def editor_speed_controls(model, speed):
            speeds = editor_modes(model)
            return gr.update(choices=ui_text.mode_choices(speeds), value=speed if speed in speeds else 'Quality')

        editor_model.change(editor_speed_controls, [editor_model, editor_performance], editor_performance,
                            queue=False, show_progress=False)

        def refresh_model_choices(generator, editor, remover, upscaler, key, upscaling, speed, edit_speed):
            groups = (model_states(create_names), editor_profiles(), removal_profiles())
            disabled = model_downloads.automatic_disabled()
            updates = [gr.update() if options.get(selected, {}).get('enabled') else
                       gr.update(value=None if disabled else model_picker.first_available(options, preferred=flux_jobs.FLUX))
                       for options, selected in zip(groups, (generator, editor, remover))]
            choices = available_upscales()
            if upscaler not in choices:
                upscaler = None if disabled else next(iter(choices), None)
            remover = updates[2].get('value', remover)
            return (*updates, gr.update(choices=choices, value=upscaler, interactive=bool(choices)),
                    gr.update(interactive=bool(key and upscaler) and not upscaling), describe_upscale(key, upscaler),
                    change_generator(updates[0].get('value', generator), speed)[0],
                    editor_speed_controls(updates[1].get('value', editor), edit_speed),
                    gr.update(interactive=groups[2].get(remover, {}).get('enabled', False)))

        picker_config.change(refresh_model_choices,
                             [generator_choice, editor_model, removal_model, upscale_model, history_choice, upscale_running,
                              performance_selection, editor_performance],
                             [generator_choice, editor_model, removal_model, upscale_model, upscale_submit, upscale_note,
                              performance_selection, editor_performance, apply_removal],
                             queue=False, show_progress=False)

        def classic_upscale_task(key, choice, automatic, random_seed, previous, values, sources):
            weights = Path(modules.config.path_upscale_models) / history_upscale.FOOOCUS_WEIGHT
            if not weights.is_file():
                raise gr.Error(f'Подключите локальные веса Fooocus {weights.name} через -SdxlModels.')
            with Image.open(output_history.frame_path(modules.config.path_outputs, key)) as source:
                pixels = np.array(source.convert('RGB'))
            if choice == history_upscale.FOOOCUS_FAST:
                task = worker.AsyncTask(args=[])
                task.output_format = values[ctrls.index(output_format)]
                task.black_out_nsfw = values[ctrls.index(black_out_nsfw)]
            else:
                values = list(values)
                prompt_index = ctrls.index(prompt)
                text = values[prompt_index]
                prompts = prepare_prompt(text, automatic, previous, sources) if text.strip() else {}
                if prompts:
                    values[prompt_index] = prompts['submitted']
                seed_index = ctrls.index(image_seed)
                values[seed_index] = refresh_seed(random_seed, values[seed_index])
                task = get_task(flux_jobs.SDXL, *values)
                task.prompt_history = prompts
                task.image_number, task.generate_image_grid = 1, False
            task.upscale_model, task.source_key = choice, key
            task.input_pixels = pixels
            return task

        def submit_upscale(key, choice, automatic, random_seed, previous, directory, release, official, *values):
            if not key:
                raise gr.Error('Выберите кадр из истории.')
            choice = history_upscale.MODE_BY_OPTION.get(choice, choice)
            if choice not in upscale_minimums:
                raise gr.Error('Выберите модель увеличения.')
            if not model_picker.fits_vram(device_mib, upscale_minimums[choice]):
                raise gr.Error(model_picker.vram_hint(device_mib, upscale_minimums[choice]))
            if not upscale_available(choice):
                raise gr.Error(model_downloads.MISSING)
            classic = choice in history_upscale.FOOOCUS_MODES
            caption = choice.replace(' · фото', ' · Фото')
            report = task_progress('Увеличение')

            def bar(percent, stage, finished=False):
                return report(percent, f'{caption} · {stage}', finished=finished)

            yield (gr.update(interactive=False), gr.update(), gr.update(), gr.update(), bar(0, 'Подготовка кадра'), True,
                   None, gr.update(visible=True, interactive=False, value='Остановить'))
            try:
                sources = (directory, release, official)
                if classic:
                    task = classic_upscale_task(key, choice, automatic, random_seed, previous, values, sources)
                else:
                    ensure_models([history_upscale.MODELS[choice][0]], sources)
                    task = worker.AsyncTask(args=[])
                    task.generator, task.source_key = history_upscale.ACTION, key
                    task.upscale_model, task.instruction = choice, None
            except (OSError, RuntimeError, ValueError, gr.Error) as error:
                yield (gr.update(interactive=upscale_available(choice)), gr.update(), gr.update(), gr.update(), bar(0, str(error), True), False,
                       None, gr.update(visible=False))
                return
            prompts = task.prompt_history
            task.upscale_estimate = history_upscale.UpscaleEstimate()
            yield (gr.update(), gr.update(), prompts['submitted'] if prompts else gr.update(),
                   prompts if prompts else gr.update(), bar(1, 'В очереди'), gr.update(),
                   task, gr.update(interactive=True))
            worker.async_tasks.append(task)
            selected = error = None
            percent, stage = 1, 'В очереди'
            last_vram_sample = float('-inf')
            vram_text = ''
            for flag, value in history_task_events(task, refresh=True):
                if flag == 'finish':
                    selected = value[0] if value else None
                    break
                if flag == 'error':
                    error = value
                    continue
                if flag == 'warning':
                    gr.Warning(value)
                    continue
                progress = history_upscale.progress_stage(flag, value)
                if progress is not None:
                    completed, stage = progress
                    percent = max(percent, completed)
                elif flag != 'tick':
                    continue
                started = getattr(task, 'generation_started', None)
                if started is None:
                    continue
                now = time.monotonic()
                if task.upscale_vram and task.upscale_vram.device.type != 'cpu' and now - last_vram_sample >= 1:
                    vram_text = f' · VRAM: {task.upscale_vram.current_text()}'
                    last_vram_sample = now
                message = f'{stage} · Прошло {now - started:.1f} с · {task.upscale_estimate.caption(now)}{vram_text}'
                yield (gr.update(), gr.update(), gr.update(), gr.update(), bar(percent, message), gr.update(),
                       gr.update(), gr.update())
            if classic and selected:
                child = selected
                selected = history_key(child)
                effective = task.effective_prompts.get(str(child))
                if selected and effective is not None:
                    try:
                        prompts = dict(task.prompt_history, effective=effective)
                        image_log.record(modules.config.path_outputs, selected, prompts=prompts)
                    except (OSError, ValueError) as error:
                        gr.Warning(f'Не удалось обновить журнал кадра: {error}')
            if selected:
                metrics = getattr(task, 'upscale_result', None)
                if metrics is None:
                    metrics = history_upscale.result_metrics(task, upscale_frame_size(selected))
                dimensions = f' · {metrics["width"]} × {metrics["height"]} пикс.' if 'width' in metrics else ''
                elapsed = f'{metrics["seconds"]:.1f}'
                device = metrics['device']
                memory = f' · VRAM: {image_log.vram_text(metrics)}' if device == 'GPU' else ''
                summary = bar(100, f'Готово{dimensions} · Использовано {device}{memory} · {elapsed} с', finished=True)
            else:
                outcome = 'Остановлено' if task.last_stop else error or 'Увеличение не завершилось'
                summary = bar(percent, outcome, finished=True)
            yield (gr.update(interactive=upscale_available(choice)), selected if selected else gr.update(), gr.update(), gr.update(), summary, False,
                   None, gr.update(visible=False))

        def stop_upscale(task):
            if task is not None:
                task.last_stop = 'stop'
                if task.processing and task.generator == flux_jobs.SDXL:
                    memory.interrupt_current_processing()
            return gr.update(interactive=False, value='Останавливаю…')

        upscale_stop.click(stop_upscale, upscale_task, upscale_stop, queue=False, show_progress=False)

        def upscale_controls(key, choice, running):
            return describe_upscale(key, choice), gr.update(interactive=bool(key) and not running and upscale_available(choice))

        for component in (history_choice, upscale_model):
            component.change(upscale_controls, [history_choice, upscale_model, upscale_running], [upscale_note, upscale_submit],
                             queue=False, show_progress=False)

        def remove_marked_object(key, data, model, radius, directory, release, official):
            started_at = time.monotonic()
            last_stage = None
            report = task_progress('Удаление')

            def bar(percent, title, *, finished=False):
                nonlocal last_stage
                if not colab and title != last_stage:
                    print(title, flush=True)
                    last_stage = title
                seconds = time.monotonic() - started_at
                elapsed = f'{seconds:.1f} с' if colab and finished else duration(seconds)
                return report(percent, f'{title} · Прошло {elapsed}', finished=finished)

            percent = 0
            automatic = model == history_edits.AUTO_MODEL
            yield None, bar(percent, 'Удаление · Подготовка маски')
            try:
                path = output_history.frame_path(modules.config.path_outputs, key)
                sketch = removal_brush.sketch(path, data)
                profiles = removal_profiles()
                if not profiles.get(model, {}).get('enabled'):
                    raise ValueError(profiles.get(model, {}).get('hint', 'Выберите модель удаления.'))
                if automatic:
                    model = next(name for name in (history_edits.BIG_LAMA_CUDA, history_edits.BIG_LAMA, history_edits.TELEA)
                                 if profiles[name]['enabled'])
                if model == history_edits.BIG_LAMA_CUDA:
                    check_download_access(directory)
                    percent = 5
                    yield None, bar(percent, 'Big-LaMa · Подготовка среды CUDA')
                    try:
                        model_downloads.ensure([], directory, release, official, lama_device=operation_device.index)
                    except model_downloads.Cancelled:
                        raise
                    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
                        if not automatic:
                            raise
                        print(f'Big-LaMa CUDA: {error}', flush=True)
                        model = history_edits.BIG_LAMA
                        yield None, bar(percent, 'Big-LaMa · Переход с CUDA на CPU')
                if model != history_edits.TELEA:
                    percent = 10
                    yield None, bar(percent, 'Big-LaMa · Проверка файлов модели')
                    ensure_models(['lama'], (directory, release, official))
                model = history_edits.removal_model(model)
            except (OSError, RuntimeError, ValueError, gr.Error, subprocess.SubprocessError) as error:
                yield None, bar(percent, f'Удаление · {error}', finished=True)
                return
            task = worker.AsyncTask(args=[])
            task.generator, task.source_key = history_edits.REMOVE, key
            task.sketch, task.instruction = sketch, None
            task.removal_model, task.removal_radius = model, radius
            task.removal_automatic = automatic
            vram = VramUsage(operation_device) if colab and model == history_edits.BIG_LAMA_CUDA else None
            percent = 15
            stage = 'В очереди'
            yield None, bar(percent, f'{model} · {stage}')
            worker.async_tasks.append(task)
            error = 'Удаление не завершилось'
            for flag, value in history_task_events(task, refresh=True, vram=vram):
                if flag == 'preview':
                    percent, stage, _ = value
                label = task.removal_model
                if label == history_edits.BIG_LAMA:
                    label += ' (CPU)'
                if flag in ('preview', 'tick'):
                    yield None, bar(percent, f'{label} · {stage}')
                elif flag == 'error':
                    error = value
                elif flag == 'finish':
                    if value:
                        summary = f'{label} · Готово'
                        if colab:
                            usage = vram.peak_text if task.removal_model == history_edits.BIG_LAMA_CUDA else '0 ГБ (CPU)'
                            summary += f' · VRAM: {usage}'
                        yield (key, value[0]), bar(100, summary, finished=True)
                    else:
                        yield None, bar(percent, f'{label} · {error}', finished=True)

        def start_removal(key, data, request_id, previous, model, radius, directory, release, official):
            if not key or not data or not request_id:
                return gr.update()
            if previous and (previous.request_id == request_id or not previous.snapshot[0]):
                return gr.update()
            events = remove_marked_object(key, data, model, radius, directory, release, official)
            return removal_brush.RemovalOperation(request_id, events)

        def poll_removal(request_id, expired, operation, current):
            unchanged = tuple(gr.update() for _ in range(6))
            if not request_id:
                return gr.update(), *unchanged
            if not operation or operation.request_id != request_id:
                if not expired:
                    return gr.update(), *unchanged
                result, error = None, 'Не удалось запустить удаление. Повторите выделение.'
                progress = None
            else:
                finished, result, progress, error = operation.snapshot
                if not finished:
                    if progress:
                        running = f'class="loader-container" data-removal-running="{escape(request_id, quote=True)}"'
                        progress = dict(progress, value=progress['value'].replace('class="loader-container"', running, 1))
                    return progress or gr.update(), *unchanged
            if error or not progress or 'class="finished-progress"' not in progress.get('value', ''):
                result = None
                progress = operation_progress(0, error or 'Удаление не завершилось.', finished=True, error=True)
            marker = f'class="finished-progress" data-removal-request="{escape(request_id, quote=True)}"'
            key = result[1] if result and current in result else None
            if key:
                marker += f' data-removal-source="{escape(result[0], quote=True)}"'
                marker += f' data-removal-result="{escape(key, quote=True)}"'
            progress = dict(progress, value=progress['value'].replace('class="finished-progress"', marker, 1))
            if key and current == result[0]:
                images, keys = display_history(key)
                path = images[0]
                return progress, result, key, images, keys, path, removal_brush.frame(path, key)
            return progress, *unchanged

        def reset_selection(current, last_removal):
            if last_removal and current and current == last_removal[1]:
                parent = last_removal[0]
                return parent, *display_history(parent)
            return gr.update(), gr.update(), gr.update()

        reset_removal.click(reset_selection, [history_choice, removal_result], [history_choice, gallery, gallery_keys],
                            queue=False, _js="""(current, result) => [
                                document.querySelector('#remove-workspace').clearRemovalSelection() ? null : current, result
                            ]""")
        shared.gradio_root.load(None, queue=False, _js=removal_brush.SETUP)
        def removal_controls(choice):
            enabled = removal_profiles().get(choice, {}).get('enabled', False)
            hint = 'Выберите доступную модель удаления в режиме «Эксперт».'
            return gr.update(visible=uses_telea(choice)), gr.update(interactive=enabled), gr.update(value=hint, visible=not enabled)

        removal_model.change(removal_controls, removal_model, [removal_radius, apply_removal, removal_hint],
                             queue=False, show_progress=False)
        apply_removal.click(start_removal,
                            [history_choice, mask_payload, removal_request, removal_operation,
                             removal_model, removal_radius] + download_sources,
                            removal_operation, _js=removal_brush.SUBMIT, queue=False,
                            show_progress=False, api_name=False)
        removal_poll.click(poll_removal, [removal_request, removal_request_expired, removal_operation, history_choice],
                           [removal_progress, removal_result, history_choice, gallery, gallery_keys,
                            removal_preview, object_mask],
                           _js=removal_brush.POLL, queue=False, show_progress=False, api_name=False)
        performance_selection.change(lambda x, engine: [gr.update(interactive=engine == flux_jobs.SDXL and not flags.Performance.has_restricted_features(x))] * 11 +
                                               [gr.update(visible=engine == flux_jobs.SDXL and not flags.Performance.has_restricted_features(x))] * 1 +
                                               [gr.update(value=flags.Performance.has_restricted_features(x))] * 1,
                                     inputs=[performance_selection, generator_choice],
                                     outputs=[
                                         guidance_scale, sharpness, adm_scaler_end, adm_scaler_positive,
                                         adm_scaler_negative, refiner_switch, refiner_model, sampler_name,
                                         scheduler_name, adaptive_cfg, refiner_swap_method, negative_prompt, disable_intermediate_results
                                     ], queue=False, show_progress=False)

        output_format.input(lambda x: gr.update(output_format=x), inputs=output_format)

        ctrls = [currentTask, resolution_scale, generate_image_grid]
        ctrls += [
            prompt, negative_prompt, style_selections,
            performance_selection, aspect_ratios_selection, image_number, output_format, image_seed,
            read_wildcards_in_order, sharpness, guidance_scale
        ]

        ctrls += [base_model, refiner_model, refiner_switch] + lora_ctrls
        ctrls += [disable_preview, disable_intermediate_results, disable_seed_increment, black_out_nsfw]
        ctrls += [adm_scaler_positive, adm_scaler_negative, adm_scaler_end, adaptive_cfg, clip_skip]
        ctrls += [sampler_name, scheduler_name, vae_name]
        ctrls += [overwrite_step, overwrite_switch, overwrite_width, overwrite_height, refiner_swap_method]
        ctrls += freeu_ctrls
        ctrls += inpaint_ctrls

        if not args_manager.args.disable_metadata:
            ctrls += [save_metadata_to_images, metadata_scheme]

        upscale_submit.click(submit_upscale, [history_choice, upscale_model, auto_translate, seed_random,
                                             create_prompt_history] + download_sources + ctrls,
                             [upscale_submit, history_choice, prompt, create_prompt_history, upscale_progress, upscale_running,
                              upscale_task, upscale_stop],
                             show_progress=False).then(
            display_history, history_choice, [gallery, gallery_keys], queue=False)

        def editor_source(key):
            if not key:
                raise ValueError('Откройте изображение или выберите кадр из истории.')
            return output_history.frame_path(modules.config.path_outputs, key)

        def select_editor_model(model, inpaint_engine):
            if model == history_edits.AUTO_MODEL:
                options = (flux_jobs.SDXL, model_picker.EDIT_QWEN, flux_jobs.FLUX) if inpaint_engine is not None else edit_names
                model = model_picker.first_available(model_states(options, inpaint_engine), preferred=flux_jobs.FLUX)
                if model is None:
                    automatic = editor_profiles()[history_edits.AUTO_MODEL]
                    if not automatic['enabled']:
                        raise gr.Error(automatic['hint'])
                    raise gr.Error('Подключите подходящую модель редактирования. Для кисти SDXL нужны веса Fooocus Inpaint.')
            if model not in edit_names:
                hint = 'Выберите доступную модель редактирования в режиме «Эксперт».'
                if model_downloads.automatic_disabled():
                    hint += ' ' + model_downloads.MISSING
                raise gr.Error(hint)
            require_model(model, inpaint_engine)
            return model

        def editor_task(key, source, prompts, sketch, ink, model, speed, random_seed, sources, values):
            text = prompts['submitted'].strip()
            root = modules.config.path_outputs
            mask = None
            if ink is not None:
                if not output_history.matching_parent(root, key, sketch.get('image')):
                    raise gr.Error('Откройте выбранный кадр в кисти.')
                mask = Image.fromarray(ink).convert('L')
            if model in (model_picker.EDIT_QWEN, flux_jobs.FLUX):
                packages = flux_jobs.required_packages(model) if model == flux_jobs.FLUX else ['qwen']
                if model == model_picker.EDIT_QWEN and speed == 'Speed':
                    packages.append('qwen-lightning')
                ensure_models(packages, sources)
                task = worker.AsyncTask(args=[])
                task.source_key = key
                task.edit_mask = mask
                if model == flux_jobs.FLUX:
                    task.generator, task.prompt = model, text
                    task.performance_selection = flags.Performance(speed)
                    task.seed = refresh_seed(random_seed, values[ctrls.index(image_seed)])
                else:
                    task.generator, task.instruction = history_edits.QWEN, text
                    task.edit_steps = 4 if speed == 'Speed' else 40
            else:
                task = get_task(flux_jobs.SDXL, *values)
                task.history_parent, task.prompt = key, text
                task.prompt_history = prompts
                task.edit_source, task.edit_mask = source, mask
                if mask is not None:
                    task.edit_operation = 'sdxl-inpaint'
                    task.inpaint_input_image = sketch
                    task.output_format = 'png'
                else:
                    task.edit_operation = 'sdxl-img2img'
                    task.input_pixels = np.asarray(output_history.load_for_brush(root, key))
                task.image_number, task.generate_image_grid = 1, False
                if random_seed:
                    task.seed = refresh_seed(True, task.seed)
            return task

        def edit_selected(key, text, automatic, previous, sketch, model, speed, random_seed,
                          directory, release, official, *values):
            started_at = time.monotonic()
            report = task_progress('Редактирование')
            unchanged_frame = (gr.update(), gr.update(), gr.update())
            ink = sketch.get('mask') if isinstance(sketch, dict) else None
            if ink is not None and not ink.any():
                ink = None
            try:
                source = editor_source(key)
                engine = values[ctrls.index(inpaint_engine)] if ink is not None else None
                model = select_editor_model(model, engine)
                modes = generation_modes(model) if model == flux_jobs.SDXL else editor_modes(model)
                if speed not in modes:
                    raise gr.Error(f'Для выбранной скорости нужны дополнительные файлы. {model_downloads.MISSING}')
            except (OSError, ValueError, gr.Error) as error:
                gr.Warning(str(error))
                yield (gr.update(), gr.update(), gr.update(interactive=False), gr.update(), False, *unchanged_frame)
                return
            sources = (directory, release, official)
            translating = automatic and prompt_translation.needs_translation(text or '') and (
                not previous or text != previous['submitted'])
            stage = 'Перевод запроса' if translating else 'Подготовка запроса'
            mode = ui_text.mode_name(speed)
            yield (report(0, f'Редактирование · {stage} · Режим: {mode}'), gr.update(interactive=False),
                   gr.update(interactive=False), gr.update(), True, *unchanged_frame)
            try:
                prompts = prepare_prompt(text, automatic, previous, sources)
                yield (report(5, f'Редактирование · Подготовка кадра и модели · Режим: {mode}'),
                       gr.update(value=prompts['submitted']), gr.update(), prompts, gr.update(), *unchanged_frame)
                task = editor_task(key, source, prompts, sketch, ink, model, speed, random_seed, sources, values)
            except (OSError, RuntimeError, ValueError, gr.Error) as error:
                yield (report(0, f'Редактирование · {error}', finished=True), gr.update(),
                       gr.update(), gr.update(), gr.update(), *unchanged_frame)
                return

            def feedback(progress, frame=unchanged_frame):
                return progress, gr.update(), gr.update(), gr.update(), gr.update(), *frame

            if model == flux_jobs.SDXL:
                for progress, *_ in generate_clicked(task, edit_started_at=started_at):
                    yield feedback(progress)
                child = next((k for k in getattr(task, 'gallery_keys', []) if k), None)
                if child:
                    yield feedback(gr.update(), (child, *display_history(child)))
                return

            steps = flux_jobs.SPEED_STEPS[speed] if model == flux_jobs.FLUX else task.edit_steps
            status = GenerationStatus(task, memory.get_torch_device(), model, started_at=started_at, mode=speed, steps=steps)
            status.percent = 5
            status.sample()
            yield feedback(report(status.percent, status.caption()))
            worker.async_tasks.append(task)
            child, error = None, 'Редактирование не завершилось'
            for flag, value in history_task_events(task, refresh=True):
                if flag == 'preview':
                    step_percent, title, _ = value
                    status.update_progress(max(status.percent, min(100, step_percent)), title)
                elif flag == 'progress':
                    status.update_progress(max(status.percent, round(10 + min(value / steps, 1) * 85)), 'Редактирование')
                    status.update_steps(value, steps)
                elif flag == 'error':
                    error = value
                elif flag == 'finish':
                    child = value[0] if value else None

                if flag in ('preview', 'progress', 'tick'):
                    if time.monotonic() - status.last_sample >= 1:
                        status.sample()
                    yield feedback(report(status.percent, status.caption()))

            if not child:
                yield feedback(report(status.percent, status.render(error), finished=True))
                return
            summary = status.render('Готово')
            if not args_manager.args.disable_image_log:
                try:
                    metrics = dict(model=model, status='Завершено', seconds=status.elapsed, batch_count=1,
                                   peak_vram_bytes=status.vram.peak if status.vram.total else None,
                                   total_vram_bytes=status.vram.total or None)
                    image_log.record(modules.config.path_outputs, child, metrics, dict(prompts, effective=prompts['submitted'].strip()))
                except (OSError, ValueError) as error:
                    gr.Warning(f'Не удалось обновить журнал кадра: {error}')
            frame = (child, *display_history(child))
            details = result_details(frame[1], modules.config.path_outputs)
            yield feedback(report(100, f'{summary} · {details}', finished=True), frame)

        edit_ctrls = [editor_performance if component is performance_selection else component for component in ctrls]
        edit_auto_translate.input(lambda enabled: enabled, edit_auto_translate, auto_translate,
                                  queue=False, show_progress=False)
        edit_auto_translate.input(None, inputs=edit_auto_translate, queue=False,
                                  _js=ui_preferences.save_value('auto_translate'))
        auto_translate.change(lambda enabled: enabled, auto_translate, edit_auto_translate,
                              queue=False, show_progress=False)
        def generation_available(engine):
            return engine in create_names and model_states([engine])[engine]['enabled']

        def create_language_controls(text, automatic, engine, running):
            if cpu_mode:
                return gr.update(interactive=False), gr.update(value=CPU_WORKSPACE_HINT, visible=True)
            button, hint = prompt_language_controls(text, automatic)
            if not generation_available(engine):
                message = 'Выберите доступную модель в режиме «Эксперт».'
                if model_downloads.automatic_disabled():
                    message += ' ' + model_downloads.MISSING
                return gr.update(interactive=False), gr.update(value=message, visible=True)
            if running:
                return gr.update(interactive=False), hint
            return button, hint

        for trigger in (prompt.change, auto_translate.change, generator_choice.change, picker_config.change):
            trigger(create_language_controls, [prompt, auto_translate, generator_choice, state_is_generating],
                    [generate_button, prompt_hint],
                    queue=False, show_progress=False)

        edit_mask_frame = gr.State(None)

        def edit_language_controls(key, text, automatic, model, running, mask_frame, brush_engine):
            if cpu_mode:
                return gr.update(interactive=False), gr.update(value=CPU_WORKSPACE_HINT, visible=True)
            button, hint = prompt_language_controls(text, automatic)
            if running:
                return gr.update(interactive=False), hint
            try:
                select_editor_model(model, brush_engine if key and key == mask_frame else None)
            except gr.Error as error:
                return gr.update(interactive=False), gr.update(value=error.message, visible=True)
            if button['interactive']:
                try:
                    editor_source(key)
                except (OSError, ValueError):
                    return gr.update(interactive=False), hint
            return button, hint

        edit_language_inputs = [history_choice, edit_prompt, auto_translate, editor_model, edit_running, edit_mask_frame, inpaint_engine]
        for trigger in (edit_prompt.input, auto_translate.change, history_choice.change, editor_model.change,
                        picker_config.change, inpaint_engine.change):
            trigger(edit_language_controls, edit_language_inputs, [edit_submit, edit_prompt_hint],
                    queue=False, show_progress=False)

        def sketch_controls(sketch, key, text, automatic, model, running, brush_engine):
            mask = sketch.get('mask') if isinstance(sketch, dict) else None
            mask_frame = key if mask is not None and mask.any() else None
            return mask_frame, *edit_language_controls(key, text, automatic, model, running, mask_frame, brush_engine)

        # Gradio emits change on programmatic redraws too. Only a brush edit
        # or a clear should send the image and mask back to the server.
        for event in (edit_mask.edit, edit_mask.clear):
            event(sketch_controls, [edit_mask, *edit_language_inputs[:5], inpaint_engine],
                  [edit_mask_frame, edit_submit, edit_prompt_hint], queue=False, show_progress=False)

        def unlock_editor(key, text, automatic, model, mask_frame, brush_engine):
            button, hint = edit_language_controls(key, text, automatic, model, False, mask_frame, brush_engine)
            return gr.update(interactive=True), button, hint, False

        for submit in (edit_submit.click, edit_prompt.submit):
            submit(edit_selected, [history_choice, edit_prompt, auto_translate, edit_prompt_history, edit_mask,
                                   editor_model, editor_performance, seed_random] + download_sources + edit_ctrls,
                   [edit_progress, edit_prompt, edit_submit, edit_prompt_history, edit_running, history_choice, gallery, gallery_keys],
                   show_progress=False).then(unlock_editor, [*edit_language_inputs[:4], edit_mask_frame, inpaint_engine],
                                             [edit_prompt, edit_submit, edit_prompt_hint, edit_running],
                                             queue=False, show_progress=False)

        def parse_meta(raw_prompt_txt, is_generating):
            loaded_json = None
            if is_json(raw_prompt_txt):
                loaded_json = json.loads(raw_prompt_txt)

            if loaded_json is None:
                if is_generating:
                    return gr.update(), gr.update(), gr.update()
                else:
                    return gr.update(), gr.update(visible=True), gr.update(visible=False)

            return json.dumps(loaded_json), gr.update(visible=False), gr.update(visible=True)

        prompt.input(parse_meta, inputs=[prompt, state_is_generating], outputs=[prompt, generate_button, load_parameter_button], queue=False, show_progress=False)

        load_parameter_button.click(load_project_parameters, inputs=[prompt, state_is_generating], outputs=load_data_outputs, queue=False, show_progress=False)

        def start_generation(engine, random_seed, automatic, previous, directory, release, official, *values):
            values = list(values)
            sources = (directory, release, official)
            stage = 'Подготовка генерации'
            try:
                require_model(engine)
                if values[ctrls.index(performance_selection)] not in generation_modes(engine):
                    raise gr.Error(f'Для выбранной скорости нужны дополнительные файлы. {model_downloads.MISSING}')
                prompt_index = ctrls.index(prompt)
                stage = 'Подготовка запроса'
                prompts = prepare_prompt(values[prompt_index], automatic, previous, sources)
                values[prompt_index] = prompts['submitted']
                if engine in flux_jobs.PACKAGES:
                    stage = 'Подготовка файлов модели'
                    print(f'{engine} · {stage}', flush=True)
                    packages = flux_jobs.required_packages(engine)
                    if engine == flux_jobs.QWEN and values[ctrls.index(performance_selection)] == 'Speed':
                        packages.append('qwen2512-lightning')
                    ensure_models(packages, sources)
                stage = 'Подготовка генерации'
                seed_index = ctrls.index(image_seed)
                values[seed_index] = refresh_seed(random_seed, values[seed_index])
                task = get_task(engine, *values)
            except Exception as error:
                cancelled = isinstance(error.__cause__, model_downloads.Cancelled)
                message = error.message if isinstance(error, gr.Error) else f'{type(error).__name__}: {error}'
                outcome = 'Остановлено' if cancelled else 'Ошибка'
                caption = f'{engine} · {stage} · {outcome}: {message}'
                print(caption, file=sys.stderr, flush=True)
                if not cancelled and (error.__cause__ is not None or not isinstance(error, gr.Error)):
                    traceback.print_exc()
                return (None, *(gr.update() for _ in range(7)), False,
                        operation_progress(0, caption, finished=True, error=not cancelled))
            task.prompt_history = prompts
            return (task, prompts['submitted'], prompts, values[seed_index], gr.update(visible=True, interactive=True),
                    gr.update(visible=True, interactive=True), gr.update(visible=False), [], True,
                    operation_progress(0, 'В очереди'))

        def ready_generate_button(text, automatic, engine):
            button, _ = create_language_controls(text, automatic, engine, running=False)
            return {**button, 'visible': not is_json(text)}

        generate_button.click(start_generation, [generator_choice, seed_random, auto_translate, create_prompt_history] + download_sources + ctrls,
                              [currentTask, prompt, create_prompt_history, image_seed, stop_button, skip_button, generate_button, gallery,
                               state_is_generating, progress_html], queue=False, show_progress=False) \
            .success(fn=generate_clicked, inputs=currentTask, outputs=[progress_html, progress_window, progress_gallery, gallery],
                  show_progress=False) \
            .then(lambda text, automatic, engine: (ready_generate_button(text, automatic, engine),
                                           gr.update(visible=False), gr.update(visible=False), False),
                  inputs=[prompt, auto_translate, generator_choice],
                  outputs=[generate_button, stop_button, skip_button, state_is_generating],
                  queue=False, show_progress=False) \
            .then(fn=generated_selection, inputs=[currentTask, history_choice], outputs=[gallery_keys, history_choice]) \
            .then(fn=lambda: None, _js='playNotification').then(fn=lambda: None, _js='refresh_grid_delayed')

        reset_button.click(lambda text, automatic, engine: [worker.AsyncTask(args=[]), False,
                                                            ready_generate_button(text, automatic, engine)] +
                                   [gr.update(visible=False)] * 6 +
                                   [gr.update(visible=True, value=[])],
                           inputs=[prompt, auto_translate, generator_choice], outputs=[currentTask, state_is_generating, generate_button,
                                    reset_button, stop_button, skip_button,
                                    progress_html, progress_window, progress_gallery, gallery],
                           queue=False)

        for notification_file in ['notification.ogg', 'notification.mp3']:
            if os.path.exists(notification_file):
                gr.Audio(interactive=False, value=notification_file, elem_id='audio_notification', visible=False)
                break

    def available_preferences(prefs):
        generators = [name for name, state in model_states(create_names).items() if state['enabled']]
        editors = [name for name, state in editor_profiles().items() if state['enabled']]
        engine = prefs.get('generator') if prefs.get('generator') in generators else default_engine
        return dict(generator=generators, styles=style_sorter.all_styles,
                    editor_model=editors, removal_model=[name for name, state in removal_profiles().items() if state['enabled']],
                    upscale=available_upscales(),
                    speed=generation_modes(engine), editor_speed=editor_modes(prefs.get('editor_model', history_edits.AUTO_MODEL)))

    preferences = dict(advanced=advanced_checkbox, generator=generator_choice, auto_translate=auto_translate,
                       removal_diameter=removal_diameter, edit_diameter=edit_diameter,
                       editor_model=editor_model, removal_model=removal_model, removal_radius=removal_radius,
                       speed=performance_selection, editor_speed=editor_performance, ratio=aspect_ratios_selection,
                       scale=resolution_scale, styles=style_selections,
                       previews=show_style_previews, count=image_number, format=output_format,
                       random=seed_random, seed=image_seed, upscale=upscale_model,
                       refiner=refiner_model,
                       refiner_switch=refiner_switch, guidance=guidance_scale, sharpness=sharpness,
                       developer=dev_mode, sampler=sampler_name, scheduler=scheduler_name, vae=vae_name,
                       clip_skip=clip_skip, grid=generate_image_grid,
                       download_folder=download_folder, download_release=download_release, download_official=download_official)
    for index in range(0, len(lora_ctrls), 3):
        for field, component in zip(('enabled', 'model', 'weight'), lora_ctrls[index:index + 3]):
            preferences[f'lora.{index // 3}.{field}'] = component
    upscale_aliases = {label: history_upscale.WORKSPACE_LABELS[mode]
                       for label, mode in history_upscale.LEGACY_MODE_BY_OPTION.items() if label != mode}
    upscale_aliases.update(history_upscale.WORKSPACE_LABELS)
    ui_preferences.bind(shared.gradio_root, preferences, available_preferences, aliases={'upscale': upscale_aliases})
    shared.gradio_root.load(None, _js=ui_theme.setup(cuda=operation_device.type == 'cuda'), queue=False)
    shared.gradio_root.load(None, _js=ui_text.gradio_setup(colab=colab), queue=False)
    shared.gradio_root.load(None, _js=ui_text.CONNECTION_NOTICE_SETUP, queue=False)

    shared.gradio_root.load(None, queue=False, _js="""() => {
        const footer = gradioApp().querySelector('footer');
        if (!footer || footer.querySelector('#project-branding')) return;
        const attribution = footer.querySelector('.built-with');
        const label = [...(attribution?.childNodes || [])].find(node =>
            node.nodeType === Node.TEXT_NODE && node.textContent.trim());
        if (label) label.textContent = label.textContent.replace(/^(\\s*)с/, '$1С');
        footer.insertAdjacentHTML('afterbegin',
            '<span id="project-branding"><strong>' + NOVA_TITLE + '</strong> · ' +
            '<a href="https://github.com/lllyasviel/Fooocus" target="_blank" rel="noopener noreferrer">' +
            'Независимый форк Fooocus</a></span>' +
            '<span id="project-developer">Разработчик: ' +
            '<a href="https://barilo.ru" target="_blank" rel="noopener noreferrer">Барило И.И.</a></span>');
    }""".replace('NOVA_TITLE', json.dumps(ui_text.APP_TITLE, ensure_ascii=False)))

def dump_default_english_config():
    from modules.localization import dump_english_config
    dump_english_config(grh.all_components)


# dump_default_english_config()

windows_asyncio.fix_proactor_connection_reset()
colab_ready = os.environ.get('NOVA_COLAB_READY_FILE') if colab else None
shared.gradio_root.launch(
    inbrowser=args_manager.args.in_browser,
    prevent_thread_lock=desktop_marker is not None or bool(colab_ready),
    favicon_path=str(Path(__file__).with_name('assets') / 'nova-icon.svg'),
    server_name=args_manager.args.listen,
    server_port=None if colab_ready else args_manager.args.port,
    share=args_manager.args.share,
    auth=check_auth if (args_manager.args.share or args_manager.args.listen) and auth_enabled else None,
    allowed_paths=[modules.config.path_outputs],
    blocked_paths=[constants.AUTH_FILENAME]
)
if desktop_marker is not None:
    desktop_session.mark_ready(title)
elif colab_ready:
    diagnostics.save_json(Path(colab_ready), {'pid': os.getpid(), 'port': shared.gradio_root.server_port})
if desktop_marker is not None or colab_ready:
    shared.gradio_root.block_thread()
