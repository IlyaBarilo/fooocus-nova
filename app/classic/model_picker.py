"""Model eligibility for the interactive Windows profiles (nominal GiB)."""
import flux_jobs

EDIT_QWEN = "Qwen-Image-Edit-2511"
MINIMUM = {flux_jobs.FLUX: 8, flux_jobs.ZIMAGE: 8, flux_jobs.ZIMAGE_BASE: 16, flux_jobs.QWEN: 8,
           EDIT_QWEN: 8, flux_jobs.SDXL: 4, **flux_jobs.COMFY_VRAM}
GENERATOR_RANKING = {
    flux_jobs.QWEN: 'Плакаты и надписи',
    flux_jobs.ZIMAGE: 'Портреты и предметные фото',
    flux_jobs.FLUX: 'Быстрые варианты и правка',
    flux_jobs.SDXL: 'Стили Fooocus и LoRA',
}


def sdxl_minimum(capability):
    # The original Fooocus profile for pre-RTX NVIDIA cards starts at 8 GiB.
    return 8 if capability is not None and capability < (7, 5) else MINIMUM[flux_jobs.SDXL]


def fits_vram(mib, minimum):
    # CUDA may report a few reserved MiB below the nominal board capacity.
    return mib + 32 >= minimum * 1024


def vram_label(minimum):
    return f'GPU (CUDA) · {minimum} ГБ VRAM' if minimum else 'CPU'


def vram_hint(mib, minimum):
    if not minimum:
        return 'Обработка выполняется на CPU.'
    detected = f'Обнаружено {mib / 1024:.1f} ГБ CUDA.' if mib else 'CUDA недоступна.'
    return f'Нужен GPU с CUDA и {minimum} ГБ VRAM. {detected}'


def options(names, mib, installed, downloadable=(), *, minimums=MINIMUM):
    result = {}
    for name in names:
        minimum = minimums[name]
        fits = fits_vram(mib, minimum)
        hint = vram_hint(mib, minimum)
        ready = installed(name)
        if not ready:
            hint += (' Файлы загрузятся при первом запуске.' if name in downloadable
                     else ' Подключите локальные файлы модели.')
        result[name] = {'enabled': fits and (ready or name in downloadable), 'ready': ready, 'hint': hint,
                        'vram': vram_label(minimum)}
    return result


def first_available(items, *, preferred=None):
    enabled = [name for name, state in items.items() if state['enabled']]
    if preferred in enabled:
        return preferred
    return next((name for name in enabled if items[name].get('ready', True)), enabled[0] if enabled else None)


def browser_setup():
    # Gradio 3 supports disabling the whole Radio, but not individual options.
    return """(serialized) => {
        const {radios: groups} = JSON.parse(serialized);
        function apply() {
            for (const [id, options] of Object.entries(groups)) {
                for (const input of document.querySelectorAll('#' + id + ' input[type=radio]')) {
                    const item = options[input.value];
                    if (!item) continue;
                    input.disabled = !item.enabled;
                    const label = input.closest('label');
                    const hint = item.rank ? `${item.hint} ${item.rank} место. ${item.purpose}.` : item.hint;
                    label.title = hint;
                    label.classList.toggle('model-unavailable', !item.enabled && !item.setup);
                    if (item.setup) {
                        label.classList.add('sdxl-install');
                        label.tabIndex = 0;
                        label.setAttribute('role', 'button');
                        label.setAttribute('aria-label', item.hint);
                    } else if (label.classList.contains('sdxl-install')) {
                        label.classList.remove('sdxl-install');
                        for (const attr of ['tabindex', 'role', 'aria-label']) label.removeAttribute(attr);
                    }
                    if (item.checkpoint && item.enabled && id === window.fooocusSdxlTarget) {
                        window.fooocusSdxlTarget = null;
                        input.click();
                    }
                    input.setAttribute('aria-description', hint);
                    const vram = item.rank ? `№${item.rank} · ${item.vram}` : item.vram;
                    const purpose = item.setup || item.purpose;
                    for (const [className, text] of [['model-checkpoint', item.checkpoint],
                                                     ['model-vram', vram], ['model-purpose', purpose]]) {
                        let annotation = label.querySelector('.' + className);
                        if (!text) {
                            annotation?.remove();
                            continue;
                        }
                        if (!annotation) {
                            annotation = document.createElement('small');
                            annotation.className = className;
                            annotation.setAttribute('aria-hidden', 'true');
                            label.append(annotation);
                        }
                        if (annotation.textContent !== text) annotation.textContent = text;
                    }
                }
            }
        }
        if (window.fooocusModelObserver) window.fooocusModelObserver.disconnect();
        window.fooocusModelObserver = new MutationObserver(apply);
        window.fooocusModelObserver.observe(document.body, {subtree:true, childList:true});
        apply();
    }"""
