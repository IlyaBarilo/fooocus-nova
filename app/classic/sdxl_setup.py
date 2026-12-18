"""Direct installation from the SDXL cards and the model inventory."""

from pathlib import Path

from installer import install


def checkpoint_label(checkpoint):
    if not checkpoint or checkpoint.casefold() == install.SDXL_FILE.casefold():
        return install.SDXL_NAME
    return Path(checkpoint).stem


def setup_action(state):
    if state.get('download_selection') == install.SDXL_SELECTION:
        phase = state.get('state')
        if phase == 'cancelled':
            return 'Продолжить загрузку'
        if phase == 'error':
            return 'Повторить загрузку'
    size = format(install.SDXL_DOWNLOAD['bytes'] / install.GIB, '.2f').replace('.', ',')
    return f'Скачать · {size} ГиБ'


CSS = """
#sdxl-dispatch { display: none !important }
label.sdxl-install { cursor: pointer }
label.sdxl-install input { pointer-events: none }
.model-checkpoint {
    grid-column: 2; font-size: .82rem; line-height: 1.25; font-weight: 500;
    overflow: hidden; white-space: nowrap; text-overflow: ellipsis
}
label.sdxl-install .model-purpose, #create-models label.sdxl-install .model-purpose {
    grid-column: 2; color: var(--color-accent); font-size: .8rem; font-weight: 600
}
button.sdxl-install {
    font: inherit; font-size: .9rem; font-weight: 600; border-radius: 8px;
    background: var(--button-secondary-background-fill); color: var(--button-secondary-text-color);
    border: 1px solid var(--button-secondary-border-color); padding: 9px 14px
}
button.sdxl-install:enabled:hover { cursor: pointer; border-color: var(--color-accent) }
button.sdxl-install:disabled { opacity: .5; cursor: not-allowed }
.sdxl-install:focus-visible { outline: 2px solid var(--color-accent); outline-offset: 2px }
"""

SETUP = """() => {
    const dispatch = document.getElementById('sdxl-dispatch');
    if (!dispatch || dispatch.dataset.bound) return;
    dispatch.dataset.bound = '1';
    function start(event) {
        const trigger = event.target.closest('.sdxl-install');
        const group = event.target.closest('#create-models, #edit-models');
        if (event.type === 'keydown' && (!group || !['Enter', ' '].includes(event.key) || event.repeat)) return;
        if (!trigger) {
            // A later choice in the same workspace takes priority over a pending download.
            if (group && group.id === window.fooocusSdxlTarget && event.target.closest('label')) {
                window.fooocusSdxlTarget = null;
            }
            return;
        }
        event.preventDefault();
        event.stopPropagation();
        if (trigger.disabled) return;
        window.fooocusSdxlTarget = group?.id || null;
        dispatch.click();
    }
    document.addEventListener('click', start, true);
    document.addEventListener('keydown', start, true);
}"""

SUBMIT = """(_, ...inputs) => [window.fooocusSdxlTarget || 'settings', ...inputs]"""
