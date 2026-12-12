"""Russian display labels for model modes and embedded Gradio controls."""
import json

from app.classic.release_version import read_release_version


APP_NAME = 'Fooocus Nova'
APP_VERSION = read_release_version()
APP_TITLE = f'{APP_NAME} {APP_VERSION}' if APP_VERSION is not None else APP_NAME

MODE_NAMES = {
    'Quality': 'Качество',
    'Speed': 'Скорость',
    'Extreme Speed': 'Максимальная скорость',
    'Lightning': 'Ускорение Lightning',
    'Hyper-SD': 'Ускорение Hyper-SD',
}


def mode_name(value):
    return MODE_NAMES.get(value, value)


def mode_choices(values):
    return [(mode_name(value), value) for value in values]


GRADIO_LABELS = {
    'Use via API': 'Использовать через API',
    'API documentation': 'Документация API',
    'Built with Gradio': 'Сделано с помощью Gradio',
    'built with': 'Сделано с помощью',
    'Remove Image': 'Убрать изображение',
    'Clear': 'Очистить',
    'Download': 'Скачать',
    'Copy': 'Копировать',
    'Copied': 'Скопировано',
    'Copy to clipboard': 'Копировать в буфер обмена',
    'Undo': 'Отменить последнее действие',
    'Share': 'Поделиться',
    'Edit': 'Редактировать',
    'Close': 'Закрыть',
    'Error': 'Ошибка',
    'Warning': 'Предупреждение',
    'Info': 'Сообщение',
    'Loading': 'Загрузка',
    'Uploading...': 'Загрузка…',
    'Click to Upload': 'Нажмите, чтобы открыть файл',
    'Нажмите, чтобы загрузить': 'Нажмите, чтобы открыть файл',
    'Drop Image Here': 'Перетащите изображение сюда',
    'Поместите Изображение Здесь': 'Перетащите изображение сюда',
    'Start drawing': 'Начать рисование',
    'Use brush': 'Кисть',
    'Brush radius': 'Радиус кисти',
    'Brush color': 'Цвет кисти',
    'Select brush color': 'Выбрать цвет кисти',
}

COLAB_UPLOAD_CSS = '#edit-brush .or { display: none; }'

CONNECTION_NOTICE_CSS = """
.toast-wrap > [data-nova-connection-error], #nova-connection-notice[hidden] {
    display: none !important;
}
#nova-connection-notice {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    width: 100%;
    padding: 10px 12px;
    border: 1px solid var(--error-border-color);
    border-radius: var(--radius-lg);
    background: var(--background-fill-primary);
    color: var(--body-text-color);
}
#nova-connection-notice button { flex: none; padding: 0 6px; cursor: pointer }
"""

CONNECTION_NOTICE_SETUP = """() => {
    const notices = document.querySelector('.toast-wrap');
    if (!notices || document.getElementById('nova-connection-notice')) return;
    const banner = document.createElement('div');
    banner.id = 'nova-connection-notice';
    banner.hidden = true;
    const message = document.createElement('span');
    message.setAttribute('role', 'alert');
    const close = document.createElement('button');
    close.type = 'button';
    close.textContent = '×';
    close.setAttribute('aria-label', 'Закрыть уведомление о связи');
    banner.append(message, close);
    notices.append(banner);
    let timer, dismissed = false;
    close.addEventListener('click', () => {
        dismissed = true;
        banner.hidden = true;
    });
    const show = notice => {
        if (notice.querySelector?.('.toast-text.error')?.textContent.trim() !== 'Connection errored out.') return;
        notice.setAttribute('data-nova-connection-error', '');
        if (banner.hidden && !dismissed) {
            banner.hidden = false;
            message.textContent = 'Связь с Fooocus Nova прервана.';
        }
        clearTimeout(timer);
        timer = setTimeout(() => {
            banner.hidden = true;
            message.textContent = '';
            dismissed = false;
        }, 5000);
    };
    // Gradio clears each toast when it sends another request for the same event.
    new MutationObserver(changes => {
        for (const change of changes) change.addedNodes.forEach(show);
    }).observe(notices, {childList: true});
    for (const notice of notices.children) show(notice);
}"""

_GRADIO_SETUP = """() => {
    const root = document.querySelector('.gradio-container');
    if (!root || root.russianControlsObserver) return;
    document.documentElement.lang = 'ru';
    const labels = LABELS;
    const textControls = 'button, footer, .toast-title, [role="dialog"], #edit-brush';
    const attributes = ['aria-label', 'title', 'alt'];
    const attributeControls = 'button, [role="button"], footer *, #edit-brush *, #history-preview img';
    const translate = value => {
        const key = value?.trim();
        return Object.hasOwn(labels, key) ? labels[key] : undefined;
    };
    function translateAttribute(element) {
        for (const attr of attributes) {
            const translated = translate(element.getAttribute(attr));
            if (translated) element.setAttribute(attr, translated);
        }
    }
    function translateText(node) {
        if (!node.parentElement?.closest(textControls)) return;
        const translated = translate(node.textContent);
        if (translated !== undefined) node.textContent = node.textContent.replace(node.textContent.trim(), translated);
    }
    function visit(node) {
        if (node.nodeType === Node.TEXT_NODE) {
            translateText(node);
        } else if (node.nodeType === Node.ELEMENT_NODE) {
            if (node.matches(attributeControls)) translateAttribute(node);
            node.querySelectorAll(attributeControls).forEach(translateAttribute);
            const walker = document.createTreeWalker(node, NodeFilter.SHOW_TEXT);
            while (walker.nextNode()) translateText(walker.currentNode);
        }
    }
    visit(root);
    const observer = new MutationObserver(changes => {
        for (const change of changes) {
            if (change.type === 'attributes') {
                if (change.target.matches(attributeControls)) translateAttribute(change.target);
            } else if (change.type === 'characterData') {
                translateText(change.target);
            } else {
                change.addedNodes.forEach(visit);
            }
        }
    });
    observer.observe(root, {childList: true, subtree: true, characterData: true,
                           attributes: true, attributeFilter: attributes});
    root.russianControlsObserver = observer;
}"""


def gradio_setup(*, colab):
    labels = GRADIO_LABELS
    if colab:
        labels = {**labels, 'Drop Image Here': '', 'Поместите Изображение Здесь': '',
                  'Drop File Here': '', 'Поместите Документ Здесь': ''}
    return _GRADIO_SETUP.replace('LABELS', json.dumps(labels, ensure_ascii=False))
