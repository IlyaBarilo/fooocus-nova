"""Theme picker and the Nova palette for the classic workspace."""

import json
from pathlib import Path
from urllib.parse import quote

from ui_preferences import READ, WRITE


CPU_ICON = '''<rect x="5.5" y="5.5" width="13" height="13" rx="2.3"/>
<rect x="9" y="9" width="6" height="6" rx=".8"/>
<path d="M9 3v2.5m6-2.5v2.5M9 18.5V21m6-2.5V21M3 9h2.5M3 15h2.5m13-6H21m-2.5 6H21"/>'''

GPU_ICON = '''<path d="M3 5.5v13M3 7h17a1.8 1.8 0 0 1 1.8 1.8v6.4A1.8 1.8 0 0 1 20 17H3m3.3 0v2.2h4V17m4.1-7h4m-4 4h4"/>
<circle cx="9.3" cy="12" r="2.7"/>
<path d="M8.2 11.4a1.1 1.1 0 0 1 1.5-.5"/>'''

DEVICE_BADGE = '''<span id="fooocus-launch-device" data-device="{device}"
    title="Устройство запуска Fooocus Nova: {label} ({short})">
    <svg aria-hidden="true" focusable="false" viewBox="0 0 24 24" fill="none" stroke="currentColor"
         stroke-width="1.55" stroke-linecap="round" stroke-linejoin="round">{icon}</svg>
    <span class="launch-device-name">{label}</span><span class="launch-device-short">{short}</span>
</span>'''

PICKER = '''<div id="fooocus-toolbar">
DEVICE_BADGE
<div id="fooocus-mode-picker" role="group" aria-label="Режим интерфейса">
    <button type="button" value="simple" aria-pressed="false">Просто</button>
    <button type="button" value="expert" aria-pressed="false" title="Показать настройки Advanced">Эксперт</button>
</div>
<label id="fooocus-theme-picker">
    <svg class="nova-mark" aria-hidden="true" focusable="false" viewBox="0 0 32 32" width="21" height="21">
        <circle class="nova-wave" cx="16" cy="16" r="9.5" fill="none" stroke="currentColor" stroke-width="1"/>
        <ellipse cx="16" cy="16" rx="13" ry="6" transform="rotate(-34 16 16)"
                 fill="none" stroke="currentColor" stroke-width="1.25" opacity=".7"/>
        <path d="M16 5.5 18.3 13.7 26.5 16 18.3 18.3 16 26.5 13.7 18.3 5.5 16 13.7 13.7Z" fill="currentColor"/>
        <circle cx="25.5" cy="7" r="1.3" fill="currentColor"/>
        <circle cx="7" cy="24.7" r=".85" fill="currentColor"/>
    </svg>
    <span>Тема</span>
    <select aria-label="Тема оформления">
        <option value="fooocus">Fooocus</option>
        <option value="nova" selected>Nova</option>
    </select>
</label></div>'''


def setup(*, cuda):
    label, short, icon = ('Видеокарта', 'GPU', GPU_ICON) if cuda else ('Процессор', 'CPU', CPU_ICON)
    badge = DEVICE_BADGE.format(device=short.lower(), label=label, short=short, icon=icon)
    picker = PICKER.replace('DEVICE_BADGE', badge)
    return '''() => {
        const nav = document.querySelector('#workspace-tabs > .tab-nav');
        const advanced = document.querySelector('#show-workspace-advanced input');
        if (!nav || !advanced || nav.querySelector('#fooocus-toolbar')) return;
        const read = READ_PREFS;
        const write = WRITE_PREFS;
        const root = document.documentElement;
        const rootWasDark = root.classList.contains('dark');
        nav.insertAdjacentHTML('beforeend', THEME_PICKER);
        const select = nav.querySelector('#fooocus-theme-picker select');
        const buttons = nav.querySelectorAll('#fooocus-mode-picker button');
        const prefs = read();

        function markMode(expert) {
            for (const button of buttons) {
                button.setAttribute('aria-pressed', String(expert === (button.value === 'expert')));
            }
        }
        markMode(typeof prefs.advanced === 'boolean' ? prefs.advanced : advanced.checked);
        advanced.addEventListener('change', () => markMode(advanced.checked));
        for (const button of buttons) {
            button.addEventListener('click', () => {
                const expert = button.value === 'expert';
                if (expert !== advanced.checked) advanced.click();
                markMode(expert);
            });
        }

        function apply(value) {
            const nova = value !== 'fooocus';
            select.value = nova ? 'nova' : 'fooocus';
            root.toggleAttribute('data-nova-theme', nova);
            root.classList.toggle('dark', nova || rootWasDark);
        }

        apply(prefs.theme);
        select.addEventListener('change', () => {
            apply(select.value);
            write('theme', select.value);
        });
    }'''.replace('READ_PREFS', READ).replace('WRITE_PREFS', WRITE).replace('THEME_PICKER', json.dumps(picker))


def vector_background(filename):
    source = (Path(__file__).with_name('assets') / filename).read_text(encoding='utf-8')
    return f'url("data:image/svg+xml,{quote(source, safe="")}")'


CSS = f'''
html[data-nova-theme] {{
    --nova-sky: {vector_background('nova-sky.svg')};
    --nova-supernova: {vector_background('nova-supernova.svg')};
    --nova-tab-stars: {vector_background('nova-tab-stars.svg')};
    --nova-empty-frame: {vector_background('nova-empty-frame.svg')};
}}
''' + '''
:is(#show-workspace-advanced, .form:has(> #show-workspace-advanced)) { display: none }
#workspace-tabs > .tab-nav:has(> #fooocus-toolbar) { flex-wrap: wrap }
#fooocus-toolbar {
    display: flex;
    flex: none;
    align-items: center;
    gap: 12px;
    margin: 3px 6px 3px auto;
}
#fooocus-launch-device {
    display: inline-flex;
    flex: none;
    align-items: center;
    gap: 6px;
    padding: 3px 8px;
    border: 1px solid;
    border-radius: 6px;
    font-size: 12px;
    font-weight: 600;
    line-height: 18px;
    white-space: nowrap;
}
#fooocus-launch-device svg {
    width: 17px;
    height: 17px;
    flex: none;
    color: var(--launch-device-icon);
}
#fooocus-launch-device .launch-device-short { display: none }
#fooocus-launch-device[data-device="cpu"] {
    background: #edf0f5;
    border-color: #c1cad8;
    color: #34435a;
    --launch-device-icon: #44546f;
}
#fooocus-launch-device[data-device="gpu"] {
    background: #e0f6f0;
    border-color: #8bbcaf;
    color: #105e51;
    --launch-device-icon: #167063;
}
.dark #fooocus-launch-device[data-device="cpu"] {
    background: #242d40;
    border-color: #4b5872;
    color: #e3eaf6;
    --launch-device-icon: #ccd5e5;
}
.dark #fooocus-launch-device[data-device="gpu"] {
    background: #123836;
    border-color: #367e75;
    color: #b9f4e7;
    --launch-device-icon: #8be5d2;
}
#fooocus-mode-picker {
    display: flex;
    border: 1px solid var(--border-color-primary);
    border-radius: 6px;
    padding: 2px;
    background: var(--input-background-fill);
}
#fooocus-mode-picker button {
    padding: 3px 9px;
    border-radius: 4px;
    color: var(--body-text-color-subdued);
    font-size: 13px;
    line-height: 18px;
    cursor: pointer;
}
#fooocus-mode-picker button:hover { background: var(--input-background-fill-hover); color: var(--body-text-color) }
#fooocus-mode-picker button[aria-pressed="true"] {
    background: var(--button-secondary-background-fill);
    color: var(--body-text-color);
    font-weight: 600;
}
#fooocus-mode-picker button:focus-visible { outline: 2px solid var(--color-accent); outline-offset: -2px }
#fooocus-theme-picker {
    display: flex;
    flex: none;
    align-items: center;
    align-self: center;
    gap: 7px;
    color: var(--body-text-color-subdued);
    font-size: 13px;
    white-space: nowrap;
}
#fooocus-theme-picker select {
    appearance: auto;
    min-width: 82px;
    min-height: 28px;
    padding: 2px 6px;
    border: 1px solid var(--border-color-primary);
    border-radius: 6px;
    background: var(--input-background-fill);
    color: var(--body-text-color);
    font: inherit;
    cursor: pointer;
}
#fooocus-theme-picker select:focus-visible {
    outline: 2px solid var(--color-accent);
    outline-offset: 2px;
}
#fooocus-theme-picker .nova-mark { display: none }

.gradio-container {
    --disabled-button-fill: #e9ebee;
    --disabled-button-border: #d3d6dc;
    --disabled-button-text: #616873;
}
.dark .gradio-container {
    --disabled-button-fill: #292d35;
    --disabled-button-border: #434954;
    --disabled-button-text: #a3a9b5;
}
.gradio-container :is(button, a):is(.primary, .secondary, .stop, .model-download-cancel):is(:disabled, [aria-disabled="true"]) {
    background: var(--disabled-button-fill);
    border-color: var(--disabled-button-border);
    color: var(--disabled-button-text);
    box-shadow: none;
    opacity: 1;
    filter: none;
    cursor: not-allowed;
}

html[data-nova-theme], html[data-nova-theme] body {
    color-scheme: dark;
    --body-background-fill: #0a0e1c;
    --body-text-color: #ecf1ff;
    --body-text-color-subdued: #b1bed9;
    --background-fill-primary: #131a2d;
    --background-fill-secondary: #1b2540;
    --block-background-fill: #141c30;
    --panel-background-fill: #151d32;
    --border-color-primary: #33415f;
    --border-color-accent: #ac9cff;
    --border-color-accent-subdued: #6558a0;
    --block-info-text-color: #a7b5d3;
    --block-label-background-fill: #1a2540;
    --block-label-text-color: #dae4fa;
    --input-background-fill: #10182b;
    --input-background-fill-hover: #162039;
    --input-border-color: #374765;
    --input-placeholder-color: #91a1c0;
    --color-accent: #ad9dff;
    --color-accent-soft: #2e2852;
    --slider-color: #ad9dff;
    --link-text-color: #a9bbff;
    --link-text-color-hover: #c4cfff;
    --link-text-color-visited: #c2b1ff;
    --button-primary-background-fill: linear-gradient(108deg, #4a43a4, #5f45b7);
    --button-primary-background-fill-hover: linear-gradient(108deg, #5950b9, #7055cb);
    --button-primary-border-color: #8979e4;
    --button-primary-border-color-hover: #aa99ff;
    --button-primary-text-color: #fff;
    --button-primary-text-color-hover: #fff;
    --button-secondary-background-fill: #222c46;
    --button-secondary-background-fill-hover: #2f3c5a;
    --button-secondary-border-color: #394866;
    --button-secondary-border-color-hover: #526389;
    --button-secondary-text-color: #e7edff;
    --checkbox-background-fill-selected: #8071db;
    --checkbox-background-fill-selected-hover: #9687ec;
    --checkbox-border-color-selected: #a193f2;
    --checkbox-label-background-fill-selected: #2a2850;
}
html[data-nova-theme] body {
    background-image: var(--nova-sky) !important;
    background-position: center;
    background-repeat: no-repeat;
    background-size: cover;
    background-attachment: fixed;
}

html[data-nova-theme] #workspace-tabs > .tab-nav {
    --nova-tab-flare-size: 155px auto;
    background: var(--nova-supernova) right 130px center / var(--nova-tab-flare-size) no-repeat,
                var(--nova-tab-stars) left top / 310px 44px repeat,
                var(--nova-sky) right 14% / max(560px, 85%) auto no-repeat,
                linear-gradient(100deg, #131b30 25%, #172443 72%, #2b2049);
    border-radius: 7px 7px 0 0;
}
html[data-nova-theme] #workspace-tabs > .tab-nav > button { background-color: transparent }
html[data-nova-theme] #workspace-tabs > .tab-nav > button.selected {
    background: rgb(34 44 73 / .62);
    border-color: #53628b;
    color: #f0f3ff;
}
html[data-nova-theme] #final_gallery { --nova-empty-caption: 'Здесь появится результат' }
html[data-nova-theme] :is(#creation-preview, #generation-gallery) { --nova-empty-caption: 'Подготовка предпросмотра' }
html[data-nova-theme] #history-preview { --nova-empty-caption: 'Кадр не выбран' }
html[data-nova-theme] :is(#final_gallery, #creation-preview, #generation-gallery, #edit_preview, #removal-image,
                           #upscale-preview, #history-preview).block:not(:has(img, canvas, video)) {
    position: relative;
    background: var(--block-background-fill);
}
html[data-nova-theme] :is(#final_gallery, #creation-preview, #generation-gallery, #edit_preview, #removal-image,
                           #upscale-preview, #history-preview).block:not(:has(img, canvas, video))::after {
    content: var(--nova-empty-caption, 'Нет изображения');
    position: absolute;
    inset: 0;
    display: grid;
    place-content: center;
    padding: 48px 12px 0;
    pointer-events: none;
    background: var(--nova-empty-frame) center calc(50% - 13px) / 42px 36px no-repeat;
    color: var(--body-text-color-subdued);
    font-size: 13px;
    text-align: center;
}
html[data-nova-theme] :is(#final_gallery, #creation-preview, #generation-gallery, #edit_preview, #removal-image,
                           #upscale-preview, #history-preview).block:not(:has(img, canvas, video)) svg { opacity: 0 }
html[data-nova-theme] :is(#workspace-tabs .tab-nav > button, #fooocus-theme-picker select,
                           .gradio-container button:is(.primary, .secondary, .stop)) {
    transition: background-color .18s ease, box-shadow .18s ease, border-color .18s ease, color .18s ease;
}
@media (hover: hover) {
    html[data-nova-theme] #workspace-tabs .tab-nav > button:not(:disabled):hover {
        background-color: rgb(38 51 84 / .75);
        box-shadow: inset 0 1px 0 #9c92e9;
        color: #f0f3ff;
    }
    html[data-nova-theme] .gradio-container button:is(.primary, .secondary, .stop):not(:disabled):hover {
        border-color: #ad9dff;
        box-shadow: 0 0 0 1px #ad9dff75, 0 2px 12px #7661ce2a;
    }
    html[data-nova-theme] #fooocus-theme-picker select:hover { border-color: #ad9dff }
}
html[data-nova-theme] :is(#workspace-tabs .tab-nav > button,
                           .gradio-container button:is(.primary, .secondary, .stop)):focus-visible {
    outline: 2px solid var(--color-accent);
    outline-offset: -2px;
}
html[data-nova-theme] :is(.model-inventory, .history-details) :is(th, td) { border-color: var(--border-color-primary) }
html[data-nova-theme] :is(input[type="checkbox"], input[type="radio"], progress) { accent-color: var(--color-accent) }
html[data-nova-theme] #fooocus-theme-picker .nova-mark {
    display: block;
    color: #c9b8ff;
}
html[data-nova-theme] .nova-wave {
    transform-box: fill-box;
    transform-origin: center;
    animation: nova-pulse 5s ease-out infinite;
}
@keyframes nova-pulse {
    0% { opacity: .8; transform: scale(.7) }
    50%, 100% { opacity: 0; transform: scale(1.42) }
}
@media (max-width: 700px) {
    html[data-nova-theme] #workspace-tabs > .tab-nav { --nova-tab-flare-size: 0 0 }
    #workspace-tabs > .tab-nav > button { padding-inline: 8px }
    #fooocus-toolbar { flex-basis: calc(100% - 12px); justify-content: flex-end; gap: 8px }
    #fooocus-launch-device .launch-device-name { display: none }
    #fooocus-launch-device .launch-device-short { display: inline }
    #fooocus-theme-picker { gap: 5px }
    #fooocus-theme-picker > span { display: none }
    #fooocus-theme-picker select { min-width: 74px }
}
@media (prefers-reduced-motion: reduce) {
    html[data-nova-theme] .nova-wave { animation: none }
    html[data-nova-theme] :is(#workspace-tabs .tab-nav > button, #fooocus-theme-picker select,
                               .gradio-container button:is(.primary, .secondary, .stop)) { transition: none }
}
'''
