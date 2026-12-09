"""Browser-local preferences for the classic Gradio interface."""
import json
import math

import gradio as gr


KEY = 'ilya-fooocus.ui.v1'
READ = f"""() => {{
    try {{
        const prefs = JSON.parse(localStorage.getItem('{KEY}'));
        return prefs && typeof prefs === 'object' && !Array.isArray(prefs) ? prefs : {{}};
    }}
    catch {{ return {{}}; }}
}}"""
WRITE = f"""(name, value) => {{
    try {{
        const prefs = ({READ})();
        prefs[name] = value;
        localStorage.setItem('{KEY}', JSON.stringify(prefs));
    }} catch {{}}
}}"""


def remembered_speed(key):
    return f"(engine, current) => [engine, ({READ})()[{json.dumps(key)}] || null]"


def save_value(name, aliases=None):
    value_js = 'value'
    if aliases:
        canonical = json.dumps([[label, value] for value, label in aliases.items()])
        value_js = f'new Map({canonical}).get(value) ?? value'
    return f"(value) => {{ ({WRITE})({json.dumps(name)}, {value_js}); }}"


def bind(root, controls, allowed, *, aliases):
    def save(name, component):
        component.input(None, inputs=component, queue=False, _js=save_value(name, aliases.get(name)))

    for name, component in controls.items():
        if name == 'generator':
            component.change(None, inputs=component, queue=False, _js=save_value(name))
        else:
            save(name, component)
    def restore(raw):
        try:
            prefs = json.loads(raw)
        except (ValueError, TypeError):
            prefs = {}
        if not isinstance(prefs, dict):
            prefs = {}
        choices = allowed(prefs)
        updates = []
        for name, component in controls.items():
            if name not in prefs:
                updates.append(gr.update())
                continue
            value = prefs.get(name)
            if name in aliases and isinstance(value, str):
                value = aliases[name].get(value, value)
            if isinstance(component, gr.Checkbox):
                valid = type(value) is bool
            elif isinstance(component, gr.Slider):
                valid = (type(value) in (float, int) and component.minimum <= value <= component.maximum
                         and math.isfinite(value))
            elif isinstance(component, gr.Textbox):
                valid = isinstance(value, str)
                if valid and name == 'seed':
                    valid = value.isascii() and value.isdigit() and len(value) <= 20
            else:
                options = choices.get(name)
                if options is None:
                    options = [item[1] if isinstance(item, (list, tuple)) else item for item in component.choices]
                if isinstance(component, gr.CheckboxGroup) and isinstance(value, list):
                    value = [item for item in value if item in options]
                    valid = True
                else:
                    valid = value in options
            updates.append(gr.update(value=value) if valid else gr.update())
        return updates

    payload = gr.Textbox(visible=False)
    root.load(restore, inputs=payload, outputs=list(controls.values()), queue=False, show_progress=False,
              _js=f"() => [JSON.stringify(({READ})())]")
    root.load(None, queue=False, _js="""() => {
        const read = READ_PREFS;
        const write = WRITE_PREFS;
        const prefs = read();
        const renamedTabs = new Map([['Создание', 'Создать'], ['Редактирование', 'Редактировать'],
                                    ['Settings', 'Настройки'], ['Styles', 'Стили']]);
        for (const id of ['workspace-tabs', 'app-settings-tabs', 'creation-settings']) {
            const nav = document.querySelector('#' + id + ' .tab-nav');
            if (!nav) continue;
            const key = 'tab.' + id;
            const buttons = Array.from(nav.children);
            const label = renamedTabs.get(prefs[key]) ?? prefs[key];
            buttons.find(b => b.textContent.trim() === label)?.click();
            nav.addEventListener('click', event => {
                const button = event.target.closest('button');
                if (button?.parentElement === nav) write(key, button.textContent.trim());
            }, true);
        }
        const header = document.querySelector('#aspect_ratios_accordion > .label-wrap');
        if (header) {
            const key = 'open.aspect_ratios_accordion';
            const open = () => header.nextElementSibling.style.display !== 'none';
            if (typeof prefs[key] === 'boolean' && prefs[key] !== open()) header.click();
            header.addEventListener('click', () => requestAnimationFrame(() => write(key, open())));
        }
    }""".replace('READ_PREFS', READ).replace('WRITE_PREFS', WRITE))
