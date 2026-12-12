"""Import a browser-selected image as a shared Fooocus history frame."""
import base64
from datetime import datetime
from io import BytesIO
import os
from pathlib import Path
import tempfile
from uuid import uuid4

from PIL import Image, ImageOps

import output_history


def picker(*, allow_drop):
    control = '''<label class="frame-picker">Открыть изображение
<input type="file" accept="image/png,image/jpeg,image/webp"></label>'''
    if allow_drop:
        control += ' <span class="frame-drop-hint">или перетащите его сюда</span>'
    return control


CSS = """
.frame-picker { position: relative; cursor: pointer; font-weight: 600; margin-right: .4em }
.frame-picker input { position: absolute; inset: 0; width: 100%; opacity: 0; cursor: pointer }
.frame-picker:focus-within { outline: 2px solid currentColor }
#import-current-frame { display: none }
"""

SETUP = """() => {
    let request = 0;
    function open(file, temporary) {
        if (!file) return;
        const current = ++request;
        const reader = new FileReader();
        reader.onload = () => {
            if (request !== current) return;
            const trigger = document.querySelector('#import-current-frame');
            trigger.frameData = [reader.result, temporary];
            trigger.click();
        };
        reader.readAsDataURL(file);
    }
    for (const id of ['edit-workspace', 'remove-workspace', 'upscale-workspace']) {
        const panel = document.getElementById(id);
        const temporary = id === 'remove-workspace';
        panel.addEventListener('change', event => {
            if (!event.target.matches('.frame-picker input')) return;
            open(event.target.files[0], temporary);
            event.target.value = '';
        });
        if (!panel.querySelector('.frame-drop-hint')) continue;
        for (const type of ['dragover', 'drop']) {
            panel.addEventListener(type, event => {
                if (!event.dataTransfer.types.includes('Files')) return;
                event.preventDefault();
                event.stopPropagation();
                if (type === 'drop') open(event.dataTransfer.files[0], temporary);
            }, true);
        }
    }
}"""

READ = """() => {
    const trigger = document.querySelector('#import-current-frame');
    const data = trigger.frameData;
    delete trigger.frameData;
    return data ?? [null, false];
}"""


def save(root, data, *, temporary=False):
    root = Path(root)
    if not isinstance(data, str) or ',' not in data:
        raise ValueError('Выберите файл PNG, JPEG или WebP.')
    content = base64.b64decode(data.split(',', 1)[1], validate=True)
    with Image.open(BytesIO(content), formats=['PNG', 'JPEG', 'WEBP']) as source:
        oriented = ImageOps.exif_transpose(source)
        image = oriented.convert('RGBA' if oriented.has_transparency_data else 'RGB')
        if temporary:
            return output_history.save_working_frame(image, None)
        now = datetime.now()
        folder = root / now.strftime('%Y-%m-%d')
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f'{now:%Y-%m-%d_%H-%M-%S}_{uuid4().hex}.png'
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as handle:
            staging = Path(handle.name)
        try:
            image.save(staging, format='PNG')
            os.replace(staging, target)
        finally:
            staging.unlink(missing_ok=True)
    return target.relative_to(root).as_posix()
