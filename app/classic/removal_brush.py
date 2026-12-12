"""Paint a source-resolution removal mask on the selected history frame."""
import base64
import traceback
from html import escape
from io import BytesIO
from threading import Thread

import numpy as np
from PIL import Image

CSS = """
#removal-viewport { position: relative; }
#removal-overlay.block { position: absolute; inset: 1px; container-type: size; padding: 0;
                         pointer-events: none; background: transparent; border: 0; overflow: hidden; }
#removal-frame { position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%);
                 width: min(100cqw, calc(100cqh * var(--frame-ratio))); aspect-ratio: var(--frame-ratio); }
#removal-frame canvas { position: absolute; inset: 0; width: 100%; height: 100%; opacity: .6;
                        cursor: crosshair; touch-action: none; pointer-events: auto }
#removal-frame .brush-ring { position: absolute; pointer-events: none; transform: translate(-50%, -50%);
                             box-sizing: border-box; border: 1px solid white; border-radius: 50%;
                             box-shadow: 0 0 0 1px black }
#remove-workspace[data-removal-busy] #removal-frame { visibility: hidden }
#apply-removal, #poll-removal { display: none }
"""


def frame(path, key):
    if path is None:
        return ''
    with Image.open(path) as source:
        ratio = source.width / source.height
    return (f'<div id="removal-frame" style="--frame-ratio:{ratio}" data-key="{escape(key, quote=True)}">'
            '<canvas aria-label="Закрасьте объект кистью"></canvas>'
            '<span class="brush-ring" aria-hidden="true" hidden></span></div>')


def sketch(path, data):
    if not isinstance(data, str) or not data.startswith('data:image/png;base64,'):
        raise ValueError('Маска недоступна.')
    with Image.open(path) as source, Image.open(BytesIO(base64.b64decode(data.split(',', 1)[1], validate=True))) as mask:
        if mask.format != 'PNG' or mask.mode != 'RGBA' or mask.size != source.size:
            raise ValueError('Размер маски не совпадает с кадром.')
        return {'image': np.asarray(source.convert('RGB')), 'mask': np.asarray(mask.getchannel('A'))}


class RemovalOperation:
    """Keep the latest result available for repeated requests from the same tab."""

    def __init__(self, request_id, updates):
        self.request_id = request_id
        self.snapshot = (False, None, None, None)
        Thread(target=self._collect, args=(updates,), daemon=True).start()

    def _collect(self, updates):
        result = progress = error = None
        try:
            for result, progress in updates:
                self.snapshot = (False, None, progress, None)
        except Exception as exc:
            traceback.print_exc()
            result = None
            error = str(exc) or 'Удаление не завершилось.'
        finally:
            self.snapshot = (True, result, progress, error)


SETUP = """() => {
    const panel = document.querySelector('#remove-workspace');
    let timer, stroke;
    panel.watchRemoval = requestId => {
        const startedAt = Date.now();
        panel.removalRequest = {id: requestId, startedAt};
        const check = () => {
            if (panel.removalRequest?.id !== requestId) return;
            const finish = panel.querySelector('#removal-progress .finished-progress[data-removal-request]');
            if (finish?.dataset.removalRequest === requestId) {
                panel.removalRequest = null;
                panel.setRemovalBusy(false);
                return;
            }
            document.getElementById('poll-removal')?.click();
            setTimeout(check, 1200);
        };
        setTimeout(check, 800);
    };
    panel.setRemovalBusy = busy => {
        panel.toggleAttribute('data-removal-busy', busy);
        for (const control of panel.querySelectorAll(
                '.workspace-controls > :not(.workspace-status, #removal-viewport), #removal-settings'))
            control.inert = busy;
    };
    panel.clearRemovalSelection = () => {
        clearTimeout(timer);
        stroke = null;
        const canvas = panel.querySelector('#removal-frame canvas');
        if (!canvas?.dataset.ready) return false;
        canvas.getContext('2d').clearRect(0, 0, canvas.width, canvas.height);
        delete canvas.dataset.ready;
        return true;
    };
    const diameter = () => Number(panel.querySelector('#removal-diameter input[type=range]').value);
    const point = (event, canvas) => {
        const rect = canvas.getBoundingClientRect();
        return [(event.clientX - rect.left) * canvas.width / rect.width,
                (event.clientY - rect.top) * canvas.height / rect.height];
    };
    panel.addEventListener('pointerdown', event => {
        const canvas = event.target.closest('#removal-frame canvas');
        if (!canvas || event.button !== 0 || stroke || panel.hasAttribute('data-removal-busy') ||
                document.getElementById('apply-removal').disabled) return;
        const img = panel.querySelector('#removal-image > img');
        if (!img?.complete || !img.naturalWidth) return;
        clearTimeout(timer);
        if (!canvas.dataset.ready) {
            canvas.width = img.naturalWidth;
            canvas.height = img.naturalHeight;
            canvas.dataset.ready = 'true';
        }
        canvas.setPointerCapture(event.pointerId);
        const ctx = canvas.getContext('2d');
        const [x,y] = point(event, canvas);
        const radius = diameter() / 2;
        ctx.fillStyle = ctx.strokeStyle = '#fff';
        ctx.lineWidth = 2 * radius;
        ctx.lineCap = 'round';
        ctx.beginPath(); ctx.arc(x, y, radius, 0, Math.PI * 2); ctx.fill();
        stroke = {canvas, ctx, id: event.pointerId, x, y};
    });
    panel.addEventListener('pointermove', event => {
        const target = event.target.closest('#removal-frame canvas');
        const img = panel.querySelector('#removal-image > img');
        if (target && event.pointerType !== 'touch' && img?.naturalWidth) {
            const rect = target.getBoundingClientRect();
            const size = diameter() * target.clientWidth / img.naturalWidth;
            const ring = target.nextElementSibling;
            ring.style.width = ring.style.height = size + 'px';
            ring.style.left = ((event.clientX - rect.left) * target.clientWidth / rect.width) + 'px';
            ring.style.top = ((event.clientY - rect.top) * target.clientHeight / rect.height) + 'px';
            ring.hidden = false;
        }
        if (!stroke || stroke.id !== event.pointerId) return;
        const {canvas, ctx, x, y} = stroke;
        const [nx, ny] = point(event, canvas);
        ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(nx, ny); ctx.stroke();
        stroke.x = nx; stroke.y = ny;
    });
    panel.addEventListener('pointerout', event => {
        if (event.target.matches('#removal-frame canvas')) event.target.nextElementSibling.hidden = true;
    });
    panel.addEventListener('pointercancel', () => { stroke = null; });
    panel.addEventListener('pointerup', event => {
        if (!stroke || stroke.id !== event.pointerId) return;
        const {canvas} = stroke;
        stroke = null;
        timer = setTimeout(() => {
            if (canvas.isConnected && !panel.hasAttribute('data-removal-busy'))
                document.querySelector('#apply-removal').click();
        }, 750);
    });
}"""

SUBMIT = """(_key, _data, _request, ...settings) => {
    const frame = document.querySelector('#removal-frame');
    if (!frame) return [null, null, null, ...settings];
    const data = frame.querySelector('canvas').toDataURL('image/png');
    const requestId = crypto.randomUUID();
    const panel = document.querySelector('#remove-workspace');
    panel.querySelector('#removal-progress .finished-progress')?.setAttribute('hidden', '');
    panel.setRemovalBusy(true);
    panel.watchRemoval(requestId);
    return [frame.dataset.key, data, requestId, ...settings];
}"""

POLL = """(_request, _expired, ...inputs) => {
    const request = document.querySelector('#remove-workspace').removalRequest;
    return [request?.id ?? '', Boolean(request && Date.now() - request.startedAt >= 20000), ...inputs];
}"""
