"""Mouse navigation for the loaded image in each workspace."""

CSS = """
.image-viewport { position: relative; overflow: hidden !important; isolation: isolate; }
.image-viewport-layer {
    translate: var(--view-x, 0) var(--view-y, 0);
    scale: var(--view-scale, 1);
    transform-origin: center;
}
.image-viewport-tools {
    position: absolute; z-index: 20; right: 8px; bottom: 8px; display: flex; gap: 4px;
    width: max-content !important; max-width: calc(100% - 16px);
    padding: 3px; border: 1px solid var(--border-color-primary); border-radius: 6px;
    background: var(--background-fill-primary);
}
.image-viewport-tools[hidden] { display: none; }
.image-viewport-tools button { min-width: 28px; min-height: 28px; padding: 0 5px; border-radius: 4px; }
.image-viewport-save { display: inline-flex; align-items: center; padding: 0 6px; border-radius: 4px;
                       color: inherit; text-decoration: none; }
.image-viewport-tools button:is(:hover, [aria-pressed=true]):enabled, .image-viewport-save:hover {
    background: var(--background-fill-secondary);
}
.image-viewport-tools button:disabled { opacity: .45; }
.image-viewport[data-pan=drag], .image-viewport[data-pan=drag] * { cursor: grabbing !important; }
"""

SETUP = """() => {
    const workspace = document.getElementById('workspace-tabs');
    // Keep offsets relative to the zoomed image so they transfer between differently sized previews.
    const newCamera = () => ({scale: 1, x: 0, y: 0});
    const currentCamera = newCamera();
    const currentViews = new Map();
    const renderCurrent = () => currentViews.forEach(render => render());
    let frame = document.querySelector('#current-frame textarea')?.value || '';
    workspace.setViewportFrame = key => {
        const next = key || '';
        if (next === frame) return;
        // A removal replaces the pixels of the same view. An upload also gets
        // a working key, so only keep the camera for the exact source/result pair.
        const removal = workspace.querySelector('#removal-progress [data-removal-result]')?.dataset;
        const keepView = removal?.removalSource === frame && removal.removalResult === next;
        frame = next;
        if (!keepView) Object.assign(currentCamera, newCamera());
        renderCurrent();
    };
    const galleryImage = '.preview > img, .grid-container:not(:has(> .thumbnail-lg ~ .thumbnail-lg)) > .thumbnail-lg > img';
    const views = [
        ['creation-preview', ':scope > img', '', 'stream'],
        ['generation-gallery', galleryImage, '', 'temporary'],
        ['final_gallery', galleryImage],
        ['edit_preview', ':scope > img'],
        ['edit-brush', 'img.absolute-img', '.wrap:has(> canvas[key="interface"])'],
        ['removal-viewport', '#removal-image > img', '#removal-overlay'],
        ['upscale-preview', ':scope > img'],
        ['history-preview', ':scope > img'],
    ];
    function mount(id, imageSelector, extra, transient) {
        const view = document.getElementById(id);
        if (!view || view.classList.contains('image-viewport')) return;
        view.classList.add('image-viewport');
        const tools = document.createElement('div');
        tools.className = 'image-viewport-tools';
        tools.hidden = true;
        tools.title = 'Колесо мыши меняет масштаб. Перетаскивайте кадр средней кнопкой.';
        tools.setAttribute('role', 'group');
        tools.setAttribute('aria-label', 'Масштаб изображения');
        view.append(tools);
        function button(label, title, action) {
            const control = document.createElement('button');
            control.type = 'button';
            control.textContent = label;
            control.title = title;
            control.setAttribute('aria-label', title);
            control.addEventListener('click', action);
            tools.append(control);
            return control;
        }
        const camera = transient ? newCamera() : currentCamera;
        const renderRelated = transient ? render : renderCurrent;
        if (!transient) currentViews.set(id, render);
        let image, source, layer, drag;
        const minus = button('−', 'Отдалить', () => zoom(camera.scale / 1.25));
        const reset = button('100%', 'Вписать изображение', () => zoom(1));
        const plus = button('+', 'Приблизить', () => zoom(camera.scale * 1.25));
        const save = document.createElement('a');
        save.className = 'image-viewport-save';
        save.textContent = 'Сохранить';
        save.title = 'Сохранить изображение';
        tools.append(save);

        function viewportSize() {
            if (!image?.naturalWidth) return [0, 0];
            const fit = Math.min(image.clientWidth / image.naturalWidth, image.clientHeight / image.naturalHeight);
            return [fit * image.naturalWidth * camera.scale, fit * image.naturalHeight * camera.scale];
        }
        function clampOffset(value, span, available) {
            const limit = Math.max(0, (span - available) / 2);
            return Math.max(-limit, Math.min(limit, value));
        }
        function shownOffset() {
            const [width, height] = viewportSize();
            return [clampOffset(camera.x * width, width, image?.clientWidth || 0),
                    clampOffset(camera.y * height, height, image?.clientHeight || 0)];
        }
        function moveTo(x, y) {
            const [width, height] = viewportSize();
            if (!width || !height) return;
            camera.x = clampOffset(x, width, image.clientWidth) / width;
            camera.y = clampOffset(y, height, image.clientHeight) / height;
        }
        function render() {
            if (!image?.naturalWidth && view.querySelector('.removal-held-preview')) return;
            const {scale} = camera;
            const [x, y] = shownOffset();
            view.style.setProperty('--view-scale', scale);
            view.style.setProperty('--view-x', `${x}px`);
            view.style.setProperty('--view-y', `${y}px`);
            view.dataset.pan = drag ? 'drag' : '';
            minus.disabled = reset.disabled = scale === 1;
            plus.disabled = scale === 8;
            const label = `${Math.round(scale * 100)}%`;
            if (reset.textContent !== label) reset.textContent = label;
        }
        function sync() {
            const next = view.querySelector(imageSelector);
            const nextSource = next?.getAttribute('src');
            if (source !== nextSource) {
                if (transient && (transient !== 'stream' || !source || !nextSource)) Object.assign(camera, newCamera());
                if (id === 'final_gallery' && !frame && source && nextSource) {
                    Object.assign(currentCamera, newCamera());
                    renderCurrent();
                }
            }
            source = nextSource;
            image = next;
            const heldSource = view.querySelector('.removal-held-preview')?.dataset.source;
            const ready = Boolean(heldSource || (image?.complete && image.naturalWidth));
            tools.hidden = !ready;
            if (ready) {
                const url = heldSource || image.currentSrc || image.src;
                const format = url.slice(0, 40).match(/^data:image[/](png|jpeg|webp)[;,]/i)?.[1];
                save.href = url;
                save.download = format ? 'Fooocus-Nova.' + (format === 'jpeg' ? 'jpg' : format) : '';
            } else {
                save.removeAttribute('href');
            }
            if (!image) return;
            const overlay = extra && view.querySelector(extra);
            // Gradio measures the hidden source image to size its sketch canvases.
            layer = id === 'edit-brush' ? overlay : image;
            layer?.classList.add('image-viewport-layer');
            if (overlay && overlay !== layer) overlay.classList.add('image-viewport-layer');
            render();
        }
        function zoom(value, event) {
            if (!image?.naturalWidth) return;
            const next = Math.max(1, Math.min(value, 8));
            if (next === 1) {
                Object.assign(camera, newCamera());
            } else if (event && layer) {
                const rect = layer.getBoundingClientRect();
                const ratio = next / camera.scale;
                const [x, y] = shownOffset();
                camera.scale = next;
                moveTo(x + (event.clientX - rect.left - rect.width / 2) * (1 - ratio),
                       y + (event.clientY - rect.top - rect.height / 2) * (1 - ratio));
            } else {
                camera.scale = next;
            }
            renderRelated();
        }
        view.addEventListener('wheel', event => {
            if (!image?.naturalWidth || !event.deltaY || event.buttons || event.target.closest('.image-viewport-tools')) return;
            const {scale} = camera;
            if ((scale === 1 && event.deltaY > 0) || (scale === 8 && event.deltaY < 0)) return;
            event.preventDefault();
            zoom(scale * (event.deltaY < 0 ? 1.25 : 0.8), event);
        }, { passive: false });
        view.addEventListener('pointerdown', event => {
            if (event.button !== 1 || !image?.naturalWidth || event.target.closest('button:not(.thumbnail-lg), a, input')) return;
            event.preventDefault();
            event.stopPropagation();
            const [x, y] = shownOffset();
            drag = { id: event.pointerId, x: event.clientX - x, y: event.clientY - y };
            render();
            view.setPointerCapture(event.pointerId);
        }, true);
        view.addEventListener('pointermove', event => {
            if (drag?.id !== event.pointerId) return;
            moveTo(event.clientX - drag.x, event.clientY - drag.y);
            renderRelated();
        });
        view.addEventListener('lostpointercapture', () => {
            drag = null;
            render();
        });
        view.addEventListener('dragstart', event => {
            if (camera.scale > 1 && event.target instanceof HTMLImageElement) event.preventDefault();
        });
        view.addEventListener('load', sync, true);
        view.addEventListener('error', sync, true);
        new MutationObserver(sync).observe(view, { subtree: true, childList: true, attributes: true, attributeFilter: ['src'] });
        new ResizeObserver(render).observe(view);
        sync();
    }
    const mountViews = () => views.forEach(args => mount(...args));
    mountViews();
    new MutationObserver(mountViews).observe(workspace, {childList: true, subtree: true});
}"""

FRAME_CHANGED = """(key) => document.getElementById('workspace-tabs')?.setViewportFrame?.(key)"""
