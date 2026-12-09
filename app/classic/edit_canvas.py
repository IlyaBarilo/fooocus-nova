"""Reset Gradio 3.41's cached sketch when a different source frame is loaded."""

SETUP = """() => {
    const editor = document.getElementById('edit-brush');
    if (!editor || editor.dataset.canvasReset) return;
    editor.dataset.canvasReset = 'true';
    let source, pending = false, scheduled = false;
    function sync() {
        const image = editor.querySelector('img.absolute-img');
        const next = image?.getAttribute('src');
        if (next !== source) {
            source = next;
            pending = Boolean(next);
        }
        // The sketch cannot redraw while its tab has zero dimensions.
        if (!image?.complete || !image.naturalWidth || !image.clientWidth || !image.clientHeight) return;
        const fit = Math.min(image.clientWidth / image.naturalWidth, image.clientHeight / image.naturalHeight);
        editor.style.setProperty('--edit-fit-width', `${fit * image.naturalWidth}px`);
        editor.style.setProperty('--edit-fit-height', `${fit * image.naturalHeight}px`);
        editor.dataset.fit = 'true';
        if (!pending || scheduled) return;
        scheduled = true;
        requestAnimationFrame(() => {
            scheduled = false;
            const current = editor.querySelector('img.absolute-img');
            const clear = editor.querySelector('button:is([aria-label="Clear"], [aria-label="Очистить"])');
            if (!pending || !editor.clientHeight || !clear || !current?.complete || !current.naturalWidth) return;
            pending = false;
            clear.click();
        });
    }
    editor.addEventListener('load', sync, true);
    new MutationObserver(sync).observe(editor, {subtree: true, childList: true,
        attributes: true, attributeFilter: ['src']});
    new ResizeObserver(sync).observe(editor);
    sync();
}"""
