"""Viewport layout for the four image workspaces in classic Gradio."""
import json


CSS = """
:is(#history-workspace, #app-settings) { overflow-y: auto }
:is(#history-workspace, #app-settings) > div:first-child { height: auto !important }
#model-download-poll, #model-download-cancel-trigger, #model-download-selected-trigger { display: none }
.quiet-update .pending { opacity: 1 }
.quiet-update .prose.min { min-height: 0 }
.quiet-update .wrap.hide { display: none !important }
.model-download-cancel {
    margin-top: 6px; padding: 5px 10px; border: 1px solid var(--border-color-primary);
    border-radius: 6px; background: var(--button-secondary-background-fill); color: var(--button-secondary-text-color);
    cursor: pointer;
}
#model-download-status progress { width: 100% }
#model-download-status p { overflow-wrap: anywhere }
.model-inventory-scroll { overflow-x: auto }
.model-inventory { width: 100%; border-collapse: collapse; text-align: left }
.model-inventory :is(th, td) { padding: .5em .65em; border-bottom: 1px solid var(--border-color-primary); vertical-align: top }
.model-inventory :is(th, td):is(:nth-child(3), :nth-child(4)) { white-space: nowrap }
.model-inventory-choice { display: flex; align-items: flex-start; gap: .55em }
.model-inventory-choice input { flex: 0 0 auto; margin-top: .22em; accent-color: var(--color-accent) }
#model-download-selected {
    width: 100%; padding: 10px 12px; border-width: 1px; border-style: solid;
    border-radius: var(--button-large-radius); font-weight: 600;
}
#model-download-selected:enabled {
    border-color: var(--button-primary-border-color); background: var(--button-primary-background-fill);
    color: var(--button-primary-text-color); cursor: pointer;
}
#model-download-selected:enabled:hover { background: var(--button-primary-background-fill-hover) }
.model-inventory td:nth-last-child(-n+3) { white-space: normal; overflow-wrap: anywhere }
.model-inventory tr:has(.model-inventory-unavailable) { color: var(--body-text-color-subdued) }
.model-inventory-unavailable { display: block; font-weight: 600 }
.model-catalog-cell { min-width: 10rem }
.model-catalog-cell small { display: block }
.model-catalog-cell summary { cursor: pointer }
.model-catalog-cell .model-catalog-files { max-height: 10rem; overflow: auto; margin: .25em 0; padding-inline-start: 1.25em }
.history-list { display: grid; grid-template-columns: repeat(auto-fill,minmax(min(150px,100%),1fr));
                gap: 6px; max-height: 48dvh; overflow-y: auto; padding: 3px }
.history-list button { padding: 4px; border: 1px solid var(--border-color-primary); border-radius: 6px }
.history-list button[aria-pressed=true] { outline: 2px solid var(--color-accent) }
.history-list img { display: block; width: 100%; height: 96px; object-fit: contain }
.history-list span { font-size: .8rem; overflow-wrap: anywhere }
.history-details { width: 100%; text-align: left; border-collapse: collapse }
.history-details :is(th, td) { padding: .3em .6em; border-bottom: 1px solid var(--border-color-primary);
                               vertical-align: top; white-space: pre-wrap; overflow-wrap: anywhere }
.history-details th { width: 22% }
.confirmation-message.prose { padding: 8px 12px; overflow-wrap: anywhere }
#edit-brush button:is([aria-label="Remove Image"], [aria-label="Убрать изображение"]) { display: none }
#edit-brush[data-fit] canvas {
    width: var(--edit-fit-width) !important;
    height: var(--edit-fit-height) !important;
    border: 0;
}

.workspace-status {
    --status-track-height: 12px;
    --status-row-gap: 3px;
    --status-padding: 2px;
    --status-text-top: calc(var(--status-padding) + var(--status-track-height) + var(--status-row-gap));
    --status-line-height: 1.1rem;
    --status-lines: 1;
    --status-height: calc(var(--status-text-top) + var(--status-line-height) * var(--status-lines) + var(--status-padding));
    height: var(--status-height); min-height: var(--status-height); max-height: var(--status-height);
    min-width: 0; overflow-x: hidden; overflow-y: auto;
    border-radius: 6px;
    background: color-mix(in srgb, var(--background-fill-primary), var(--background-fill-secondary));
    box-shadow: inset 0 0 0 1px var(--border-color-primary);
}
.workspace-status:not(:has(progress, .finished-progress:not([hidden]), [data-download-running], [data-removal-start-error])):not(#remove-workspace[data-removal-busy] *) {
    --status-idle-track: color-mix(in srgb, var(--body-text-color-subdued) 26%, transparent);
    background: linear-gradient(var(--status-idle-track), var(--status-idle-track))
                center / calc(100% - 24px) 2px no-repeat,
                color-mix(in srgb, var(--body-background-fill) 60%, var(--background-fill-secondary));
    box-shadow: inset 0 0 0 1px color-mix(in srgb, var(--border-color-primary) 44%, transparent);
}
.workspace-status > .block { flex: 0 0 auto; height: auto !important; min-width: 0 !important }
.workspace-status .prose { min-height: 0 }
.workspace-status .block > .generating { display: none !important }
.workspace-status .loader-container {
    display: grid; grid-template-columns: auto minmax(0, 1fr);
    grid-template-rows: var(--status-track-height) auto;
    box-sizing: border-box; margin: 0; padding: var(--status-padding) 8px;
    gap: var(--status-row-gap) 8px; white-space: normal;
}
.workspace-status .loader {
    box-sizing: border-box; width: var(--status-track-height); height: var(--status-track-height);
    border: 2px solid var(--border-color-primary);
    border-top-color: var(--color-accent, #3498db);
}
.workspace-status .progress-container { min-width: 0; margin: 0 }
.workspace-status progress { display: block; height: 7px; border-radius: 999px; overflow: hidden }
.workspace-status progress, .workspace-status progress::-webkit-progress-bar { background-color: var(--background-fill-secondary) }
.workspace-status progress::-webkit-progress-value { background-color: var(--color-accent, #3498db) }
.workspace-status progress::-moz-progress-bar { background-color: var(--color-accent, #3498db) }
.workspace-status .loader-container > span {
    grid-row: 2; grid-column: 1 / -1; width: auto; margin: 0; text-align: left; overflow-wrap: anywhere;
    font-size: .8125rem; line-height: var(--status-line-height);
}
.workspace-status:has(.workspace-download-status [data-download-running]) > :not(.workspace-download-status),
.workspace-download-status:not(:has([data-download-running])) { display: none }
.workspace-download-status [data-download-running] {
    display: grid; grid-template-columns: minmax(0, 1fr) auto; grid-template-rows: var(--status-track-height) auto;
    align-items: center; gap: var(--status-row-gap) 8px; padding: var(--status-padding) 8px;
    box-sizing: border-box; min-height: var(--status-height);
}
.workspace-download-status progress { grid-row: 1; grid-column: 1; width: 100% }
.workspace-download-status .prose .workspace-download-summary {
    grid-row: 2; grid-column: 1; margin: 0; overflow: hidden; overflow-wrap: anywhere;
    font-size: .8125rem; line-height: var(--status-line-height);
    display: -webkit-box; -webkit-line-clamp: var(--status-lines); -webkit-box-orient: vertical;
}
.workspace-download-status [data-download-running]:not(:has(progress)) .workspace-download-summary { grid-row: 1 / 3 }
.workspace-download-status .model-download-cancel {
    grid-row: 1 / 3; grid-column: 2; margin: 0; padding: 3px 8px; font-size: .8125rem; white-space: nowrap;
}
.workspace-status .finished-progress, .workspace-status #removal-pending span { color: var(--body-text-color-subdued) }
#removal-pending.block,
#remove-workspace[data-removal-busy] #removal-progress.block:has(.finished-progress[hidden], [data-removal-result]) { display: none }
#removal-pending.block:is([data-removal-start-error], [data-removal-presenting]) { display: block }
#remove-workspace[data-removal-busy]:not(:has(#removal-progress :is(progress, .finished-progress:not([hidden])),
                                           .workspace-download-status [data-download-running])) #removal-pending.block { display: block }
.gradio-container:has(#workspace-tabs) { padding: 8px !important; box-sizing: border-box }
.gradio-container:has(#workspace-tabs) footer { align-items: center; flex-wrap: wrap; gap: 4px 10px; margin-top: 2px; font-size: 12px; line-height: 20px }
.gradio-container:has(#workspace-tabs) footer > * { margin-inline: 0 }
.gradio-container:has(#workspace-tabs) footer > .show-api + div { display: none }
.gradio-container:has(#workspace-tabs) footer .show-api img { margin-right: 0 }
.gradio-container:has(#workspace-tabs) footer :is(span, strong, a, button, div) { font-size: inherit }
.gradio-container:has(#workspace-tabs) footer :is(a, button.show-api) {
    color: var(--link-text-color);
    text-decoration: none;
}
.gradio-container:has(#workspace-tabs) footer :is(a, button.show-api):is(:hover, :focus-visible) {
    color: var(--link-text-color-hover, var(--link-text-color));
}
#project-branding, #project-developer { color: var(--body-text-color); white-space: nowrap }
#project-branding a, #project-developer a { display: inline; margin: 0 }
#workspace-tabs { display: flex; flex-direction: column; height: max(410px, calc(100dvh - 47px)); flex: none }
#workspace-tabs > .tab-nav { flex: none }
#workspace-tabs > .tabitem { flex: 1 1 0; min-height: 0; box-sizing: border-box }
#workspace-tabs > .tabitem > div:first-child { height: 100%; min-height: 0 }
.workspace-row, .workspace-controls { height: 100%; min-height: 0; flex-wrap: nowrap }
.workspace-controls > *, #upscale-workspace > div:first-child > :not(.workspace-image) {
    flex: 0 0 auto !important;
}
#workspace-tabs .workspace-controls, #upscale-workspace > div:first-child { gap: 8px }
#workspace-tabs .advanced_check_row { width: 100% !important }
#workspace-tabs .advanced_check_row .form { flex-wrap: wrap; justify-content: flex-start }
#workspace-tabs .advanced_check_row .min_check { flex: 0 0 auto !important; width: auto !important; max-width: 100% }
#upscale-model .options { min-width: 0; max-width: calc(100vw - 48px) }
#upscale-model input[readonly] { cursor: pointer; user-select: none }
#upscale-model input[readonly]::selection { background: transparent }
#upscale-model .upscale-group-heading {
    padding: .4rem .7rem; font-size: .8rem; font-weight: 600;
    color: var(--body-text-color); background: var(--background-fill-secondary);
    border-bottom: 1px solid var(--border-color-primary); user-select: none;
}
#upscale-model .upscale-group-heading:not(:first-child) { border-top: 1px solid var(--border-color-primary) }
#upscale-action-buttons { display: grid; gap: 0 }
#upscale-action-buttons > button { grid-area: 1 / 1 }
#upscale-action-buttons:has(> #upscale-stop:not(.hide, .hidden)) > #upscale-submit { visibility: hidden }
#upscale-note .prose { line-height: 1.45 }
#upscale-note .prose p { margin: 0 }
#upscale-note .prose p + p { margin-top: 4px }
#workspace-tabs .workspace-image, #workspace-tabs .main_view,
#workspace-tabs .workspace-progress:has(.main_view:not(.hide)) {
    flex: 1 1 0 !important; min-height: 0; height: auto !important; resize: none;
}
#workspace-tabs .workspace-progress:not(:has(.main_view:not(.hide):not(.hidden))) { display: none }
#workspace-tabs .workspace-progress > .main_view { height: 100% !important; box-sizing: border-box }
#workspace-tabs .workspace-image > img, #workspace-tabs .main_view > img {
    width: 100%; height: 100%; object-fit: contain;
}
#creation-settings, #editing-settings, #removal-settings { min-height: 0; height: 100%; overflow-y: auto }
#workspace-tabs .workspace-progress .grid-wrap { overflow-y: auto }
#workspace-tabs .grid-wrap:has(.thumbnail-item:only-child),
#workspace-tabs .grid-container:has(> .thumbnail-item:only-child) { height: 100%; padding: 0 }
#workspace-tabs .workspace-progress .grid-wrap:has(.grid-container > .thumbnail-item:only-child),
#workspace-tabs .workspace-progress .preview ~ .grid-wrap { overflow: hidden }
#workspace-tabs .grid-container:has(> .thumbnail-item:only-child) { display: block }
#workspace-tabs .thumbnail-item:only-child { width: 100%; height: 100%; aspect-ratio: auto }
#workspace-tabs .thumbnail-item:only-child img { width: 100%; height: 100%; object-fit: contain }
@media (max-width: 700px) {
    .workspace-status { --status-lines: 2 }
    .workspace-row { flex-direction: column; overflow-y: auto; justify-content: flex-start }
    .workspace-row > .workspace-controls { flex: none !important; width: 100% }
    #creation-settings, #editing-settings, #removal-settings { height: auto; flex: none !important; overflow: visible }
    #workspace-tabs { height: max(390px, calc(100dvh - 95px)) }
}
:is(#generate_button, #edit-submit, #upscale-submit) {
    flex-direction: column;
    gap: 3px;
}
:is(#generate_button, #edit-submit, #upscale-submit)::after {
    content: 'Ctrl+Enter';
    display: block;
    color: color-mix(in srgb, currentColor 70%, transparent);
    font-size: .75rem;
    font-weight: 400;
    line-height: 1.2;
}
@media (max-width: 500px) {
    #creation-prompt-actions > :first-child, #editing-prompt-actions > :first-child { min-width: 0 !important }
    #creation-prompt-actions > :last-child { min-width: 92px !important }
    #editing-prompt-actions > #edit-submit { min-width: 128px !important }
}
@media (prefers-reduced-motion: reduce) {
    .workspace-status .loader { animation: none }
}
"""

ACTION_SHORTCUT_SETUP = """() => {
    const tabs = document.getElementById('workspace-tabs');
    if (!tabs || tabs.dataset.actionShortcut) return;
    tabs.dataset.actionShortcut = 'true';
    const actions = '#generate_button, #edit-submit, #upscale-submit';
    for (const button of tabs.querySelectorAll(actions)) {
        button.setAttribute('aria-label', button.textContent.trim());
        button.setAttribute('aria-keyshortcuts', 'Control+Enter');
    }

    document.addEventListener('keydown', event => {
        if (event.key !== 'Enter' || !event.ctrlKey || event.altKey || event.shiftKey || event.metaKey) return;

        // The upstream handler also matches Ctrl+Enter when the Create tab is hidden.
        event.stopImmediatePropagation();
        if (event.isComposing || event.repeat) return;
        const submit = [...tabs.querySelectorAll(actions)].find(button =>
            !button.disabled && button.getClientRects().length && getComputedStyle(button).visibility === 'visible');
        if (!submit) return;
        event.preventDefault();
        submit.click();
    }, true);
}"""

def upscale_model_setup(groups):
    return """() => {
    const dropdown = document.getElementById('upscale-model');
    if (!dropdown) return;
    const groups = UPSCALE_GROUPS;
    const updateDropdown = () => {
        const input = dropdown.querySelector('input');
        if (input) input.readOnly = true;
        const list = dropdown.querySelector('.options');
        if (!list) return;

        const unusedHeadings = new Set(list.querySelectorAll('.upscale-group-heading'));
        let previousGroup;
        for (const option of list.querySelectorAll('[data-testid="dropdown-option"]')) {
            const group = groups[option.dataset.value];
            if (!group || group === previousGroup) continue;
            let heading = option.previousElementSibling;
            if (!unusedHeadings.delete(heading)) {
                heading = document.createElement('li');
                heading.className = 'upscale-group-heading';
                heading.addEventListener('mousedown', event => {
                    event.preventDefault();
                    event.stopPropagation();
                });
                option.before(heading);
            }
            if (heading.textContent !== group) heading.textContent = group;
            previousGroup = group;
        }
        for (const heading of unusedHeadings) heading.remove();
    };
    new MutationObserver(updateDropdown).observe(dropdown, {
        childList: true, subtree: true, attributes: true, attributeFilter: ['data-value']
    });
    updateDropdown();
    dropdown.addEventListener('select', event => {
        const input = event.target;
        if (input.matches('input[readonly]') && input.selectionStart !== input.selectionEnd) {
            input.setSelectionRange(input.selectionEnd, input.selectionEnd);
        }
    });
    dropdown.addEventListener('click', event => {
        if (event.target.matches('input[readonly]') && !dropdown.querySelector('.wrap-inner.showOptions')) {
            event.target.dispatchEvent(new FocusEvent('focus'));
        }
    });
}""".replace('UPSCALE_GROUPS', json.dumps(groups))
