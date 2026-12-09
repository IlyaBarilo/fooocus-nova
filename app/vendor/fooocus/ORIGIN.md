# Upstream Fooocus

These sources and resources are drawn from [lllyasviel/Fooocus 2.5.5](https://github.com/lllyasviel/Fooocus/tree/ae05379cc97bc4361ec8b4ec90193dab21be763f) at commit `ae05379cc97bc4361ec8b4ec90193dab21be763f`. They retain the upstream license and applicable attribution notices.

Fooocus Nova's modified interface and worker are in `app/classic/`. This copy retains the SDXL engine, brush editing, the RRDB upscaler and the styles used by Nova. The original interface, standalone launchers, experiments, generic upscaler loader, face restoration, original image-prompt tools and Fooocus GPT-2 expansion are omitted.

The original manuals and changelog are available in the pinned upstream tree. The upstream project acknowledges twri, 3Diva and Marc K3nt3L for SDXL styles and daswer123 for Canvas Zoom. Fooocus builds on Stable Diffusion WebUI and ComfyUI. [Upstream credits](https://github.com/lllyasviel/Fooocus/blob/ae05379cc97bc4361ec8b4ec90193dab21be763f/readme.md#thanks)

Fooocus Nova adapts the configuration, SDXL pipeline, style list, preview scripts, metadata parser and tiled upscale operation for the retained features. Modified source files include change notices. Installed dependencies, model weights and user data live under `local/`.
