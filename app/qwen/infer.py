"""Offline Qwen image edit using the local diffusion runtime."""
from pathlib import Path
import json
import sys
import time
import torch
from PIL import Image, PngImagePlugin
from diffusers import QwenImageEditPlusPipeline
from diffusers.pipelines.qwenimage import pipeline_qwenimage_edit_plus


@torch.inference_mode()
def edit(model, source, job, adapter=None):
    if not torch.cuda.is_available():
        raise RuntimeError("Для Qwen требуется NVIDIA CUDA.")
    start = time.perf_counter()
    pipe = QwenImageEditPlusPipeline.from_pretrained(model, torch_dtype=torch.bfloat16, local_files_only=True)
    if adapter:
        pipe.load_lora_weights(str(adapter.parent), weight_name=adapter.name, local_files_only=True)
    pipe.enable_sequential_cpu_offload()
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        # Offload keeps the backing weights in BF16. Accelerate casts each
        # active layer to its parameter dtype when moving it onto the GPU.
        for component in (pipe.transformer, pipe.text_encoder, pipe.vae):
            component.float()
    pipe.vae.enable_tiling()
    setup_seconds = time.perf_counter() - start
    with Image.open(source) as image:
        image = image.convert("RGB")
    width, height = image.size
    area = min(1024**2, width * height)
    latent_width, latent_height = pipeline_qwenimage_edit_plus.calculate_dimensions(area, width / height)
    if min(latent_width, latent_height) < 32:
        raise ValueError("Для Qwen короткая сторона рабочего кадра должна быть не меньше 32 пикселей.")
    # Diffusers 0.37.1 independently resizes the reference to a 1 MP VAE
    # grid. Match it to the output grid, especially for 640 px Fooocus images.
    # This interpreter handles a single edit.
    pipeline_qwenimage_edit_plus.VAE_IMAGE_SIZE = area
    def report(pipeline, step, timestep, tensors):
        (job / "step.txt").write_text(str(step + 1), encoding="ascii")
        return tensors

    start = time.perf_counter()
    (job / "step.txt").write_text("0", encoding="ascii")
    result = pipe(image=[image], prompt=(job / "instruction.txt").read_text(encoding="utf-8"),
                  height=latent_height, width=latent_width,
                  true_cfg_scale=1.0 if adapter else 4.0, negative_prompt=" ", num_inference_steps=4 if adapter else 40,
                  callback_on_step_end=report, generator=torch.Generator("cpu").manual_seed(0)).images[0]
    info = PngImagePlugin.PngInfo()
    info.add_text("qwen_edit_metrics", json.dumps({
        "pipeline_setup_s": setup_seconds, "pipeline_call_s": time.perf_counter() - start,
        "dtype": str(pipe.transformer.dtype), "offload": "sequential", "seed": 0,
        "device": torch.cuda.get_device_name(),
        "device_uuid": str(getattr(torch.cuda.get_device_properties(0), "uuid", "") or ""),
        "steps": 4 if adapter else 40, "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
    }))
    result.resize(image.size, Image.Resampling.LANCZOS).save(job / "result.png", pnginfo=info)


if __name__ == "__main__":
    edit(*(Path(arg) for arg in sys.argv[1:]))
