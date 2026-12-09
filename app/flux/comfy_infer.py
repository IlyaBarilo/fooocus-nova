"""Local inference with the pinned ComfyUI model and sampler modules."""

import json
import os
from pathlib import Path
import sys
import time

from PIL import Image
import torch


ROOT = Path(__file__).resolve().parents[2]


def load_core():
    runtime = json.loads((ROOT / "installer/runtime.json").read_text(encoding="utf-8"))
    source = ROOT / "local/.cache" / Path(runtime["comfy_source"]["name"]).stem
    sys.path.insert(0, str(source))
    sys.path.insert(0, str(ROOT / "local/.cache/comfy-runtime"))
    from comfy.cli_args import args
    args.lowvram = True
    args.disable_dynamic_vram = True
    from comfy import sample, sd, utils
    return sample, sd, utils


def generate(job_dir, model_dir, job, profile, report, publish, skip_image):
    setup_started = time.perf_counter()
    sample, sd, utils = load_core()
    boogu = job["engine"] == "Boogu Turbo FP8"
    clip_type = sd.CLIPType.BOOGU if boogu else sd.CLIPType.FLUX2
    sampler, scheduler = ("lcm", "sgm_uniform") if boogu else ("euler", "simple")
    report("Загрузка модели генерации", 0, 0.02)
    paths = {part: model_dir / filename for part, filename in job["comfy_weights"].items()}
    model = sd.load_diffusion_model(str(paths["diffusion_models"]), disable_dynamic=True)
    encoder = sd.load_clip([str(paths["text_encoders"])], clip_type=clip_type, disable_dynamic=True)
    weights, metadata = utils.load_torch_file(str(paths["vae"]), safe_load=True, return_metadata=True)
    vae = sd.VAE(sd=weights, metadata=metadata)
    vae.throw_exception_if_invalid()
    del weights
    profile.update(offload="lowvram", guidance_scale=1.0, pipeline_setup_s=time.perf_counter() - setup_started)

    latent_format = model.get_model_object("latent_format")
    divisor = latent_format.spacial_downscale_ratio
    width, height = job["width"], job["height"]
    latent = torch.zeros((1, latent_format.latent_channels,
                          (height + divisor - 1) // divisor, (width + divisor - 1) // divisor))
    steps = job["steps"]
    count = len(job["images"])
    for index, image in enumerate(job["images"]):
        skip = job_dir / f"skip-{index}"
        if skip.exists():
            continue
        report("Кодирование промпта", index, 0.1 + 0.85 * index / count)

        def step_finished(step, _denoised, _latent, _total):
            if skip.exists():
                raise skip_image()
            fraction = (index + (step + 1) / steps) / count
            report(f"Генерация · {step + 1}/{steps}", index, 0.1 + 0.85 * fraction)

        start = time.perf_counter()
        try:
            tokens = encoder.tokenize(image["effective_prompt"])
            positive = encoder.encode_from_tokens_scheduled(tokens)
            # At CFG 1 only positive conditioning is evaluated by the sampler.
            samples = sample.sample(model, sample.prepare_noise(latent, image["seed"]), steps, 1.0,
                                    sampler, scheduler, positive, positive, latent, callback=step_finished,
                                    disable_pbar=True, seed=image["seed"])
            if skip.exists():
                continue
            report("Декодирование изображения", index, 0.1 + 0.85 * (index + 1) / count)
            pixels = vae.decode(samples)[0].mul(255).clamp(0, 255).to(torch.uint8).cpu().numpy()
        except skip_image:
            continue
        if skip.exists():
            continue
        if pixels.shape[:2] != (height, width):
            top = max(0, (pixels.shape[0] - height) // 2)
            left = max(0, (pixels.shape[1] - width) // 2)
            pixels = pixels[top:top + height, left:left + width]
        profile.update(pipeline_call_s=time.perf_counter() - start,
                       peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
        temp = job_dir / f"{index}.tmp"
        Image.fromarray(pixels).save(temp, format="PNG")
        publish(job_dir, f"{index}.json", profile)
        os.replace(temp, job_dir / f"{index}.png")
