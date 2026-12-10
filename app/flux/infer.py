"""Run one local generation or FLUX edit job from the Fooocus queue."""

import gc
import json
import math
import os
from pathlib import Path
import sys
import time

import torch
from diffusers import Flux2KleinPipeline
from PIL import Image, ImageOps


class SkipImage(Exception):
    pass


def publish(folder, name, data):
    temp = folder / (name + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    # Windows readers can briefly hold the previous progress file open.
    for attempt in range(10):
        try:
            os.replace(temp, folder / name)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.02)


def load_phase(model_dir, dtype, sequential, **omit):
    pipe = Flux2KleinPipeline.from_pretrained(
        model_dir, torch_dtype=dtype, local_files_only=True, use_safetensors=True, **omit,
    )
    if sequential:
        pipe.enable_sequential_cpu_offload()
    else:
        pipe.enable_model_cpu_offload()
    pipe.set_progress_bar_config(disable=True)
    return pipe


def load_edit_image(source, max_side):
    with Image.open(source) as image:
        reference = ImageOps.exif_transpose(image).convert('RGB')
    original_size = reference.size
    factor = min(1.0, max_side / max(original_size))
    size = tuple(max(16, 16 * int(side * factor / 16)) for side in original_size)
    return reference.resize(size, Image.Resampling.LANCZOS), original_size


@torch.inference_mode()
def generate(job_dir, model_dir):
    job = json.loads((job_dir / "request.json").read_text(encoding="utf-8"))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA недоступна в окружении генератора.")
    engine = job.get("engine", "FLUX.2 Klein 4B")
    if job.get("cuda_device") is not None:
        torch.cuda.set_device(job["cuda_device"])
    free, total = torch.cuda.mem_get_info()
    if engine == "Z-Image Base" and total + 32 * 1024**2 < 16 * 1024**3:
        raise RuntimeError("Z-Image Base требует GPU с CUDA и 16 ГиБ VRAM.")
    torch.cuda.reset_peak_memory_stats()
    major, minor = torch.cuda.get_device_capability()
    dtype = torch.bfloat16 if major >= 8 else torch.float32
    if engine == "FLUX.2 Klein 4B" and (major, minor) == (7, 5):
        # Turing runs FP16 natively. Expanding the sharded model to FP32 can exhaust host RAM on Colab.
        dtype = torch.float16
    sequential = major < 8 or free < 10 * 1024**3
    profile = {
        "device": torch.cuda.get_device_name(), "dtype": str(dtype),
        "offload": "sequential" if sequential else "model", "vram_bytes": total,
    }
    device_uuid = getattr(torch.cuda.get_device_properties(torch.cuda.current_device()), "uuid", None)
    if device_uuid:
        profile["device_uuid"] = str(device_uuid)

    def report(message, image, fraction):
        publish(job_dir, "status.json", {"message": message, "image": image, "progress": int(100 * fraction)})

    if job.get("comfy_minimum_gib"):
        minimum = job["comfy_minimum_gib"]
        if total + 32 * 1024**2 < minimum * 1024**3:
            raise RuntimeError(f"{engine} требует GPU с CUDA и {minimum} ГиБ VRAM.")
        # Windows embeddable Python omits the script directory from sys.path.
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import comfy_infer
        return comfy_infer.generate(job_dir, model_dir, job, profile, report, publish, SkipImage)

    reference = None
    width, height = job['width'], job['height']
    if engine == 'FLUX.2 Klein 4B' and job.get('source_image'):
        report('Подготовка исходного изображения', 0, 0.02)
        reference, original_size = load_edit_image(job['source_image'], 640 if sequential else 1024)
        width, height = reference.size
        profile.update(width=original_size[0], height=original_size[1], work_width=width, work_height=height)
    setup_start = time.perf_counter()
    if engine == "FLUX.2 Klein 4B":
        # Keep only one large network resident in system RAM, also on Pascal FP32.
        precision = str(dtype).removeprefix('torch.')
        report(f'Загрузка текстового энкодера ({precision})', 0, 0.02)
        print(f'{engine} · {profile["device"]} · Загрузка текстового энкодера ({precision})', flush=True)
        encoder = load_phase(model_dir, dtype, sequential, transformer=None, vae=None)
        encoder_load = time.perf_counter() - setup_start
        embeddings = {}
        for index, image in enumerate(job["images"]):
            report("Кодирование промпта", index, 0.1 * index / len(job["images"]))
            prompt = image["effective_prompt"]
            if prompt not in embeddings and not (job_dir / f"skip-{index}").exists():
                encoded, _ = encoder.encode_prompt(prompt, device=torch.device("cuda"))
                embeddings[prompt] = encoded.cpu()
                del encoded
        del encoder
        gc.collect()
        torch.cuda.empty_cache()
        if all((job_dir / f"skip-{i}").exists() for i in range(len(job["images"]))):
            return
        stage = 'Загрузка модели редактирования' if reference is not None else 'Загрузка модели генерации'
        report(f'{stage} ({precision})', 0, 0.1)
        print(f'{engine} · {stage} ({precision})', flush=True)
        setup_start = time.perf_counter()
        pipe = load_phase(model_dir, dtype, sequential, text_encoder=None, tokenizer=None)

    else:
        from diffusers import QwenImagePipeline, ZImagePipeline

        pipeline_class = QwenImagePipeline if engine == "Qwen-Image-2512" else ZImagePipeline
        pipe = pipeline_class.from_pretrained(model_dir, torch_dtype=torch.bfloat16,
                                              local_files_only=True, use_safetensors=True)
        if "adapter" in job:
            adapter = Path(job["adapter"])
            pipe.load_lora_weights(str(adapter.parent), weight_name=adapter.name, local_files_only=True)
            # The 2512 Lightning adapter was distilled with a fixed time shift of 3.
            pipe.scheduler = pipe.scheduler.from_config(
                pipe.scheduler.config, base_shift=math.log(3), max_shift=math.log(3), shift_terminal=None,
            )
            profile["adapter_revision"] = job["adapter_revision"]
            profile["lightning_time_shift"] = 3
        pipe.enable_sequential_cpu_offload(gpu_id=job.get("cuda_device"))
        profile["offload"] = "sequential"
        if dtype == torch.float32:
            # Cast the active layer on load while keeping the CPU weights compact.
            for component in (pipe.transformer, pipe.text_encoder, pipe.vae):
                component.float()
        pipe.set_progress_bar_config(disable=True)
    pipe.vae.enable_tiling()
    profile["pipeline_setup_s"] = time.perf_counter() - setup_start
    if engine == "FLUX.2 Klein 4B":
        profile["pipeline_setup_s"] += encoder_load
    for index, image in enumerate(job["images"]):
        skip = job_dir / f"skip-{index}"
        stage = 'Редактирование' if reference is not None else 'Генерация'
        report(stage, index, 0.1 + 0.85 * index / len(job["images"]))
        if skip.exists():
            continue

        def step_finished(pipeline, step, timestep, tensors):
            if skip.exists():
                raise SkipImage()
            fraction = (index + (step + 1) / job["steps"]) / len(job["images"])
            report(f"{stage} · {step + 1}/{job['steps']}", index, 0.1 + 0.85 * fraction)
            return tensors

        try:
            prompt = image["effective_prompt"]
            if engine == "FLUX.2 Klein 4B":
                inputs = {"prompt_embeds": embeddings[prompt].to("cuda"), "guidance_scale": 1.0}
                if reference is not None:
                    inputs['image'] = reference
                profile["guidance_scale"] = 1.0
            elif engine == "Z-Image Turbo":
                inputs = {"prompt": prompt, "guidance_scale": 0.0}
                profile["guidance_scale"] = 0.0
            elif engine == "Z-Image Base":
                inputs = {"prompt": prompt, "guidance_scale": 4.0, "cfg_normalization": False}
                profile["guidance_scale"] = 4.0
            else:
                cfg = 1.0 if "adapter" in job else 4.0
                inputs = {"prompt": prompt, "true_cfg_scale": cfg, "negative_prompt": " " if cfg > 1 else None}
                profile["true_cfg_scale"] = cfg
            inference_start = time.perf_counter()
            result = pipe(
                **inputs, height=height, width=width, num_inference_steps=job["steps"],
                generator=torch.Generator(device="cpu").manual_seed(image["seed"]),
                callback_on_step_end=step_finished,
            ).images[0]
            profile["pipeline_call_s"] = time.perf_counter() - inference_start
        except SkipImage:
            pipe.maybe_free_model_hooks()
            continue
        if not skip.exists():
            if reference is not None and result.size != original_size:
                result = result.resize(original_size, Image.Resampling.LANCZOS)
            temp = job_dir / f"{index}.tmp"
            result.save(temp, format="PNG")
            publish(job_dir, f"{index}.json", {**profile, "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated()})
            os.replace(temp, job_dir / f"{index}.png")


if __name__ == "__main__":
    job_dir = Path(sys.argv[1])
    try:
        generate(job_dir, Path(sys.argv[2]))
    except Exception as error:
        publish(job_dir, "error.json", {"error": str(error)})
        raise
