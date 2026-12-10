"""Load the compact FLUX and Z-Image packages with local Diffusers configurations."""

import gc
import os
import time

import torch


def precisions(capability, turbo):
    encoder = torch.float32
    if capability >= (8, 0):
        encoder = torch.bfloat16
    elif capability >= (7, 5):
        encoder = torch.float16
    transformer = torch.float32 if turbo and capability < (8, 0) else encoder
    return encoder, transformer, torch.float32 if turbo else transformer


def require_finite(tensors, stage):
    if not all(torch.isfinite(tensor).all().item() for tensor in tensors):
        raise FloatingPointError(f'{stage} · обнаружены NaN или Inf.')


def require_image_detail(image):
    if all(low == high for low, high in image.convert('RGB').getextrema()):
        raise ValueError('Модель вернула однотонное изображение.')


def peak_ram_bytes():
    if os.name == 'nt':
        import psutil
        return psutil.Process().memory_info().peak_wset
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def load_encoder(config_path, weights, dtype):
    import gguf
    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from transformers.modeling_gguf_pytorch_utils import get_gguf_hf_weights_map

    config = Qwen3Config.from_pretrained(config_path, local_files_only=True)
    with init_empty_weights():
        encoder = Qwen3ForCausalLM(config)
    mapping = get_gguf_hf_weights_map(encoder)
    parameters = dict(encoder.named_parameters())
    required = {key for key in parameters if key.startswith('model.')}
    reader = gguf.GGUFReader(weights)
    for tensor in reader.tensors:
        key = mapping.get(tensor.name)
        if key not in required:
            continue
        weight = torch.empty(parameters[key].shape, dtype=dtype, device='cpu')
        packed = tensor.data.reshape(-1, tensor.data.shape[-1])
        target = weight.reshape(-1, weight.shape[-1])
        if len(packed) != len(target):
            raise ValueError(f'Некорректный размер слоя Qwen3 {tensor.name}.')
        for offset in range(0, len(packed), 512):
            decoded = gguf.dequantize(packed[offset:offset + 512], tensor.tensor_type)
            target[offset:offset + len(decoded)].copy_(torch.from_numpy(decoded.copy()))
        set_module_tensor_to_device(encoder, key, 'cpu', value=weight, dtype=dtype)
        required.remove(key)
    if required:
        raise ValueError(f'В энкодере Qwen3 отсутствуют веса: {", ".join(sorted(required)[:5])}.')
    encoder.tie_weights()
    return encoder.eval()


def load_pipeline(job_dir, model_dir, job, profile, report):
    from accelerate import cpu_offload
    from diffusers import (AutoencoderKL, AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler, Flux2KleinPipeline,
                           Flux2Transformer2DModel, GGUFQuantizationConfig, ZImagePipeline, ZImageTransformer2DModel)
    from transformers import AutoTokenizer

    turbo = job['engine'] == 'Z-Image Turbo'
    encoder_dtype, dtype, vae_dtype = precisions(torch.cuda.get_device_capability(), turbo)
    device = torch.device('cuda', torch.cuda.current_device())
    pipeline_class = ZImagePipeline if turbo else Flux2KleinPipeline
    pipeline_options = {} if turbo else {'is_distilled': True}
    transformer_class = ZImageTransformer2DModel if turbo else Flux2Transformer2DModel
    vae_class = AutoencoderKL if turbo else AutoencoderKLFlux2
    encoder_path = job['gguf']['encoder']
    profile.update(weights_format='GGUF Q4_K_M', dtype=str(dtype), encoder_dtype=str(encoder_dtype),
                   vae_dtype=str(vae_dtype), guidance_scale=0.0 if turbo else 1.0)
    report(f'Загрузка текстового энкодера ({encoder_dtype})', 0, 0.02)
    start = time.perf_counter()
    encoder = load_encoder(model_dir / 'text_encoder', encoder_path, encoder_dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_dir / 'tokenizer', local_files_only=True)
    encoder_pipe = pipeline_class(scheduler=None, vae=None, transformer=None, tokenizer=tokenizer,
                                  text_encoder=cpu_offload(encoder.model if turbo else encoder, device), **pipeline_options)
    encoder_load = time.perf_counter() - start
    start = time.perf_counter()
    prompts = {}
    for index, image in enumerate(job['images']):
        if (job_dir / f'skip-{index}').exists():
            continue
        prompt = image['effective_prompt']
        if prompt not in prompts:
            report('Кодирование промпта', index, 0.07)
            options = {'do_classifier_free_guidance': False} if turbo else {}
            embeddings, _ = encoder_pipe.encode_prompt(prompt, device=device, **options)
            require_finite(embeddings if turbo else [embeddings], 'Энкодер Qwen3')
            prompts[prompt] = ([tensor.to('cpu', dtype=dtype) for tensor in embeddings] if turbo
                               else embeddings.to('cpu', dtype=dtype))
    profile.update(encoder_load_s=encoder_load, prompt_encode_s=time.perf_counter() - start)
    del encoder_pipe, encoder, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    if not prompts:
        return None, prompts

    report(f'Загрузка трансформера и VAE ({dtype})', 0, 0.1)
    start = time.perf_counter()
    transformer = transformer_class.from_single_file(
        str(model_dir / job['gguf']['transformer']), config=str(model_dir / 'transformer'), torch_dtype=dtype,
        quantization_config=GGUFQuantizationConfig(compute_dtype=dtype), local_files_only=True,
    )
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(model_dir / 'scheduler', local_files_only=True)
    vae = vae_class.from_pretrained(model_dir / 'vae', torch_dtype=vae_dtype, local_files_only=True, use_safetensors=True)
    pipeline = pipeline_class(scheduler=scheduler, vae=vae, text_encoder=None, tokenizer=None, transformer=transformer,
                              **pipeline_options)
    free, total = torch.cuda.mem_get_info(device)
    if total <= 8 * 1024**3 or free < 6 * 1024**3:
        # GGUFParameter must retain quant_type during transfers. Accelerate's meta-device path discards it.
        transformer.enable_group_offload(onload_device=device, offload_device=torch.device('cpu'),
                                         offload_type='block_level', num_blocks_per_group=1)
        vae.to(device)
        profile['offload'] = 'block_level'
    else:
        pipeline.to(device)
        profile['offload'] = 'gpu'
    profile['pipeline_setup_s'] = encoder_load + time.perf_counter() - start
    return pipeline, prompts


def decode_turbo(pipeline, latents):
    vae = pipeline.vae
    latents = latents.float().div(vae.config.scaling_factor).add(vae.config.shift_factor)
    pixels = vae.decode(latents, return_dict=False)[0]
    require_finite([pixels], 'Декодирование VAE')
    return pipeline.image_processor.postprocess(pixels, output_type='pil')[0]
