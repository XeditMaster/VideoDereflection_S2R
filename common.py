import os

import numpy as np
import torch
import torchvision.transforms as transforms
from decord import VideoReader, cpu
from diffusers import FlowMatchEulerDiscreteScheduler
from einops import rearrange
from omegaconf import OmegaConf
from PIL import Image

from videox_fun.models import (
    AutoencoderKLWan,
    AutoTokenizer,
    CLIPModel,
    WanT5EncoderModel,
    WanTransformer3DModel,
)
from videox_fun.utils.fm_solvers import FlowDPMSolverMultistepScheduler
from videox_fun.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
from videox_fun.utils.fp8_optimization import (
    convert_model_weight_to_float8,
    convert_weight_dtype_wrapper,
    replace_parameters_by_name,
)
from videox_fun.utils.lora_utils import merge_lora
from videox_fun.utils.utils import filter_kwargs, save_videos_grid


DEFAULT_BASE_MODEL_REPO = "alibaba-pai/Wan2.1-Fun-1.3B-InP"


def resolve_base_model(base_model):
    if base_model is None:
        base_model = DEFAULT_BASE_MODEL_REPO

    if os.path.isdir(base_model):
        return base_model

    from huggingface_hub import snapshot_download

    print(f"Downloading base model from HuggingFace: {base_model}")
    local_path = snapshot_download(repo_id=base_model)
    print(f"Base model cached at: {local_path}")
    return local_path


def load_config(config_path=None):
    if config_path is None:
        config_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "config/wan2.1/wan_civitai.yaml",
        )
    return OmegaConf.load(config_path)


def _load_state_dict(path):
    if path.endswith("safetensors"):
        from safetensors.torch import load_file

        state_dict = load_file(path)
    else:
        state_dict = torch.load(path, map_location="cpu")
    return state_dict["state_dict"] if "state_dict" in state_dict else state_dict


def get_transformer(model_name, config, weight_dtype, transformer_path=None,
                    sp_transformer_path=None, extra_in_channels=None):
    transformer = WanTransformer3DModel.from_pretrained(
        os.path.join(model_name, config["transformer_additional_kwargs"].get(
            "transformer_subpath", "transformer")),
        transformer_additional_kwargs=OmegaConf.to_container(
            config["transformer_additional_kwargs"]),
        low_cpu_mem_usage=True,
        torch_dtype=weight_dtype,
    )

    if extra_in_channels is not None:
        ori = transformer.patch_embedding
        new_in_channels = ori.in_channels + extra_in_channels
        transformer.patch_embedding = torch.nn.Conv3d(
            new_in_channels, ori.out_channels,
            kernel_size=ori.kernel_size, stride=ori.stride,
        )
        transformer.patch_embedding.weight.data[:, :ori.in_channels, ...] = \
            ori.weight.detach().clone()
        transformer.patch_embedding.bias.data = ori.bias.detach().clone()
        del ori

    for path in (transformer_path, sp_transformer_path):
        if path is None:
            continue
        print(f"From checkpoint: {path}")
        state_dict = _load_state_dict(path)
        m, u = transformer.load_state_dict(state_dict, strict=False)
        print(f"missing keys: {len(m)}, unexpected keys: {len(u)}")

    return transformer


def get_vae(model_name, config, weight_dtype, vae_path=None):
    vae = AutoencoderKLWan.from_pretrained(
        os.path.join(model_name, config["vae_kwargs"].get("vae_subpath", "vae")),
        additional_kwargs=OmegaConf.to_container(config["vae_kwargs"]),
    ).to(weight_dtype)
    if vae_path is not None:
        print(f"From checkpoint: {vae_path}")
        m, u = vae.load_state_dict(_load_state_dict(vae_path), strict=False)
        print(f"missing keys: {len(m)}, unexpected keys: {len(u)}")
    return vae


def get_tokenizer(model_name, config):
    return AutoTokenizer.from_pretrained(
        os.path.join(model_name, config["text_encoder_kwargs"].get(
            "tokenizer_subpath", "tokenizer")))


def get_text_encoder(model_name, config, weight_dtype):
    text_encoder = WanT5EncoderModel.from_pretrained(
        os.path.join(model_name, config["text_encoder_kwargs"].get(
            "text_encoder_subpath", "text_encoder")),
        additional_kwargs=OmegaConf.to_container(config["text_encoder_kwargs"]),
        low_cpu_mem_usage=True,
        torch_dtype=weight_dtype,
    )
    return text_encoder.eval()


def get_clip_image_encoder(model_name, config, weight_dtype):
    clip = CLIPModel.from_pretrained(
        os.path.join(model_name, config["image_encoder_kwargs"].get(
            "image_encoder_subpath", "image_encoder"))).to(weight_dtype)
    return clip.eval()


def get_scheduler(sampler_name, config):
    Scheduler = {
        "Flow": FlowMatchEulerDiscreteScheduler,
        "Flow_Unipc": FlowUniPCMultistepScheduler,
        "Flow_DPM++": FlowDPMSolverMultistepScheduler,
    }[sampler_name]
    if sampler_name in ("Flow_Unipc", "Flow_DPM++"):
        config["scheduler_kwargs"]["shift"] = 1
    return Scheduler(**filter_kwargs(
        Scheduler, OmegaConf.to_container(config["scheduler_kwargs"])))


def set_pipeline_gpu_mode(pipeline, transformer, weight_dtype,
                          gpu_memory_mode, device):
    if gpu_memory_mode == "sequential_cpu_offload":
        replace_parameters_by_name(transformer, ["modulation"], device=device)
        transformer.freqs = transformer.freqs.to(device=device)
        pipeline.enable_sequential_cpu_offload(device=device)
    elif gpu_memory_mode == "model_cpu_offload_and_qfloat8":
        convert_model_weight_to_float8(transformer, exclude_module_name=["modulation"],
                                       device=device)
        convert_weight_dtype_wrapper(transformer, weight_dtype)
        pipeline.enable_model_cpu_offload(device=device)
    elif gpu_memory_mode == "model_cpu_offload":
        pipeline.enable_model_cpu_offload(device=device)
    elif gpu_memory_mode == "model_full_load_and_qfloat8":
        convert_model_weight_to_float8(transformer, exclude_module_name=["modulation"],
                                       device=device)
        convert_weight_dtype_wrapper(transformer, weight_dtype)
        pipeline.to(device=device)
    else:
        pipeline.to(device=device)
    return pipeline


def set_pipeline_compile(pipeline, compile_dit):
    if compile_dit:
        for i in range(len(pipeline.transformer.blocks)):
            pipeline.transformer.blocks[i] = torch.compile(
                pipeline.transformer.blocks[i])
        print("Add Compile")
    return pipeline


def set_pipeline_lora(pipeline, lora_path, lora_weight, weight_dtype, device,
                      drop_prefixes=()):
    if lora_path is None:
        return pipeline
    from safetensors.torch import load_file

    state_dict = load_file(lora_path)
    if drop_prefixes:
        state_dict = {k: v for k, v in state_dict.items()
                      if not any(k.startswith(p) for p in drop_prefixes)}
    pipeline = merge_lora(pipeline, lora_path, lora_weight,
                          device=device, dtype=weight_dtype, state_dict=state_dict)
    print(f"Merge lora from: {lora_path}")
    return pipeline


def align_to_multiple(value, ratio):
    return int(value // ratio // 2) * ratio * 2


def get_pixel_values(case_path, spatial_compression_ratio, video_length,
                     sample_size, fixed_size=None):
    video_ext, image_ext = (".mp4", ".avi"), (".jpg", ".png")
    case_path_lower = case_path.lower()

    if case_path_lower.endswith(video_ext):
        vr = VideoReader(case_path, ctx=cpu(0))
        total_len = len(vr)
        if video_length == "default":
            n = (total_len - 1) // 4
            final_len = 4 * n + 1
            if final_len <= 0:
                raise ValueError(f"Video too short: total_len={total_len}")
            frame_idx = list(range(final_len))
            video_length = final_len
        else:
            video_length = int(video_length)
            frame_idx = list(range(total_len))
            frame_idx = frame_idx[:video_length] + frame_idx[-1:] * (
                video_length - len(frame_idx))
        frames = vr.get_batch(frame_idx).asnumpy()
        _, raw_h, raw_w, _ = frames.shape
        fps = vr.get_avg_fps()
    elif case_path_lower.endswith(image_ext):
        im = Image.open(case_path)
        raw_w, raw_h = im.size
        fps = None
        frames = np.expand_dims(np.array(im), axis=0)
        video_length = 1 if video_length == "default" else int(video_length)
    else:
        raise ValueError(f"Unsupported file: {case_path}")

    if fixed_size is not None:
        fixed_h, fixed_w = fixed_size
        scale = max(fixed_h / raw_h, fixed_w / raw_w)
        resize_size = (int(round(raw_h * scale)), int(round(raw_w * scale)))
        sample_size = (fixed_h, fixed_w)
    else:
        if sample_size == "default":
            sample_h = align_to_multiple(raw_h, spatial_compression_ratio)
            sample_w = align_to_multiple(raw_w, spatial_compression_ratio)
        else:
            if isinstance(sample_size, str):
                sample_h, sample_w = [int(s) for s in sample_size.split("x")]
            else:
                sample_h, sample_w = sample_size
            aspect_ratio = raw_h / raw_w
            max_area = sample_h * sample_w
            sample_h = (round(np.sqrt(max_area * aspect_ratio)) + 15) // 16 * 16
            sample_w = (round(np.sqrt(max_area / aspect_ratio)) + 15) // 16 * 16
        sample_size = (sample_h, sample_w)
        scale_h, scale_w = sample_h / raw_h, sample_w / raw_w
        resize_size = ((sample_h, int(raw_w * scale_h)) if scale_h > scale_w
                       else (int(raw_h * scale_w), sample_w))

    transform = transforms.Compose([
        transforms.Resize(resize_size, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(sample_size),
    ])

    pixel_values = transform(torch.from_numpy(frames).permute(0, 3, 1, 2))
    clip_image = Image.fromarray(pixel_values[0].permute(1, 2, 0).numpy())
    pixel_values = pixel_values / 255.0
    pixel_values = rearrange(pixel_values, "f c h w -> 1 c f h w")
    input_video_mask = torch.zeros_like(pixel_values[:, :1])

    return pixel_values, sample_size, fps, input_video_mask, clip_image, video_length


def save_results(save_path, sample, video_length, fps):
    parent = os.path.dirname(save_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    if video_length == 1:
        image = sample[0, :, 0].transpose(0, 1).transpose(1, 2)
        image = Image.fromarray((image * 255).numpy().astype(np.uint8))
        image.save(save_path)
    else:
        save_videos_grid(sample, save_path, fps=fps)


def get_train_task_name(transformer_path, lora_path):
    if transformer_path is not None:
        return os.path.basename(os.path.dirname(os.path.dirname(
            os.path.dirname(transformer_path))))
    if lora_path is not None:
        return os.path.basename(os.path.dirname(lora_path))
    raise ValueError("No transformer or lora path provided.")


def get_ckpt_name(transformer_path, lora_path):
    if transformer_path is not None:
        return os.path.basename(os.path.dirname(os.path.dirname(transformer_path)))
    if lora_path is not None:
        return os.path.splitext(os.path.basename(lora_path))[0]
    raise ValueError("No transformer or lora path provided.")
