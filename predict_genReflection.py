import argparse
import os
import random
import sys

import torch
import torch.nn.functional as F
from einops import rearrange


_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from videox_fun.pipeline.pipeline_wan_fun_inpaint import (
    WanFunInpaintPipeline_addReflection,
)
from videox_fun.utils.gen_condition import cal_lineart_standard_rgb

import common


def build_condition(reflection, transmission):
    def cond_func(pixel_values):
        pv = rearrange(pixel_values * 255.0, "b c f h w -> b f c h w")
        return cal_lineart_standard_rgb(None, pv)

    return cond_func(reflection), cond_func(transmission)


def apply_gaussian_blur(x, kernel_size, sigma):
    B, Fm, C, H, W = x.shape
    if kernel_size % 2 == 0:
        kernel_size += 1
    k = kernel_size // 2
    coords = torch.arange(-k, k + 1, device=x.device, dtype=x.dtype)
    grid = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    grid = grid / grid.sum()
    kernel = (grid[:, None] * grid[None, :]).view(1, 1, kernel_size, kernel_size).repeat(C, 1, 1, 1)
    return F.conv2d(x.view(B * Fm, C, H, W), kernel, padding=k, groups=C).view(B, Fm, C, H, W)


def apply_spatial_shift(x, shift_x, shift_y, weight=1.0):
    B, Fm, C, H, W = x.shape
    x_ = x.view(B * Fm, C, H, W)
    shifted = torch.zeros_like(x_)
    dst_x0, dst_x1 = max(0, shift_x), W + min(0, shift_x)
    dst_y0, dst_y1 = max(0, shift_y), H + min(0, shift_y)
    src_x0, src_x1 = max(0, -shift_x), W - max(0, shift_x)
    src_y0, src_y1 = max(0, -shift_y), H - max(0, shift_y)
    shifted[:, :, dst_y0:dst_y1, dst_x0:dst_x1] = \
        x_[:, :, src_y0:src_y1, src_x0:src_x1]
    return x + weight * shifted.view(B, Fm, C, H, W)


def apply_intensity_scale(x, scale, bias):
    return x * scale + bias


def apply_crop(x, num_boxes):
    B, Fm, C, H, W = x.shape
    mask = torch.zeros((H, W), device=x.device, dtype=x.dtype)
    for _ in range(num_boxes):
        x1 = torch.empty(1).uniform_(0, 1).item()
        y1 = torch.empty(1).uniform_(0, 1).item()
        x2 = torch.empty(1).uniform_(x1, 1).item()
        y2 = torch.empty(1).uniform_(y1, 1).item()
        x1p, x2p, y1p, y2p = int(W * x1), int(W * x2), int(H * y1), int(H * y2)
        if x1p < x2p and y1p < y2p:
            mask[y1p:y2p, x1p:x2p] = 1.0
    return x * mask.view(1, 1, 1, H, W).expand(B, Fm, C, H, W)


PGA_BLUR_SIGMA_RANGE = (5.0, 15.0)
PGA_BLUR_PROB = 0.5

PGA_SHIFT_RANGE = (-50, 50)
PGA_SHIFT_WEIGHT_RANGE = (0.3, 0.7)
PGA_SHIFT_PROB = 0.5

PGA_INTENSITY_SCALE_RANGE = (0.5, 2.5)
PGA_INTENSITY_BIAS_RANGE = (0.0, 0.15)
PGA_INTENSITY_PROB = 0.5

PGA_CROP_NUM_BOXES_RANGE = (3, 9)
PGA_CROP_PROB = 0.7

PGA_STATIC_REFLECTION_PROB = 0.1
PGA_STATIC_TRANSMISSION_PROB = 0.1


def _pga_sample_blur(rng):
    sigma = rng.uniform(*PGA_BLUR_SIGMA_RANGE)
    kernel_size = int(2 * round(3 * sigma) + 1)
    return {"kernel_size": kernel_size, "sigma": float(sigma)}


def _pga_sample_shift(rng):
    return {
        "shift_x": int(round(rng.uniform(*PGA_SHIFT_RANGE))),
        "shift_y": int(round(rng.uniform(*PGA_SHIFT_RANGE))),
        "weight": float(rng.uniform(*PGA_SHIFT_WEIGHT_RANGE)),
    }


def _pga_sample_intensity(rng):
    return {
        "scale": float(rng.uniform(*PGA_INTENSITY_SCALE_RANGE)),
        "bias": float(rng.uniform(*PGA_INTENSITY_BIAS_RANGE)),
    }


def _pga_sample_crop(rng):
    lo, hi = PGA_CROP_NUM_BOXES_RANGE
    return {"num_boxes": int(round(rng.uniform(lo, hi)))}


PGA_OPS = [
    ("blur", PGA_BLUR_PROB, _pga_sample_blur),
    ("shift", PGA_SHIFT_PROB, _pga_sample_shift),
    ("intensity", PGA_INTENSITY_PROB, _pga_sample_intensity),
    ("crop", PGA_CROP_PROB, _pga_sample_crop),
]

PGA_FUNCS = {
    "blur": apply_gaussian_blur,
    "shift": apply_spatial_shift,
    "intensity": apply_intensity_scale,
    "crop": apply_crop,
}


def sample_pga(rng):
    ops = []
    for name, prob, sampler in PGA_OPS:
        if rng.random() < prob:
            ops.append((name, sampler(rng)))
    return ops


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate a reflection video from transmission and reflection inputs."
    )
    parser.add_argument(
        "--base_model",
        type=str,
        default=common.DEFAULT_BASE_MODEL_REPO,
        help=(
            "Pretrained Wan2.1-Fun-InP base model: a local directory "
            "or a HuggingFace repo id (default: "
            f"{common.DEFAULT_BASE_MODEL_REPO}). Downloaded from "
            "HuggingFace on first use."
        ),
    )
    parser.add_argument(
        "--transformer_path",
        type=str,
        default="checkpoints/S2R-Synthesis_model.safetensors",
        help="Path to the custom reflection transformer checkpoint.",
    )
    parser.add_argument(
        "--t_video",
        type=str,
        required=True,
        help="Path to the transmission video.",
    )
    parser.add_argument(
        "--r_video",
        type=str,
        required=True,
        help="Path to the reflection video.",
    )
    parser.add_argument(
        "--negative_prompt",
        type=str,
        default=(
            "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，"
            "画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，"
            "残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，"
            "毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，"
            "三条腿，背景人很多，倒着走"
        ),
        help="Negative prompt for the diffusion pipeline.",
    )
    parser.add_argument("--video_length", type=int, default=17, help="Number of video frames.")
    parser.add_argument(
        "--sample_size",
        type=str,
        default="default",
        help="Output resolution preset or explicit size.",
    )
    parser.add_argument("--seed", type=int, default=43, help="Random seed.")
    parser.add_argument("--save_path", type=str, required=True, help="Path to save the output video.")
    parser.add_argument("--guidance_scale", type=float, default=0.0, help="Classifier-free guidance scale.")
    parser.add_argument("--num_inference_steps", type=int, default=4, help="Number of denoising steps.")
    parser.add_argument(
        "--gpu_memory_mode",
        type=str,
        default="model_full_load",
        choices=[
            "model_full_load",
            "model_full_load_and_qfloat8",
            "model_cpu_offload",
            "model_cpu_offload_and_qfloat8",
            "sequential_cpu_offload",
        ],
        help="GPU memory management strategy for the pipeline.",
    )
    parser.add_argument("--prompt", type=str, default="add reflection", help="Text prompt for the pipeline.")
    parser.add_argument(
        "--enable_PGA",
        action="store_true",
        help=(
            "Enable Physics-Grounded Augmentation (PGA): independently "
            "samples each PGA primitive (blur, spatial shift, intensity, "
            "and partial crop) using the paper's ranges and probabilities."
        ),
    )
    return parser.parse_args()


def build_pipeline(args, weight_dtype, device):
    config = common.load_config()
    sampler_name, shift = "Flow", 3

    args.base_model = common.resolve_base_model(args.base_model)

    transformer = common.get_transformer(
        args.base_model,
        config,
        weight_dtype,
        transformer_path=args.transformer_path,
        extra_in_channels=16,
    )
    vae = common.get_vae(args.base_model, config, weight_dtype)
    tokenizer = common.get_tokenizer(args.base_model, config)
    text_encoder = common.get_text_encoder(args.base_model, config, weight_dtype)
    clip_image_encoder = common.get_clip_image_encoder(args.base_model, config, weight_dtype)
    scheduler = common.get_scheduler(sampler_name, config)

    pipeline = WanFunInpaintPipeline_addReflection(
        transformer=transformer,
        vae=vae,
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        scheduler=scheduler,
        clip_image_encoder=clip_image_encoder,
    )
    pipeline = common.set_pipeline_gpu_mode(
        pipeline, transformer, weight_dtype, args.gpu_memory_mode, device
    )

    spatial_compression_ratio = vae.config.spatial_compression_ratio
    return pipeline, shift, spatial_compression_ratio


def prepare_condition(args, ref_pv, trans_pv):
    ref_cond, trans_cond = build_condition(ref_pv, trans_pv)

    aug_items = sample_pga(random) if args.enable_PGA else []

    for aug_type, params in aug_items:
        ref_cond = PGA_FUNCS[aug_type](ref_cond, **params)

    cond = (ref_cond + trans_cond).clamp(0, 1)
    cond = rearrange(cond, "b f c h w -> b c f h w").cpu()
    return cond


def main():
    args = parse_args()
    device = "cuda"
    weight_dtype = torch.bfloat16
    random.seed(args.seed)

    pipeline, shift, sr = build_pipeline(args, weight_dtype, device)

    trans_pv, sample_size, case_fps, mask, clip_image, vlen = \
        common.get_pixel_values(args.t_video, sr, args.video_length, args.sample_size)
    ref_pv, *_ = common.get_pixel_values(
        args.r_video, sr, vlen, args.sample_size, fixed_size=sample_size
    )

    cond = prepare_condition(args, ref_pv, trans_pv)

    generator = torch.Generator(device=device).manual_seed(args.seed)
    with torch.no_grad():
        sample = pipeline(
            prompt=args.prompt,
            num_frames=vlen,
            negative_prompt=args.negative_prompt,
            height=sample_size[0],
            width=sample_size[1],
            generator=generator,
            guidance_scale=args.guidance_scale,
            num_inference_steps=args.num_inference_steps,
            video=trans_pv,
            mask_video=mask,
            clip_image=clip_image,
            shift=shift,
            residual=False,
            condition=cond,
        ).videos

    concat = torch.cat([ref_pv, trans_pv, cond, sample], dim=-1)
    parent = os.path.dirname(args.save_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    common.save_results(args.save_path, concat, vlen, case_fps)
    print(f"Save output to {args.save_path}")


if __name__ == "__main__":
    main()
