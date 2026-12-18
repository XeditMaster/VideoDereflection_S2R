import argparse
import os
import sys

import torch


_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from videox_fun.pipeline import WanFunInpaintPipeline  # noqa: E402

import common  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(
        description="Remove reflection from a blended input video."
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
        "--stage1_lora",
        type=str,
        default="checkpoints/S2R-Removal_stage1_lora.safetensors",
        help="Path to the stage1 LoRA checkpoint to merge into the transformer.",
    )
    parser.add_argument(
        "--stage2_lora",
        type=str,
        default="checkpoints/S2R-Removal_stage2_lora.safetensors",
        help="Path to the stage2 LoRA checkpoint to merge into the transformer.",
    )
    parser.add_argument(
        "--input_path",
        type=str,
        required=True,
        help="Path to the blended input video (with reflection).",
    )
    parser.add_argument(
        "--out_path", type=str, required=True, help="Path to save the output video."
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
    parser.add_argument(
        "--video_length",
        type=str,
        default="default",
        help="Number of video frames or 'default' to use all (4n+1).",
    )
    parser.add_argument(
        "--sample_size",
        type=str,
        default="default",
        help="Output resolution preset or explicit size.",
    )
    parser.add_argument("--seed", type=int, default=43, help="Random seed.")
    
    parser.add_argument(
        "--guidance_scale", type=float, default=0.0, help="Classifier-free guidance scale."
    )
    parser.add_argument(
        "--num_inference_steps", type=int, default=1, help="Number of denoising steps."
    )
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
    parser.add_argument(
        "--prompt", type=str, default="remove reflection", help="Text prompt for the pipeline."
    )
    return parser.parse_args()


def build_pipeline(args, weight_dtype, device):
    config = common.load_config()
    sampler_name, shift = "Flow", 3

    args.base_model = common.resolve_base_model(args.base_model)

    transformer = common.get_transformer(args.base_model, config, weight_dtype)
    vae = common.get_vae(args.base_model, config, weight_dtype)
    tokenizer = common.get_tokenizer(args.base_model, config)
    text_encoder = common.get_text_encoder(args.base_model, config, weight_dtype)
    clip_image_encoder = common.get_clip_image_encoder(args.base_model, config, weight_dtype)
    scheduler = common.get_scheduler(sampler_name, config)

    pipeline = WanFunInpaintPipeline(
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
    # Both LoRA stages are merged with weight 1.0; mask_head / reflection_head
    # keys (if any) are dropped since deReflection only inpaints via the mask.
    for lora_path in (args.stage1_lora, args.stage2_lora):
        pipeline = common.set_pipeline_lora(
            pipeline, lora_path, 1.0, weight_dtype, device,
            drop_prefixes=("mask_head", "reflection_head"),
        )

    spatial_compression_ratio = vae.config.spatial_compression_ratio
    return pipeline, shift, spatial_compression_ratio


def main():
    args = parse_args()
    device = "cuda"
    weight_dtype = torch.bfloat16

    pipeline, shift, sr = build_pipeline(args, weight_dtype, device)

    ref_pv, sample_size, case_fps, mask, clip_image, vlen = \
        common.get_pixel_values(args.input_path, sr, args.video_length, args.sample_size)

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
            video=ref_pv,
            mask_video=mask,
            clip_image=clip_image,
            shift=shift,
        ).videos

    concat = torch.cat([ref_pv, sample], dim=-1)
    parent = os.path.dirname(args.out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    common.save_results(args.out_path, concat, vlen, case_fps)
    print(f"Save output to {args.out_path}")


if __name__ == "__main__":
    main()
