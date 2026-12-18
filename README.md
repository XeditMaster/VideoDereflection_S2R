<div align="center">
  <h1>
  VideoDereflection_S2R (From Synthesis to Removal)
  </h1>

  <p>
  Official PyTorch code for <em>From Synthesis to Removal: Physics-Grounded Reflection Simulation and Diffusion-Based Video Dereflection</em>
  </p>

  <a href="https://arxiv.org/abs/2608.11562"><img src="https://img.shields.io/badge/arXiv-2608.11562-b31b1b" alt="arXiv"></a>
  <a href="https://codingwzp.github.io/VideoDereflection_S2R/" target='_blank'><img src="https://img.shields.io/badge/🐳-Project%20Page-blue"></a>
  <a href='https://huggingface.co/XeditMaster/VideoDereflection_S2R'><img src='https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-yellow'></a>
  <a href='https://huggingface.co/datasets/XeditMaster/S2R-Bench'><img src='https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-S2R--Bench-orange'></a>
  <a href="https://www.apache.org/licenses/LICENSE-2.0"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License"></a>

  ⭐ If S2R is helpful to your projects, please help star this repo. Thanks! 🤗
</div>

## News

* **`Dec. 18th, 2026`:** 🚀 Inference code and pretrained weights ([S2R-Synthesis](#1-s2r-synthesis-reflection-generation) & [S2R-Removal](#2-s2r-removal-reflection-removal)) are now available. 🎉

* **`Dec. 2nd, 2026`:** 🎉 Our paper has been accepted by **AAAI 2027**! 🎉

* **`Aug. 21st, 2026`:** 📦 [S2R-Bench](https://huggingface.co/datasets/XeditMaster/S2R-Bench) dataset is now available. 🎉

* **`Aug. 12th, 2026`:** We released our paper on [arXiv](https://arxiv.org/abs/2608.11562) and launched our [project page](https://codingwzp.github.io/VideoDereflection_S2R/).

## Overview

![overview](https://codingwzp.github.io/VideoDereflection_S2R/static/images/fig1_overview.jpg)

Videos captured through glass often contain reflections that degrade visual quality and interfere with downstream vision tasks. We present **S2R**, a closed-loop framework that unifies physics-grounded reflection simulation, diffusion-based video dereflection, and benchmark evaluation:

- **S2R-Synthesis (Reflection Generation)**: Generates realistic paired reflected and reflection-free videos by performing structure-space Physics-Grounded Augmentation (PGA — modeling glass roughness-induced blur, thickness-induced ghosting, reflectance variation, and partial coverage) and rendering photorealistic reflected videos with a trained video diffusion renderer.
- **S2R-Removal (Reflection Removal)**: The first diffusion-based video reflection removal model, initialized from Wan2.1-Fun-1.3B-InP and adapted via a two-stage strategy — **Stage I** performs reflection-aware latent adaptation with residual-derived intensity supervision, and **Stage II** applies one-step pixel-geometric refinement (reconstruction, structural, and depth consistency losses), recovering the clean transmission layer in a **single denoising step**.
- **S2R-Bench**: The first benchmark dedicated to video reflection removal, combining **S2R-Ref** (60 paired videos with clean ground truth) for full-reference quantitative evaluation and **S2R-Real** (50 in-the-wild videos) for real-world human perceptual evaluation.

## Results

For more visual results and qualitative comparisons, please visit our <a href="https://codingwzp.github.io/VideoDereflection_S2R/" target="_blank">project page</a>.

### S2R-Bench Video Results

| Method | S2R-Ref<br>PSNR ↑ | S2R-Ref<br>SSIM ↑ | S2R-Ref<br>TC ↑ | S2R-Real<br>Removal ↑ | S2R-Real<br>Preserv. ↑ | S2R-Real<br>TC ↑ | Efficiency<br>(ms/frame ↓) |
|---|---|---|---|---|---|---|---|
| DSRNet (ICCV'23) | 23.78 | 0.857 | 0.9546 | 0.163 | 0.785 | 0.9790 | 329.23 |
| DSIT (NeurIPS'24) | 24.06 | **0.870** | 0.9585 | 0.297 | 0.853 | 0.9781 | 241.05 |
| RDNet (CVPR'25) | 24.71 | **0.870** | 0.9564 | 0.175 | 0.867 | 0.9797 | 145.13 |
| DAI (AAAI'26)\* | — | — | — | 0.332 | 0.871 | 0.9777 | 217.27 |
| GenSIRR (CVPR'26) | 27.04 | 0.846 | 0.9648 | 0.654 | 0.831 | 0.9747 | 7214.94 |
| **S2R-Removal (Ours)** | **28.84** | 0.859 | **0.9740** | **0.787** | **0.980** | **0.9827** | **87.09** |

> \* DAI is excluded from S2R-Ref to avoid DRR data leakage. Per-frame inference time is measured at `832 × 480` resolution on an 81-frame video; our one-step model runs **~1.67× faster** than the next-best method. S2R-Removal also generalizes strongly to single-image reflection removal benchmarks (Real, SIR², and Nature); see the [paper](https://arxiv.org/abs/2608.11562) for full results.

## Dependencies and Installation

This directory is a self-contained package — it ships its own copy of the `videox_fun` library, so all inference scripts should be run directly from the repository root.

The code is tested with **Python 3.10**.

1. **Clone the repository**

   ```bash
   git clone https://github.com/XeditMaster/VideoDereflection_S2R.git
   cd VideoDereflection_S2R
   ```

2. **Create a Conda environment and install dependencies**

   ```bash
   conda create -n s2r python=3.10 -y
   conda activate s2r

   # install a CUDA 12.x build of PyTorch first (the models run on GPU;
   # requirements.txt defaults `torch` to the CPU build)
   pip install --upgrade pip
   pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124

   # install remaining Python dependencies
   pip install -r requirements.txt
   ```

   > **Note:** Use the PyTorch wheel index URL matching your CUDA driver (`cu121`, `cu124`, `cu126`, etc.).

3. **[Optional] Install FlashAttention**

   Both `flash-attn` and `sageattention` accelerate attention and are guarded by `try/except` in `videox_fun/models/attention_utils.py`; the code falls back to native PyTorch attention when they are absent.

   ```bash
   pip install packaging ninja psutil
   pip install flash-attn==2.8.3 --no-build-isolation
   ```

## Pretrained Weights

Download the pretrained weights and place them into `checkpoints/`:

- **Base model**: [alibaba-pai/Wan2.1-Fun-1.3B-InP](https://huggingface.co/alibaba-pai/Wan2.1-Fun-1.3B-InP) — automatically downloaded on first run via `huggingface_hub`, or pass a local directory via `--base_model`.
- **Our trained checkpoints**: [XeditMaster/VideoDereflection_S2R](https://huggingface.co/XeditMaster/VideoDereflection_S2R)

The files in `checkpoints/` are organized as follows:

```text
checkpoints/
├── S2R-Synthesis_model.safetensors
├── S2R-Removal_stage1_lora.safetensors
└── S2R-Removal_stage2_lora.safetensors
```

## Quick Test

Make sure you are in the repository root directory before running the commands below.

### 1. S2R-Synthesis (Reflection Generation)

Takes a transmission-layer video (`--t_video`) and a reflection-layer video (`--r_video`), extracts lineart conditions for both layers, optionally applies Physics-Grounded Augmentation (`--enable_PGA`), and synthesizes the blended video with realistic glass reflections.

```bash
python predict_genReflection.py \
    --transformer_path checkpoints/S2R-Synthesis_model.safetensors \
    --t_video example/genReflection/t.mp4 \
    --r_video example/genReflection/r.mp4 \
    --save_path out/genReflection_test.mp4 \
    --video_length 17 \
    --sample_size default \
    --enable_PGA
```

```text
Usage:

python predict_genReflection.py [options]

Some key options:
  --base_model            Pretrained Wan2.1-Fun-1.3B-InP local path or HF repo id (default: alibaba-pai/Wan2.1-Fun-1.3B-InP)
  --transformer_path      Path to the S2R-Synthesis transformer checkpoint (.safetensors)
  --t_video               Path to the transmission-layer input video
  --r_video               Path to the reflection-layer input video
  --save_path             Output video path (concatenates [reflection, transmission, condition, output])
  --video_length          Number of frames to sample (default: 17)
  --sample_size           'default' keeps input resolution, or explicit 'HxW' (e.g. 480x832, 1280x720)
  --num_inference_steps   Number of denoising steps (default: 4)
  --enable_PGA            Enable Physics-Grounded Augmentation (blur/roughness, shift/thickness, intensity/reflectance, crop/partial)
  --gpu_memory_mode       GPU memory strategy (default: model_full_load)
```

### 2. S2R-Removal (Reflection Removal)

Takes a reflection-contaminated video (`--input_path`) and predicts a temporally coherent reflection-free video (`--out_path`) in a single denoising step by sequentially merging the two-stage LoRA weights (`--stage1_lora`, `--stage2_lora`) into the Wan2.1-Fun-1.3B-InP transformer (each with weight `1.0`).

```bash
python predict_deReflection.py \
    --stage1_lora checkpoints/S2R-Removal_stage1_lora.safetensors \
    --stage2_lora checkpoints/S2R-Removal_stage2_lora.safetensors \
    --input_path example/deReflection/case_030.mp4 \
    --out_path out/deReflection_test.mp4 \
    --video_length default \
    --sample_size default
```

```text
Usage:

python predict_deReflection.py [options]

Some key options:
  --base_model            Pretrained Wan2.1-Fun-1.3B-InP local path or HF repo id (default: alibaba-pai/Wan2.1-Fun-1.3B-InP)
  --stage1_lora           Path to the Stage I reflection-aware LoRA checkpoint (.safetensors)
  --stage2_lora           Path to the Stage II pixel-geometric refinement LoRA checkpoint (.safetensors)
  --input_path            Path to the reflection-contaminated input video
  --out_path              Output video path (concatenates [input, output])
  --video_length          Number of frames to sample; 'default' uses all (4n+1) frames, or pass an integer (e.g. 49, 81)
  --sample_size           'default' keeps input resolution, or explicit 'HxW' (e.g. 480x832, 1280x720)
  --num_inference_steps   Number of denoising steps (default: 1)
  --gpu_memory_mode       GPU memory strategy (default: model_full_load)
```

**ATTENTION:**

1. The default `--gpu_memory_mode` is `model_full_load`. If you run on a GPU with limited VRAM (e.g., 16GB–24GB), you can switch `--gpu_memory_mode` to `model_cpu_offload`, `sequential_cpu_offload`, or one of the FP8 variants (`model_full_load_and_qfloat8` / `model_cpu_offload_and_qfloat8`).
2. You can further reduce GPU memory usage by passing a smaller `--sample_size` such as `480x832`.
3. Output videos are saved side-by-side for convenient comparison:
   - `predict_genReflection.py`: `[reflection, transmission, condition, output]`
   - `predict_deReflection.py`: `[input, output]`

## S2R-Bench Dataset

The **S2R-Bench** dataset can be downloaded from [XeditMaster/S2R-Bench](https://huggingface.co/datasets/XeditMaster/S2R-Bench).

```text
S2R-Bench/
├── S2R-Ref/
│   ├── blended/                 # 60 reflection-contaminated input videos
│   └── transmission_layer/      # 60 paired reflection-free ground-truth videos
└── S2R-Real/
    └── blended/                 # 50 in-the-wild reflection videos (no ground truth)
```

> **Note:** `S2R-Ref` is constructed from the **training split** of the [DRR](https://github.com/Abuuu122/Dereflection-Any-Image) dataset. Methods trained on DRR may have seen the underlying data during development; please interpret `S2R-Ref` results with this potential overlap in mind.

## Acknowledgement

Our work benefits from the following open-source projects, pretrained models, and datasets:

- [VideoX-Fun](https://github.com/aigc-apps/VideoX-Fun)
- [Wan2.1-Fun (alibaba-pai/Wan2.1-Fun-1.3B-InP)](https://huggingface.co/alibaba-pai/Wan2.1-Fun-1.3B-InP)
- [ControlNet Aux](https://github.com/huggingface/controlnet_aux)
- [FLUX.2](https://bfl.ai/blog/flux-2)
- [DRR (Dereflection-Any-Image)](https://github.com/Abuuu122/Dereflection-Any-Image)

This work uses the FLUX.2-klein-9B model (FLUX Non-Commercial License), the Ditto-1M, UltraVideo, OpenRR-1k, and OpenRR-5k datasets (CC BY-NC-SA 4.0), and the SIR² dataset (non-commercial purposes). The authors confirm that all uses of the above resources are strictly for academic research purposes and not for any commercial application.

## Citation

If you find our repo useful for your research, please consider citing our paper:

```bibtex
@inproceedings{wang2027s2r,
  title     = {From Synthesis to Removal: Physics-Grounded Reflection Simulation and Diffusion-Based Video Dereflection},
  author    = {Wang, Zepeng and Hu, Jiagao and Li, Fuhao and Chen, Yuxuan and Wang, Fei and Zhou, Daiguo},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
