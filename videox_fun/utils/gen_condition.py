import math

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from torchvision import transforms

# NOTE: The upstream `videox_fun/utils/gen_condition.py` additionally imports a
# set of `controlnet_aux` detector classes (CannyDetector, HEDdetector,
# LeresDetector, LineartDetector, LineartStandardDetector, NormalBaeDetector,
# PidiNetDetector) and ships a `__main__` demo block. Those detectors are only
# instantiated by the *caller* (see predict_genReflection.py, which imports
# HEDdetector / LineartDetector directly), never inside the condition functions
# kept here. The import has therefore been dropped so this module loads cleanly
# with controlnet_aux >= 0.0.7 (which does not export LineartStandardDetector).


@torch.no_grad()
def cal_hed_online(hed_model, pixel_values):
    B, T, C, H, W = pixel_values.shape
    assert C == 3
    device = next(hed_model.parameters()).device
    pixel_values = (
        rearrange(pixel_values, "b f c h w -> (b f) c h w").to(torch.float32).to(device)
    )
    # pixel_values must be in 0~255 in float32

    edges = hed_model(pixel_values)
    # pyramid to same resolution
    edges = [F.interpolate(e, (H, W), mode="bilinear") for e in edges]
    edges = torch.stack(edges, dim=2)
    edge = 1.0 / (1.0 + torch.exp(-torch.mean(edges, dim=2)))
    sketch = edge

    # thresh = 0.2
    # sketch = ((sketch.clip(thresh, 1) - thresh) / (1 - thresh)).clip(0, 1)
    sketch = sketch.clip(0, 1)
    sketch = rearrange(sketch, "(b f) c h w -> b f c h w", b=B)
    return sketch


@torch.no_grad()
def cal_lineart_standard(lineart_standard_model, pixel_values):
    B, T, C, H, W = pixel_values.shape
    assert C == 3
    pixel_values = rearrange(pixel_values, "b f c h w -> (b f) c h w").to(torch.float32)
    # pixel_values in 0~255 in float32 rgb
    guassian_sigma = 6.0
    intensity_threshold = 8
    ksize = math.ceil(6 * guassian_sigma - 1) | 1
    gaussian_blur = transforms.GaussianBlur(kernel_size=ksize, sigma=guassian_sigma)

    input_img = pixel_values
    blurred_image = gaussian_blur(input_img)
    intensity, _ = torch.min(blurred_image - input_img, dim=1, keepdim=True)
    intensity = intensity.clip(0, 255)
    intensity /= max(16, torch.median(intensity[intensity > intensity_threshold]))
    intensity *= 127
    intensity = intensity.clip(0, 255) / 255.0
    result = intensity

    result = result.clip(0, 1)
    result = rearrange(result, "(b f) c h w -> b f c h w", b=B)
    return result


@torch.no_grad()
def cal_lineart_standard_rgb(lineart_standard_model, pixel_values):
    B, T, C, H, W = pixel_values.shape
    assert C == 3
    pixel_values = rearrange(pixel_values, "b f c h w -> (b f) c h w").to(torch.float32)
    # pixel_values in 0~255 in float32 rgb
    guassian_sigma = 6.0
    intensity_threshold = 8
    ksize = math.ceil(6 * guassian_sigma - 1) | 1
    gaussian_blur = transforms.GaussianBlur(kernel_size=ksize, sigma=guassian_sigma)

    input_img = pixel_values
    blurred_image = gaussian_blur(input_img)
    intensity = blurred_image - input_img
    intensity = intensity.clip(0, 255)
    intensity /= max(16, torch.median(intensity[intensity > intensity_threshold]))
    intensity *= 127
    intensity = intensity.clip(0, 255) / 255.0
    result = intensity

    result = result.clip(0, 1)
    result = rearrange(result, "(b f) c h w -> b f c h w", b=B)
    return result


@torch.no_grad()
def cal_lineart_online(lineart_model, pixel_values):
    B, T, C, H, W = pixel_values.shape
    assert C == 3
    device = next(lineart_model.parameters()).device
    pixel_values = (
        rearrange(pixel_values, "b f c h w -> (b f) c h w").to(torch.float32).to(device)
    )
    # pixel_values in 0~255 in float32 rgb scale to 0~1
    pixel_values = pixel_values / 255.0

    input_img = pixel_values
    line = lineart_model(input_img)
    result = line

    result = 1.0 - result.clip(0, 1)
    result = rearrange(result, "(b f) c h w -> b f c h w", b=B)
    return result


@torch.no_grad()
def cal_leres_online(leres_model, pixel_values, mini_bs=None):
    B, T, C, H, W = pixel_values.shape
    assert C == 3
    device = next(leres_model.parameters()).device
    pixel_values = (
        rearrange(pixel_values, "b f c h w -> (b f) c h w").to(torch.float32).to(device)
    )
    # pixel_values in 0~255 in float32 rgb then transform it
    transform = transforms.Compose(
        [transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))],
    )

    input_img = transform(pixel_values)

    # resize to fit the model input
    new_h, new_w = float(H), float(W)
    new_h = int(np.round(new_h / 64.0)) * 64
    new_w = int(np.round(new_w / 64.0)) * 64
    input_img = F.interpolate(input_img, (new_h, new_w), mode="bilinear")

    N = input_img.shape[0]
    if mini_bs is None or mini_bs >= N:
        depth = leres_model.depth_model(input_img)
    else:
        depth_chunks = []
        for i in range(0, N, mini_bs):
            chunk = leres_model.depth_model(input_img[i : i + mini_bs])
            depth_chunks.append(chunk)
        depth = torch.cat(depth_chunks, dim=0)

    depth = F.interpolate(depth, (H, W), mode="bilinear")

    depth_min = depth.min()
    depth_max = depth.max()
    eps = torch.finfo(depth.dtype).eps
    normalized = (depth - depth_min) / (depth_max - depth_min + eps)

    result = torch.clamp(1.0 - normalized, 0.0, 1.0)

    result = rearrange(result, "(b f) c h w -> b f c h w", b=B)

    return result


@torch.no_grad()
def cal_normalbae_online(normalbae_model, pixel_values, mini_bs=None):
    """
    Args:
        pixel_values: (B, T, C, H, W), uint8 or float32 in [0, 255]

    Returns:
        normal_map: (B, T, 3, H, W), float32 in [0, 1]
    """

    B, T, C, H, W = pixel_values.shape
    assert C == 3

    device = next(normalbae_model.parameters()).device

    x = rearrange(pixel_values, "b t c h w -> (b t) c h w").to(device)

    x = x.float()

    x = x / 255.0

    norm = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )
    x = norm(x)

    new_h = int(np.round(H / 64.0)) * 64
    new_w = int(np.round(W / 64.0)) * 64

    x = F.interpolate(
        x,
        size=(new_h, new_w),
        mode="bilinear",
        align_corners=False,
    )

    N = x.shape[0]
    if mini_bs is None or mini_bs >= N:
        normal = normalbae_model(x)
        normal = normal[0][-1][:, :3]
    else:
        normal_chunks = []
        for i in range(0, N, mini_bs):
            out = normalbae_model(x[i : i + mini_bs])
            normal_chunks.append(out[0][-1][:, :3])
        normal = torch.cat(normal_chunks, dim=0)

    normal = (normal + 1.0) * 0.5
    normal = normal.clamp(0, 1)

    normal = F.interpolate(
        normal,
        size=(H, W),
        mode="bilinear",
        align_corners=True,
    )

    normal = rearrange(normal, "(b t) c h w -> b t c h w", b=B)

    return normal

