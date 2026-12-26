#!/usr/bin/env python3
"""Local inference runner for the mayocream/lama-manga checkpoint.

The generator implements the LaMa FFCResNetGenerator inference architecture
from https://github.com/advimman/lama (Apache-2.0; see licenses/). It implements only the
inference configuration used by this checkpoint (no discriminator, training
pipeline, spatial transforms, or optional LFU/SE branches).

CLI contract: --input IMAGE --mask MASK --output IMAGE --weights CHECKPOINT
White mask pixels are replaced; pixels outside the mask remain byte-identical.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import os

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F


def _is_tensor(value) -> bool:
    return torch.is_tensor(value)


class FourierUnit(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, *, fft_norm: str = "ortho"):
        super().__init__()
        self.conv_layer = nn.Conv2d(in_channels * 2, out_channels * 2, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels * 2)
        self.relu = nn.ReLU(inplace=True)
        self.fft_norm = fft_norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        spectrum = torch.fft.rfftn(x, dim=(-2, -1), norm=self.fft_norm)
        spectrum = torch.stack((spectrum.real, spectrum.imag), dim=-1)
        spectrum = spectrum.permute(0, 1, 4, 2, 3).contiguous()
        spectrum = spectrum.view(batch, -1, *spectrum.shape[3:])
        spectrum = self.relu(self.bn(self.conv_layer(spectrum)))
        spectrum = spectrum.view(batch, -1, 2, *spectrum.shape[2:])
        spectrum = spectrum.permute(0, 1, 3, 4, 2).contiguous()
        spectrum = torch.complex(spectrum[..., 0], spectrum[..., 1])
        return torch.fft.irfftn(spectrum, s=x.shape[-2:], dim=(-2, -1), norm=self.fft_norm)


class SpectralTransform(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        inner = out_channels // 2
        self.downsample = nn.Identity()
        self.stride = 1
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, inner, 1, bias=False),
            nn.BatchNorm2d(inner),
            nn.ReLU(inplace=True),
        )
        self.fu = FourierUnit(inner, inner)
        self.enable_lfu = False
        self.conv2 = nn.Conv2d(inner, out_channels, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(self.downsample(x))
        return self.conv2(x + self.fu(x))


class FastFourierConv(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int,
        ratio_gin: float, ratio_gout: float, *, stride: int = 1,
        padding: int = 0, dilation: int = 1, bias: bool = False,
        enable_lfu: bool = False, padding_type: str = "reflect",
    ):
        super().__init__()
        in_global = int(in_channels * ratio_gin)
        in_local = in_channels - in_global
        out_global = int(out_channels * ratio_gout)
        out_local = out_channels - out_global
        self.ratio_gin = ratio_gin
        self.ratio_gout = ratio_gout
        self.global_in_num = in_global
        conv = nn.Conv2d
        identity = nn.Identity
        common = (kernel_size, stride, padding, dilation, 1, bias)
        kwargs = {"padding_mode": padding_type}
        self.convl2l = identity() if in_local == 0 or out_local == 0 else conv(in_local, out_local, *common, **kwargs)
        self.convl2g = identity() if in_local == 0 or out_global == 0 else conv(in_local, out_global, *common, **kwargs)
        self.convg2l = identity() if in_global == 0 or out_local == 0 else conv(in_global, out_local, *common, **kwargs)
        self.convg2g = (
            identity() if in_global == 0 or out_global == 0
            else SpectralTransform(in_global, out_global)
        )

    def forward(self, value):
        x_local, x_global = value if isinstance(value, tuple) else (value, 0)
        out_local = 0
        out_global = 0
        if self.ratio_gout != 1:
            out_local = self.convl2l(x_local) + self.convg2l(x_global)
        if self.ratio_gout != 0:
            out_global = self.convl2g(x_local) + self.convg2g(x_global)
        return out_local, out_global


class FFCBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 ratio_gin: float, ratio_gout: float, *, stride: int = 1,
                 padding: int = 0, activation: bool = True, padding_type: str = "reflect"):
        super().__init__()
        self.ffc = FastFourierConv(
            in_channels, out_channels, kernel_size, ratio_gin, ratio_gout,
            stride=stride, padding=padding, padding_type=padding_type,
        )
        global_channels = int(out_channels * ratio_gout)
        self.bn_l = nn.Identity() if ratio_gout == 1 else nn.BatchNorm2d(out_channels - global_channels)
        self.bn_g = nn.Identity() if ratio_gout == 0 else nn.BatchNorm2d(global_channels)
        self.act_l = nn.Identity() if ratio_gout == 1 or not activation else nn.ReLU(inplace=True)
        self.act_g = nn.Identity() if ratio_gout == 0 or not activation else nn.ReLU(inplace=True)

    def forward(self, x):
        x_local, x_global = self.ffc(x)
        return self.act_l(self.bn_l(x_local)), self.act_g(self.bn_g(x_global))


class FFCResidualBlock(nn.Module):
    def __init__(self, channels: int, ratio_g: float = 0.75):
        super().__init__()
        self.conv1 = FFCBlock(channels, channels, 3, ratio_g, ratio_g, padding=1)
        self.conv2 = FFCBlock(channels, channels, 3, ratio_g, ratio_g, padding=1)

    def forward(self, x):
        x_local, x_global = x if isinstance(x, tuple) else (x, 0)
        identity_local, identity_global = x_local, x_global
        x_local, x_global = self.conv1((x_local, x_global))
        x_local, x_global = self.conv2((x_local, x_global))
        return identity_local + x_local, identity_global + x_global


class ConcatTuple(nn.Module):
    def forward(self, x):
        x_local, x_global = x
        return x_local if not _is_tensor(x_global) else torch.cat((x_local, x_global), dim=1)


class LamaMangaGenerator(nn.Module):
    """Big-LaMa FFCResNetGenerator configured for lama-manga.safetensors."""
    def __init__(self):
        super().__init__()
        layers: list[nn.Module] = [
            nn.ReflectionPad2d(3),
            FFCBlock(4, 64, 7, 0.0, 0.0, padding=0),
        ]
        channels = 64
        for index in range(3):
            out_channels = channels * 2
            ratio_out = 0.75 if index == 2 else 0.0
            layers.append(FFCBlock(
                channels, out_channels, 3, 0.0, ratio_out,
                stride=2, padding=1,
            ))
            channels = out_channels
        for _ in range(18):
            layers.append(FFCResidualBlock(channels, 0.75))
        layers.append(ConcatTuple())
        for _ in range(3):
            layers.extend((
                nn.ConvTranspose2d(channels, channels // 2, 3, stride=2, padding=1, output_padding=1),
                nn.BatchNorm2d(channels // 2),
                nn.ReLU(inplace=True),
            ))
            channels //= 2
        layers.extend((nn.ReflectionPad2d(3), nn.Conv2d(64, 3, 7), nn.Sigmoid()))
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def _resolve_device(value: str) -> torch.device:
    if value == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if value == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Torch MPS is unavailable in the selected runtime")
    if value.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("Torch CUDA is unavailable in the selected runtime")
    return torch.device(value)


def _fits_native_window(rect):
    x1, y1, x2, y2 = rect
    return max(x2-x1, y2-y1) <= 1024 and (x2-x1)*(y2-y1) <= 600_000


def _mask_windows(mask: np.ndarray, margin: int) -> list[tuple[int, int, int, int]]:
    count, _labels, stats, _centroids = cv2_connected_components(mask)
    height, width = mask.shape
    windows = []
    for x, y, w, h, area in stats[1:count]:
        if int(area) <= 0:
            continue
        windows.append((max(0, int(x) - margin), max(0, int(y) - margin),
                        min(width, int(x + w) + margin), min(height, int(y + h) + margin)))
    merged: list[tuple[int, int, int, int]] = []
    for current in sorted(windows):
        changed = True
        while changed:
            changed = False
            for i, other in enumerate(merged):
                if current[0] <= other[2] and other[0] <= current[2] and current[1] <= other[3] and other[1] <= current[3]:
                    union = (min(current[0], other[0]), min(current[1], other[1]),
                             max(current[2], other[2]), max(current[3], other[3]))
                    # Nearby, disconnected bubbles must not grow a single
                    # native window beyond the backend's memory budget.
                    if not _fits_native_window(union):
                        continue
                    current = union
                    merged.pop(i)
                    changed = True
                    break
        merged.append(current)
    return sorted(merged)


def cv2_connected_components(mask: np.ndarray):
    # Keep OpenCV an optional accelerator for connected-component extraction.
    try:
        import cv2
    except ImportError:
        from scipy import ndimage
        labels, count = ndimage.label(mask > 0)
        objects = ndimage.find_objects(labels)
        stats = [(0, 0, 0, 0, 0)]
        for slices in objects:
            if slices is None:
                continue
            y_slice, x_slice = slices
            stats.append((x_slice.start, y_slice.start, x_slice.stop-x_slice.start,
                          y_slice.stop-y_slice.start, int(np.count_nonzero(labels[slices]))))
        return len(stats), labels, np.asarray(stats), np.empty((len(stats), 2))
    return cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)


def _infer_window(model: nn.Module, image: np.ndarray, mask: np.ndarray, device: torch.device, *, torchscript: bool = False) -> np.ndarray:
    height, width = image.shape[:2]
    image_tensor = torch.from_numpy(image.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
    mask_tensor = torch.from_numpy((mask > 0).astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
    pad_h = (8 - height % 8) % 8
    pad_w = (8 - width % 8) % 8
    if pad_h or pad_w:
        # Context windows are normally large; replicate is safe for narrow edge crops.
        pad_mode = "reflect" if height > pad_h and width > pad_w and height > 1 and width > 1 else "replicate"
        image_tensor = F.pad(image_tensor, (0, pad_w, 0, pad_h), mode=pad_mode)
        mask_tensor = F.pad(mask_tensor, (0, pad_w, 0, pad_h), mode=pad_mode)
    model_input = torch.cat((image_tensor * (1.0 - mask_tensor), mask_tensor), dim=1)
    with torch.inference_mode():
        predicted = model(image_tensor * (1.0 - mask_tensor), mask_tensor) if torchscript else model(model_input)
        if predicted.shape != image_tensor.shape or not torch.isfinite(predicted).all():
            raise RuntimeError("Invalid LaMa prediction")
        predicted = predicted.clamp(0.0, 1.0)
        composed = mask_tensor * predicted + (1.0 - mask_tensor) * image_tensor
    output = composed[0, :, :height, :width].permute(1, 2, 0).cpu().numpy()
    return np.round(output * 255.0).clip(0, 255).astype(np.uint8)


def _infer_bounded_window(model, image, mask, device, *, torchscript=False):
    """Keep native inference for ordinary crops; retain global context for
    a large connected stroke. A bounded proxy is preferable to splitting a
    fully masked interior into contextless tiles. Commit stays at native size.
    """
    height, width = mask.shape
    if not np.any(mask) or mask.all():
        raise ValueError("LaMa requires unmasked context")
    if _fits_native_window((0, 0, width, height)):
        return _infer_window(model, image, mask, device, torchscript=torchscript), False
    # Wide/long strokes often have ample nearby context at native scale.
    # Overlap windows and blend only masked pixels, with no crop-edge seams.
    # Skip windows whose mask has no local unmasked context; the coherent
    # bounded global pass below handles those interiors instead.
    size, step, fade = 704, 512, 96
    def starts(n):
        return sorted(set([*range(0,max(1,n-size+1),step),max(0,n-size)]))
    total = np.zeros((height,width,3),np.float32)
    weights = np.zeros((height,width),np.float32)
    for y in starts(height):
        for x in starts(width):
            v,u = min(y+size,height),min(x+size,width)
            local = mask[y:v,x:u]>0
            if not local.any() or np.count_nonzero(~local) < max(64, .035*local.size):
                continue
            generated = _infer_window(model,image[y:v,x:u],local,device,torchscript=torchscript)
            # The page edge itself does not need a taper; only artificial
            # boundaries between tiles do.
            yy=np.ones(v-y,np.float32); xx=np.ones(u-x,np.float32)
            for axis,start,end,n in ((yy,y,v,height),(xx,x,u,width)):
                k=min(fade,len(axis))
                ramp=(np.arange(k,dtype=np.float32)+1)/(k+1)
                if start>0:axis[:k]*=ramp
                if end<n:axis[-k:]*=ramp[::-1]
            weight=yy[:,None]*xx[None,:]*local
            total[y:v,x:u]+=generated*weight[...,None]
            weights[y:v,x:u]+=weight
    native=(weights>0)&(mask>0)
    result=image.copy()
    if native.any():
        result[native]=np.uint8(np.rint(total[native]/weights[native,None]).clip(0,255))
    remaining=(mask>0)&~native
    if not remaining.any():
        return result, True
    del total
    # Account for 8-pixel tensor padding as well as the actual pixel budget.
    scale = min(1.0, 1016 / max(width, height), (580_000 / (width * height)) ** .5)
    new_w, new_h = max(1, int(width * scale)), max(1, int(height * scale))
    small_image = np.asarray(Image.fromarray(image).resize((new_w, new_h), Image.Resampling.LANCZOS))
    # Area projection is conservative: even a subpixel masked stroke survives.
    small_mask = np.asarray(Image.fromarray(np.uint8(mask > 0) * 255).resize(
        (new_w, new_h), Image.Resampling.BOX)) > 0
    if not small_mask.any() or small_mask.all():
        raise ValueError("Large LaMa mask has insufficient unmasked context")
    generated = _infer_window(model, small_image, small_mask, device, torchscript=torchscript)
    full = np.asarray(Image.fromarray(generated).resize((width, height), Image.Resampling.BICUBIC))
    result[remaining] = full[remaining]
    # In the transition to a contextless tile, taper native predictions
    # into the global prediction. Never blend the original masked content.
    if native.any():
        mix=np.clip(weights[native]/.35,0,1)[:,None]
        result[native]=np.uint8(np.rint(result[native]*mix+full[native]*(1-mix)).clip(0,255))
    return result, True


def run(input_path: Path, mask_path: Path, output_path: Path, weights_path: Path,
        *, device_name: str = "auto", crop_margin: int = 128) -> dict:
    if not weights_path.is_file():
        raise FileNotFoundError(f"LaMa Manga checkpoint not found: {weights_path}")
    scripted = weights_path.suffix.lower() == ".pt"
    device = _resolve_device(device_name)
    if scripted and device_name == "auto" and device.type == "mps":
        device = torch.device("cpu")  # FFT support on MPS is not assumed.
    if device.type == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    image = np.asarray(Image.open(input_path).convert("RGB"), dtype=np.uint8)
    mask = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8)
    if mask.shape != image.shape[:2]:
        raise ValueError(f"mask dimensions {mask.shape[::-1]} do not match image {image.shape[1::-1]}")
    binary = (mask >= 128).astype(np.uint8)
    if not np.any(binary):
        Image.fromarray(image, "RGB").save(output_path)
        return {"device": str(device), "windows": 0, "mask_pixels": 0}

    if scripted:
        model = torch.jit.load(str(weights_path), map_location=device).eval()
    elif weights_path.suffix.lower() == ".safetensors":
        model = LamaMangaGenerator()
        state = load_file(str(weights_path), device="cpu")
        model.load_state_dict(state, strict=True)
        model.eval().to(device)
    else:
        raise ValueError("Unsupported LaMa checkpoint format")

    result = image.copy()
    windows = _mask_windows(binary, max(0, int(crop_margin)))
    count, labels, boxes, _ = cv2_connected_components(binary)
    owners = np.full(count, -1, dtype=np.int32)
    for i, (x1, y1, x2, y2) in enumerate(windows):
        inside = ((boxes[:,0]>=x1) & (boxes[:,1]>=y1) &
                  (boxes[:,0]+boxes[:,2]<=x2) & (boxes[:,1]+boxes[:,3]<=y2))
        inside[0]=False
        owners[inside & (owners<0)]=i
    if np.any(owners[1:]<0):
        raise RuntimeError("No complete LaMa window for a reviewed ink component")
    remaining = binary.copy()
    used_windows=0
    bounded_windows=0
    for i,(x1, y1, x2, y2) in enumerate(windows):
        owned=owners[labels[y1:y2,x1:x2]]==i
        if not np.any(owned):
            continue
        pending = remaining[y1:y2, x1:x2]
        crop_mask = pending.copy()
        crop = result[y1:y2, x1:x2]
        generated, bounded = _infer_bounded_window(model, crop, crop_mask, device, torchscript=scripted)
        bounded_windows += int(bounded)
        # Hard authority: model output is accepted only on the requested mask.
        result[y1:y2, x1:x2][owned] = generated[owned]
        pending[owned] = 0
        used_windows+=1

    if remaining.any():
        raise RuntimeError("LaMa left unprocessed pixels in the review mask")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(result, "RGB").save(output_path)
    return {"device": str(device), "windows": used_windows, "bounded_windows": bounded_windows, "mask_pixels": int(np.count_nonzero(binary)), "format": "torchscript" if scripted else "safetensors", "real_inference": True}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LaMa Manga masked inpainting sidecar")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--mask", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda", "cuda:0"))
    parser.add_argument("--crop-margin", type=int, default=128)
    args = parser.parse_args(argv)
    try:
        details = run(args.input, args.mask, args.output, args.weights,
                      device_name=args.device, crop_margin=args.crop_margin)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"LaMa Manga runner failed: {exc}", file=sys.stderr)
        return 2
    print("LaMa Manga inference complete: " + ", ".join(f"{k}={v}" for k, v in details.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
