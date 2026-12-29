"""Standalone LaMa Manga inpainting runner for the isolated Torch environment.

Loads the Big-LaMa FFCResNetGenerator from the lama-manga SafeTensors file or
from a TorchScript checkpoint such as anime-manga-big-lama.pt. Only masked
pixels change. This file must not import the Folirina package.
"""
import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn


class FourierUnit(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv_layer = nn.Conv2d(channels * 2, channels * 2, 1, bias=False)
        self.bn = nn.BatchNorm2d(channels * 2)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        b, _, h, w = x.shape
        spectrum = torch.fft.rfftn(x, dim=(-2, -1), norm="ortho")
        spectrum = torch.stack((spectrum.real, spectrum.imag), dim=-1).permute(0, 1, 4, 2, 3).contiguous()
        spectrum = spectrum.view(b, -1, *spectrum.shape[3:])
        spectrum = self.relu(self.bn(self.conv_layer(spectrum)))
        spectrum = spectrum.view(b, -1, 2, *spectrum.shape[2:]).permute(0, 1, 3, 4, 2).contiguous()
        spectrum = torch.complex(spectrum[..., 0], spectrum[..., 1])
        return torch.fft.irfftn(spectrum, s=(h, w), dim=(-2, -1), norm="ortho")


class SpectralTransform(nn.Module):
    def __init__(self, channels):
        super().__init__()
        half = channels // 2
        self.conv1 = nn.Sequential(nn.Conv2d(channels, half, 1, bias=False), nn.BatchNorm2d(half), nn.ReLU(inplace=True))
        self.fu = FourierUnit(half)
        self.conv2 = nn.Conv2d(half, channels, 1, bias=False)

    def forward(self, x):
        x = self.conv1(x)
        return self.conv2(x + self.fu(x))


class FFC(nn.Module):
    def __init__(self, cin, cout, kernel, ratio_in, ratio_out, stride=1, padding=0):
        super().__init__()
        in_g = int(cin * ratio_in)
        in_l = cin - in_g
        self.out_g = int(cout * ratio_out)
        out_l = cout - self.out_g

        def conv(a, b):
            if a == 0 or b == 0:
                return nn.Identity()
            return nn.Conv2d(a, b, kernel, stride, padding, bias=False, padding_mode="reflect")

        self.convl2l = conv(in_l, out_l)
        self.convl2g = conv(in_l, self.out_g)
        self.convg2l = conv(in_g, out_l)
        self.convg2g = SpectralTransform(in_g) if in_g and self.out_g else nn.Identity()

    def forward(self, x):
        x_l, x_g = x if isinstance(x, tuple) else (x, 0)
        out_l = self.convl2l(x_l) + self.convg2l(x_g) if isinstance(x_g, torch.Tensor) else self.convl2l(x_l)
        if not self.out_g:
            return out_l, 0
        out_g = self.convl2g(x_l)
        if isinstance(x_g, torch.Tensor):
            out_g = out_g + self.convg2g(x_g)
        return out_l, out_g


class FFC_BN_ACT(nn.Module):
    def __init__(self, cin, cout, kernel, ratio_in, ratio_out, stride=1, padding=0):
        super().__init__()
        self.ffc = FFC(cin, cout, kernel, ratio_in, ratio_out, stride, padding)
        g = self.ffc.out_g
        self.bn_l = nn.BatchNorm2d(cout - g)
        self.bn_g = nn.BatchNorm2d(g) if g else nn.Identity()
        self.act_l = nn.ReLU(inplace=True)
        self.act_g = nn.ReLU(inplace=True) if g else nn.Identity()

    def forward(self, x):
        x_l, x_g = self.ffc(x)
        return self.act_l(self.bn_l(x_l)), self.act_g(self.bn_g(x_g))


class FFCResnetBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv1 = FFC_BN_ACT(dim, dim, 3, 0.75, 0.75, padding=1)
        self.conv2 = FFC_BN_ACT(dim, dim, 3, 0.75, 0.75, padding=1)

    def forward(self, x):
        x_l, x_g = x
        o_l, o_g = self.conv2(self.conv1(x))
        return x_l + o_l, x_g + o_g


class ConcatTupleLayer(nn.Module):
    def forward(self, x):
        return torch.cat(x, dim=1)


class FFCResNetGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        layers = [nn.ReflectionPad2d(3), FFC_BN_ACT(4, 64, 7, 0, 0)]
        for i in range(3):
            mult = 2 ** i
            layers.append(FFC_BN_ACT(64 * mult, 128 * mult, 3, 0, 0.75 if i == 2 else 0, stride=2, padding=1))
        layers += [FFCResnetBlock(512) for _ in range(18)]
        layers.append(ConcatTupleLayer())
        for i in range(3):
            mult = 2 ** (3 - i)
            layers += [nn.ConvTranspose2d(64 * mult, 32 * mult, 3, stride=2, padding=1, output_padding=1),
                       nn.BatchNorm2d(32 * mult), nn.ReLU(inplace=True)]
        layers += [nn.ReflectionPad2d(3), nn.Conv2d(64, 3, 7), nn.Sigmoid()]
        self.model = nn.Sequential(*layers)

    def forward(self, image, mask):
        masked = image * (1 - mask)
        predicted = self.model(torch.cat([masked, mask], dim=1))
        return mask * predicted + (1 - mask) * image


def load_model(weights, device):
    path = Path(weights)
    if path.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file
        state = load_file(str(path))
        for prefix in ("model.generator.", "generator."):
            if state and all(k.startswith(prefix) for k in state):
                state = {k[len(prefix):]: v for k, v in state.items()}
                break
        model = FFCResNetGenerator()
        model.load_state_dict(state, strict=True)
    else:
        model = torch.jit.load(str(path), map_location="cpu")
    return model.eval().to(device)


def pick_device(name):
    if name and name != "auto":
        return name
    override = os.environ.get("MHD_VISION_DEVICE", "").strip().lower()
    if override in ("cpu", "cuda", "mps"):
        return override
    if torch.cuda.is_available():
        return "cuda"
    # Fourier layers are most reliable on CPU on Apple silicon.
    return "cpu"


def read(path, flags):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), flags)
    if image is None:
        raise ValueError(f"cannot read {path}")
    return image


def regions(mask, margin):
    """Group nearby masked components into crops with surrounding context."""
    h, w = mask.shape
    reach = max(8, margin // 2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * reach + 1, 2 * reach + 1))
    grouped = cv2.dilate(mask.astype(np.uint8), kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)
    for index in range(1, count):
        x, y, bw, bh = (int(v) for v in stats[index, :4])
        own = (labels[y:y + bh, x:x + bw] == index) & mask[y:y + bh, x:x + bw]
        ys, xs = np.nonzero(own)
        if not len(ys):
            continue
        y0, y1 = max(0, y + int(ys.min()) - margin), min(h, y + int(ys.max()) + 1 + margin)
        x0, x1 = max(0, x + int(xs.min()) - margin), min(w, x + int(xs.max()) + 1 + margin)
        local = np.zeros((y1 - y0, x1 - x0), bool)
        local[y - y0:y - y0 + bh, x - x0:x - x0 + bw] = own
        yield (y0, y1, x0, x1), local


@torch.inference_mode()
def inpaint_crop(model, rgb, mask, device, max_side=1024):
    h, w = mask.shape
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        size = (max(8, round(w * scale)), max(8, round(h * scale)))
        small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        small_mask = cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_AREA) > 0
        small_mask = cv2.dilate(small_mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    else:
        small, small_mask = rgb, mask
    sh, sw = small_mask.shape
    ph, pw = (-sh) % 8, (-sw) % 8
    image = np.pad(small, ((0, ph), (0, pw), (0, 0)), mode="symmetric")
    hole = np.pad(small_mask, ((0, ph), (0, pw)), mode="symmetric")
    x = torch.from_numpy(image).permute(2, 0, 1)[None].float().div(255).to(device)
    m = torch.from_numpy(hole.astype(np.float32))[None, None].to(device)
    out = model(x, m)[0].permute(1, 2, 0).float().cpu().numpy()[:sh, :sw]
    out = np.clip(np.rint(out * 255), 0, 255).astype(np.uint8)
    if scale < 1.0:
        out = cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="LaMa Manga inpainting")
    parser.add_argument("--input", required=True)
    parser.add_argument("--mask", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--crop-margin", type=int, default=128)
    args = parser.parse_args(argv)

    bgr = read(args.input, cv2.IMREAD_COLOR)
    mask = read(args.mask, cv2.IMREAD_GRAYSCALE) > 127
    if mask.shape != bgr.shape[:2]:
        raise ValueError(f"mask shape {mask.shape} does not match image {bgr.shape[:2]}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    device = pick_device(args.device)
    model = load_model(args.weights, device)
    result = rgb.copy()
    crops = 0
    for (y0, y1, x0, x1), local in regions(mask, max(16, args.crop_margin)):
        filled = inpaint_crop(model, rgb[y0:y1, x0:x1], mask[y0:y1, x0:x1], device)
        result[y0:y1, x0:x1][local] = filled[local]
        crops += 1
    ok, encoded = cv2.imencode(".png", cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("cannot encode output")
    encoded.tofile(args.output)
    print(f"real_inference=True device={device} crops={crops} masked_pixels={int(mask.sum())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
