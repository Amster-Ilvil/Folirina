"""RoMa V2 matching inside the isolated vision worker.

Adapted from KeeE-dor/manga-remake-ui scripts/koharu_layout.py at commit 04946e6.
Copyright (c) 2026 KeeE-dor / manga-remake-ui contributors. MIT.
Permission notice: third_party/manga-remake-ui-MIT.txt.
"""
from __future__ import annotations

import contextlib
import hashlib
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

_CACHE = {}


def _set_device(target):
    device = torch.device(target)
    for name, module in list(sys.modules.items()):
        if (name == "romav2" or name.startswith("romav2.")) and isinstance(getattr(module, "device", None), torch.device):
            module.device = device


def _release():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _load(weights, root, sha, device):
    key = (weights, root)
    if key in _CACHE:
        return _CACHE[key]
    digest = hashlib.sha256()
    with open(weights, "rb") as handle:
        for chunk in iter(lambda: handle.read(1048576), b""):
            digest.update(chunk)
    if digest.hexdigest().lower() != sha:
        raise ValueError("local_roma_hash_mismatch")
    lib = Path(root)
    sys.path.insert(0, str(lib / "roma" / "src"))
    from romav2 import RoMaV2
    _set_device(device)
    hub_load = torch.hub.load

    def local_backbone(*args, **kw):
        return hub_load(str(lib / "dino"), "dinov3_vitl16", source="local", pretrained=False)

    with patch.object(torch.hub, "load", local_backbone), patch.object(
        torch.hub, "load_state_dict_from_url",
        lambda *a, **kw: torch.load(weights, map_location="cpu", weights_only=True),
    ):
        model = RoMaV2(RoMaV2.Cfg(setting="base")).eval()
    _CACHE.clear()
    _CACHE[key] = model
    return model


def _match(model, base, top, device):
    model.to(device)
    _set_device(device)
    context = torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()) if device == "cuda" else contextlib.nullcontext()
    with torch.inference_mode(), context:
        pred = model.match(base.copy(), top.copy())
    return pred["warp_AB"].float().cpu().numpy().squeeze(), pred["overlap_AB"].float().cpu().numpy().squeeze()


def run(base, req, device):
    top = np.load(req["top"], allow_pickle=False)
    torch.set_float32_matmul_precision("highest")
    model = _load(req["weights"], req["root"], req["sha256"], device)
    try:
        try:
            warp, confidence = _match(model, base, top, device)
        except (RuntimeError, TypeError, NotImplementedError):
            if device != "mps":
                raise
            model.to("cpu")
            _set_device("cpu")
            _release()
            device = "cpu"
            warp, confidence = _match(model, base, top, device)
    finally:
        model.to("cpu")
        _set_device("cpu")
        _release()
    np.savez(req["output"], warp=warp, confidence=confidence)
    return {"device": device}


def unload():
    _CACHE.clear()
