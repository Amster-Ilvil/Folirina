"""MR replacement detections from an already-installed local Koharu checkpoint.

This module never downloads weights. HighRes uses the manga-remake-ui letterbox
and class thresholds; 1152 native detections keep Folirina's loaded RF-DETR
masks and then apply the same MR grouping rules.
"""
from __future__ import annotations

import cv2
import numpy as np

MR_THRESHOLDS = (0.35, 0.40, 0.40, 0.50)
HIGHRES_SIDE = 1920


def _suppress_container(mask, existing):
    area = int(np.count_nonzero(mask))
    if area <= 0:
        return True
    for old in existing:
        inter = int(np.count_nonzero(mask & old))
        union = int(np.count_nonzero(mask | old))
        if union and inter > 0.72 * union:
            return True
    return False


def group_instance_masks(items, shape):
    """items: iterable of (class_id, score, mask_bool)."""
    h, w = shape
    groups = [[] for _ in range(4)]
    ordered = sorted(items, key=lambda row: -float(row[1]))
    for class_id, score, mask in ordered:
        k = int(class_id)
        if k < 0 or k > 3 or float(score) < MR_THRESHOLDS[k]:
            continue
        binary = np.asarray(mask, bool)
        if binary.shape != (h, w):
            binary = cv2.resize(binary.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        if not binary.any():
            continue
        if k in (2, 3) and _suppress_container(binary, groups[k]):
            continue
        groups[k].append(binary)
    return groups


def _letterbox_highres(rgb):
    h, w = rgb.shape[:2]
    scale = HIGHRES_SIDE / max(w, h)
    canvas = np.full((HIGHRES_SIDE, HIGHRES_SIDE, 3), 255, np.uint8)
    rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
    canvas[:rh, :rw] = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    return canvas


def detect_highres_groups(model, image_bgr, device, precision=None):
    import contextlib
    import torch
    try:
        from .mr_compat_compose import _postprocess_kept_masks
    except ImportError:
        from mr_compat_compose import _postprocess_kept_masks

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    canvas = _letterbox_highres(rgb)
    network = model.model.model.to(device)
    network.eval()

    def infer(target):
        x = torch.from_numpy(canvas).to(target).float() / 255
        x = ((x - x.new_tensor([.485, .456, .406])) / x.new_tensor([.229, .224, .225])).permute(2, 0, 1).unsqueeze(0)
        context = torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()) if target == "cuda" else contextlib.nullcontext()
        with torch.inference_mode(), context:
            return network(x)

    try:
        outputs = infer(device)
    except (RuntimeError, TypeError, NotImplementedError):
        if device != "mps":
            raise
        network.to("cpu")
        outputs = infer("cpu")
    scores, labels = outputs["pred_logits"][0].float().sigmoid().max(-1)
    masks = outputs["pred_masks"][0]
    if not torch.isfinite(scores).all() or not torch.isfinite(masks).all():
        raise ValueError("nonfinite prediction")
    scores_cpu, labels_cpu = scores.cpu().tolist(), labels.cpu().tolist()
    kept = [
        (labels_cpu[i], masks[i].float().squeeze().cpu().numpy())
        for i in scores.argsort(descending=True).cpu().tolist()
        if labels_cpu[i] < 4 and scores_cpu[i] >= MR_THRESHOLDS[labels_cpu[i]]
    ]
    del outputs, masks, scores, labels
    groups = [[] for _ in range(4)]
    for k, row in enumerate(_postprocess_kept_masks(kept, h, w)):
        for sub, (y0, y1, x0, x1) in row:
            full = np.zeros((h, w), bool)
            full[y0:y1, x0:x1] = sub
            groups[k].append(full)
    return groups


def detect_native_1152_groups(det, orig_shape, infer_shape):
    orig_h, orig_w = orig_shape
    infer_h, infer_w = infer_shape
    xyxy = np.asarray(getattr(det, "xyxy", []), dtype=np.float32)
    conf = np.asarray(getattr(det, "confidence", np.ones(len(xyxy))), dtype=np.float32)
    class_id = np.asarray(getattr(det, "class_id", np.zeros(len(xyxy))), dtype=np.int32)
    masks = getattr(det, "mask", None)
    items = []
    for i in range(len(xyxy)):
        score = float(conf[i]) if i < len(conf) else 1.0
        k = int(class_id[i]) if i < len(class_id) else 0
        if masks is None or i >= len(masks):
            continue
        mask = np.asarray(masks[i])
        if mask.shape[:2] != (infer_h, infer_w):
            mask = cv2.resize(mask.astype(np.float32), (infer_w, infer_h), interpolation=cv2.INTER_LINEAR)
        if (infer_h, infer_w) != (orig_h, orig_w):
            mask = cv2.resize(mask.astype(np.float32), (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        items.append((k, score, mask > 0.5 if mask.dtype != bool else mask))
    return group_instance_masks(items, (orig_h, orig_w))


def encode_groups(groups):
    try:
        from .koharu_mask_codec import encode_mask
    except ImportError:
        from koharu_mask_codec import encode_mask
    encoded = []
    for group in groups:
        row = []
        for mask in group:
            payload = encode_mask(mask.astype(np.uint8) * 255)
            if payload is not None:
                row.append(payload)
        encoded.append(row)
    return encoded


def decode_groups(encoded, shape):
    try:
        from .koharu_mask_codec import decode_mask
    except ImportError:
        from koharu_mask_codec import decode_mask
    groups = [[] for _ in range(4)]
    for k, row in enumerate(list(encoded or [])[:4]):
        for payload in row or []:
            groups[k].append(decode_mask(payload, shape) > 0)
    return groups
