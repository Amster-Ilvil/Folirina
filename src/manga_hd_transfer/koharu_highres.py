"""1920 top-left letterbox inference with bounded CPU mask reconstruction."""
from __future__ import annotations
import cv2
import numpy as np


def letterbox_highres(image, size=1920):
    h, w = image.shape[:2]
    scale = size / max(h, w)
    rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
    canvas = np.full((size, size, 3), 255, np.uint8)
    canvas[:rh, :rw] = cv2.resize(image, (rw, rh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    return canvas, (rw, rh)


def predict_highres(model, image, device, precision, thresholds):
    import torch
    import torch.nn.functional as F
    try:
        from .accelerator_policy import autocast_context
        from .koharu_mask_codec import encode_mask
    except ImportError:
        from accelerator_policy import autocast_context
        from koharu_mask_codec import encode_mask
    canvas, (rw, rh) = letterbox_highres(image)
    h, w = image.shape[:2]
    tensor = torch.from_numpy(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).copy()).to(device=device, dtype=torch.float32) / 255
    means = torch.tensor(model.means, device=device)[:, None, None]
    stds = torch.tensor(model.stds, device=device)[:, None, None]
    batch = ((tensor - means) / stds).unsqueeze(0)
    input_device = str(batch.device)
    network = model.model.model.to(device)
    network.eval()
    with torch.inference_mode(), autocast_context(torch, device, precision):
        outputs = network(batch)
    # Transfer low-resolution predictions before any 1920-pixel mask upsample.
    logits = outputs['pred_logits'][0].detach().float().cpu()
    boxes = outputs['pred_boxes'][0].detach().float().cpu()
    masks = outputs['pred_masks'][0].detach().float().cpu()
    del outputs, batch, tensor, means, stds
    if device == 'mps':
        torch.mps.synchronize()
        torch.mps.empty_cache()
    scores, indices = logits.sigmoid().flatten().topk(160)
    labels = ['text', 'onomatopoeia', 'bubble', 'panel']
    items = []; suppressed = 0
    for score, index in zip(scores.tolist(), indices.tolist()):
        q, cls = divmod(index, logits.shape[-1])
        if cls >= len(labels): continue
        label = labels[cls]
        if score < thresholds[label]: continue
        cx, cy, bw, bh = boxes[q].tolist()
        box = [max(0., (cx-bw/2)*1920*w/rw), max(0., (cy-bh/2)*1920*h/rh), min(float(w), (cx+bw/2)*1920*w/rw), min(float(h), (cy+bh/2)*1920*h/rh)]
        if box[2] <= box[0] or box[3] <= box[1]: continue
        duplicate = False
        for prev in items:
            same = prev['label'] == label
            cross = {prev['label'], label} == {'text', 'onomatopoeia'}
            if not (same or cross): continue
            a = prev['box']; inter = max(0,min(a[2],box[2])-max(a[0],box[0])) * max(0,min(a[3],box[3])-max(a[1],box[1]))
            union = (a[2]-a[0])*(a[3]-a[1])+(box[2]-box[0])*(box[3]-box[1])-inter
            if union > 0 and inter/union >= (.95 if same else .90): duplicate = True; break
        if duplicate: suppressed += 1; continue
        # One mask at a time on CPU: peak no longer scales with 160 full-page masks.
        mask = F.interpolate(masks[q][None,None], size=(1920,1920), mode='bilinear', align_corners=False)[0,0].numpy()[:rh,:rw]
        mask = (cv2.resize(mask, (w,h), interpolation=cv2.INTER_LINEAR) > 0).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours: continue
        contour = max(contours, key=cv2.contourArea)
        polygon = cv2.approxPolyDP(contour, max(.5,cv2.arcLength(contour,True)*.002), True).reshape(-1,2).astype(float).tolist()
        if len(polygon)<3: continue
        item = dict(label=label,confidence=score,box=box,polygon=polygon,area=int(np.count_nonzero(mask)))
        if label in {'text','onomatopoeia'}: item['foreground_mask'] = encode_mask(mask)
        items.append(item)
    return dict(items=items, device=device, model_device=str(next(network.parameters()).device), input_device=input_device, precision=precision, model_variant='highres', preprocessing='top_left_white_letterbox', network_shape=[1920,1920], content_shape=[rh,rw], original_shape=[h,w], mask_postprocess_device='cpu', mask_postprocess_batch_size=1, duplicates_suppressed=suppressed, fallback_reason='', thresholds=thresholds)


def is_highres(model_dir):
    import json
    from pathlib import Path
    try:
        return int(json.loads((Path(model_dir)/"inference_config.json").read_text()).get("resolution",1152)) == 1920
    except (OSError, ValueError, TypeError):
        return False


def configured_thresholds(model_dir, cfg):
    prefix = "koharu_highres" if is_highres(model_dir) else "koharu_layout"
    defaults = (.25,.30,.50,.40) if prefix == "koharu_highres" else (.25,.20,.50,.50)
    return {name+"_threshold": float(getattr(cfg,prefix+"_"+name+"_threshold",default)) for name,default in zip(("text","sfx","bubble","panel"),defaults)}
