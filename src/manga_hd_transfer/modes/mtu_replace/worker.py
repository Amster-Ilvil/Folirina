"""Run in the MTU virtual environment. Imports here must not depend on Folirina."""
from __future__ import annotations

import asyncio
from copy import deepcopy
import json
import logging
from pathlib import Path
import sys


def straighten_vertical_region(region, rotate_polygons):
    """Keep the OCR box's center and dimensions while removing its tilt."""
    region._direction = "v"
    if not region.angle:
        return
    center = region.center.copy()
    lines = rotate_polygons(
        center, region.lines.reshape(-1, 8), region.angle, to_int=False,
    ).reshape(region.lines.shape)
    points = lines.reshape(-1, 2)
    midpoint = (points.min(axis=0) + points.max(axis=0)) / 2
    region.lines = lines + (center - midpoint)
    region.angle = 0
    for attr in ("xyxy", "xywh", "center", "unrotated_polygons", "unrotated_min_rect",
                 "min_rect", "polygon_aspect_ratio", "unrotated_size", "aspect_ratio"):
        region.__dict__.pop(attr, None)


def validate_ink_bounds(ink, polygon, font_size: int, stroke_width: float):
    """Prevent an overflowing MTU lettering result from painting distant art.

    Returns pixel counts; does not crop the actual lettering or rewrite it.
    """
    import cv2
    import numpy as np
    if not isinstance(polygon, (list,tuple)) or len(polygon)!=4:
        raise ValueError("MTU 文本框缺少已核验的位置多边形。")
    points=np.asarray(polygon,dtype=float)
    if points.shape!=(4,2) or not np.isfinite(points).all():
        raise ValueError("MTU 文字框多边形无效。")
    allowed=np.zeros(ink.shape,dtype=np.uint8)
    cv2.fillConvexPoly(allowed,np.rint(points).astype(np.int32),1)
    radius=max(3,min(48,round(font_size*max(0.,stroke_width))+4))
    allowed=cv2.dilate(allowed,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(radius*2+1,radius*2+1)))>0
    overflow=int(np.count_nonzero(ink & ~allowed))
    if overflow>max(8,int(np.count_nonzero(ink)*0.001)):
        raise RuntimeError(f"MTU 新文字超出批准框体（{overflow} 像素），拒绝覆盖原画；请缩小字号或调整文字框。")
    return {"ink_pixels":int(np.count_nonzero(ink)),"overflow_pixels":overflow,
            "guard_padding_px":radius}


async def render_text_edits(work: Path, root: Path, profile_path: Path) -> None:
    sys.path.insert(0, str(root))
    import cv2
    import numpy as np
    from PIL import Image
    from manga_translator.config import Config
    from manga_translator.rendering import dispatch
    from manga_translator.utils.textblock import TextBlock, rotate_polygons

    profile = json.loads(profile_path.read_text(encoding="utf-8-sig"))
    render_settings = dict(profile.get("render", {}))
    render_settings.update(renderer="default", semantic_linebreak=False)
    config = Config(render=render_settings)
    clean = np.array(Image.open(work / "clean.png").convert("RGB"))
    current = np.array(Image.open(work / "current.png").convert("RGB"))
    if clean.shape != current.shape:
        raise ValueError("修补底图和当前结果尺寸不同。")
    edits = json.loads((work / "edits.json").read_text(encoding="utf-8"))

    # Remove all old lettering first, then composite the newly rendered ink.
    # MTU saves its render rectangle in coordinates local to each text box.
    for edit in edits:
        row = edit["region"]
        x0, y0, x1, y1 = row["render_box_rect_local"]
        center = np.asarray(row["center"], dtype=float)
        quad = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) + center
        quad = rotate_polygons(center, quad.reshape(1, 8), -float(row.get("angle", 0)), to_int=False)
        mask = np.zeros(clean.shape[:2], dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.rint(quad.reshape(4, 2)).astype(np.int32), 1)
        # Interpolation and outlines can extend slightly beyond the rectangle.
        mask = cv2.dilate(mask, np.ones((5, 5), dtype=np.uint8)).astype(bool)
        current[mask] = clean[mask]

    result_rows = []
    for edit in edits:
        row = edit["region"]
        text = edit["text"]
        region_data = dict(row)
        region_data.pop("translation_rich", None)
        # MTU records may contain a font_color hex string that silently wins
        # over an explicit fg_color tuple inside TextBlock.__init__.
        region_data.pop("font_color", None)
        # MTU TextBlock may preserve an old rich translation over the edited text.
        # Keep plain translation as the only active render source.
        region_data.pop("translation_rich", None)
        center = np.asarray(edit["center"], dtype=float)
        lines = np.asarray(row["lines"], dtype=float) + center - np.asarray(row["center"], dtype=float)
        region_data.update(
            center=center.tolist(),
            lines=lines,
            font_size=edit["font_size"],
            translation=text.replace("\n", "[BR]"),
            translation_raw=text.replace("\n", "[BR]"),
            fg_color=tuple(edit.get("fg_color") or row.get("fg_colors", (0, 0, 0))),
            bg_color=tuple(row.get("bg_colors", (255, 255, 255))),
            default_stroke_width=(edit.get("stroke_width") if edit.get("stroke_width") is not None
                                  else row.get("stroke_width", 0.2)),
            angle=(edit.get("angle") if edit.get("angle") is not None
                   else row.get("angle", 0)),
            font_family=(edit.get("font_family") if edit.get("font_family") is not None
                         else row.get("font_family", "")),
            line_spacing=(edit.get("line_spacing") if edit.get("line_spacing") is not None
                          else row.get("line_spacing", 1.0)),
            letter_spacing=(edit.get("letter_spacing") if edit.get("letter_spacing") is not None
                            else row.get("letter_spacing", 1.0)),
            direction=(edit.get("direction") if edit.get("direction") is not None
                       else row.get("direction", "auto")),
            alignment=(edit.get("alignment") if edit.get("alignment") is not None
                       else row.get("alignment", "auto")),
            adjust_bg_color=False,
        )
        region = TextBlock(**region_data)
        rendered = await dispatch(
            clean.copy(), [region], config,
            skip_font_scaling=True, skip_text_replacements=True,
        )
        ink = np.any(rendered != clean, axis=2)
        if not np.any(ink):
            raise RuntimeError("MTU 未能绘制修改后的文字。")
        render_qa=validate_ink_bounds(
            ink,edit.get("allowed_polygon"),int(edit["font_size"]),
            float(edit.get("stroke_width") or 0),
        )
        current[ink] = rendered[ink]
        updated = region.to_dict()
        if "render_box_rect_local" not in updated:
            raise RuntimeError("MTU 未返回修改后的文本框位置。")
        # Keep the saved OCR geometry. TextBlock.to_dict() normalizes its
        # orientation, so serializing it on each edit would rotate it again.
        updated["lines"] = lines.tolist()
        updated["center"] = center.tolist()
        # Rendering may normalize angle/center; preserve the exact operator
        # controls so reopening the editor never drifts the box geometry.
        updated["angle"] = region_data["angle"]
        updated["font_size"] = int(edit["font_size"])
        updated["stroke_width"] = region_data["default_stroke_width"]
        updated["fg_colors"] = list(region_data["fg_color"])
        updated["font_family"] = region_data["font_family"]
        updated["line_spacing"] = float(region_data["line_spacing"])
        updated["letter_spacing"] = float(region_data["letter_spacing"])
        updated["direction"] = region_data["direction"]
        updated["alignment"] = region_data["alignment"]
        result_rows.append({"index": edit["index"], "text": text,
                            "region": updated, "render_qa": render_qa})

    Image.fromarray(current).save(work / "final.png")
    (work / "result.json").write_text(
        json.dumps(result_rows, ensure_ascii=False, default=lambda value: value.tolist()),
        encoding="utf-8",
    )


async def replace(
    work: Path, root: Path, profile_path: Path, device: str,
    mask_dilation_cap_px: int = 4, font_path: str = "", render_direction: str = "profile",
) -> None:
    sys.path.insert(0, str(root))
    import numpy as np
    import torch
    from PIL import Image
    from manga_translator.config import Config
    from manga_translator.manga_translator import MangaTranslator
    from manga_translator.utils.inference import ModelWrapper
    from manga_translator.utils.textblock import rotate_polygons
    from manga_translator.utils import replace_translation

    if __package__:
        from .matching import recover_white_bubble_masks
    else:
        from matching import recover_white_bubble_masks

    async def require_local_weights(self, force=False):
        if force or not self.is_downloaded():
            raise RuntimeError(f"MTU 缺少本地模型：{type(self).__name__} ({self.model_dir})")

    ModelWrapper.download = require_local_weights
    profile = json.loads(profile_path.read_text(encoding="utf-8-sig"))
    settings = {
        key: profile[key] for key in (
            "detector", "ocr", "inpainter", "render", "kernel_size", "mask_dilation_offset",
        ) if key in profile
    }
    profile_dilation = max(0, int(settings.get("mask_dilation_offset", 0) or 0))
    dilation_cap = max(0, int(mask_dilation_cap_px))
    settings["mask_dilation_offset"] = min(profile_dilation, dilation_cap)
    settings.setdefault("render", {})["enable_template_alignment"] = False
    if render_direction not in {"profile", "auto", "vertical", "horizontal"}:
        raise ValueError("未知 MTU 排版方向")
    if render_direction != "profile":
        settings["render"]["direction"] = render_direction
    if font_path.strip():
        settings["render"]["font_family"] = font_path.strip()
    settings["translator"] = {"translator": "none", "target_lang": "CHS"}
    settings["cli"] = {"replace_translation": True, "save_text": False, "batch_size": 1}
    config = Config(**settings)
    if config.render.renderer.value != "default":
        raise ValueError("MTU 替换翻译需要在 MTU 配置中选择本地默认排版器。")
    if config.inpainter.inpainter.value not in {"default", "lama_large", "lama_mpe"}:
        raise ValueError("MTU 替换翻译需要在 MTU 配置中选择本地修复模型，例如 lama_large。")
    if any(str(getattr(getattr(config.ocr, name, ""), "value", getattr(config.ocr, name, "")))
           in {"openai_ocr", "gemini_ocr"} for name in ("ocr", "secondary_ocr")):
        raise ValueError("MTU 替换翻译需要使用本地 OCR。")
    available = {"mps": torch.backends.mps.is_available(), "cuda": torch.cuda.is_available(), "cpu": True}
    selected_device = next(name for name, usable in available.items() if usable) if device == "auto" else device
    if selected_device not in available:
        raise ValueError(f"未知 MTU 设备：{selected_device}。")
    if not available[selected_device]:
        raise RuntimeError(f"MTU 的 Python 环境无法使用 {selected_device}（PyTorch {torch.__version__}）。")
    translator = MangaTranslator({
        "use_gpu": selected_device != "cpu", "model_dir": str(root / "models"),
        "replace_translation": True, "verbose": False, "batch_size": 1,
        "kernel_size": config.kernel_size,
        "disable_onnx_gpu": selected_device == "cpu",
    })
    translator.device = selected_device

    # MTU frees the repaired image during rendering and can draw in place.
    render = translator._run_text_rendering
    payload = {
        "device": translator.device,
        "requested_device": device,
        "torch_version": str(torch.__version__),
        "mps_available": available["mps"],
        "regions": [],
        "applied_count": 0,
        "mask_dilation_offset_profile": profile_dilation,
        "mask_dilation_offset_effective": settings["mask_dilation_offset"],
        "mask_dilation_cap_px": dilation_cap,
        "font_family_override": font_path.strip() or None,
        "render_direction": render_direction,
    }

    detect = translator._translate_until_translation
    refine = translator._run_mask_refinement
    inpaint = translator._run_inpainting
    native_match = replace_translation.match_regions
    detection_contexts = {}
    fallback_regions = set()
    recovered_masks = []

    async def detect_with_context(image, config):
        ctx = await detect(image, config)
        role = "source" if Path(image.name).parent.name == "translated_images" else "target"
        detection_contexts[role] = ctx
        payload[f"{role}_detected_count"] = len(ctx.text_regions or [])
        return ctx

    def match_with_recovery(raw, translated, iou_threshold=0.3):
        matches = native_match(raw, translated, iou_threshold=iou_threshold)
        detected_raw = len(raw)
        raw_boxes = [replace_translation.get_bounding_rect(region) for region in raw]
        translated_boxes = [replace_translation.get_bounding_rect(region) for region in translated]
        unmatched = sorted(set(range(len(translated))) - {j for _, j, _ in matches})
        recovered = set()
        for index, ys, xs, mask in recover_white_bubble_masks(
                raw_boxes, translated_boxes, unmatched,
                detection_contexts.get("target"), detection_contexts.get("source")):
            # MTU uses the raw block as an inpaint marker. The pixels to erase
            # come from the verified Japanese ink, not from this block's box.
            block = deepcopy(translated[index])
            fallback_regions.add(id(block))
            recovered_masks.append((ys, xs, mask))
            matches.append((len(raw), index, 0.0))
            raw.append(block)
            recovered.add(index)
            if render_direction != "horizontal" and translated[index].direction == "v":
                straighten_vertical_region(translated[index], rotate_polygons)
        detection_contexts.clear()

        def region_record(index):
            x, y, w, h = translated_boxes[index]
            return {"index": index, "box_xyxy": [float(x), float(y), float(x + w), float(y + h)],
                    "text": translated[index].text}

        payload["matching"] = {
            "target_count": detected_raw,
            "translation_count": len(translated),
            "recovered": [region_record(i) for i in sorted(recovered)],
            "unmatched": [region_record(i) for i in unmatched if i not in recovered],
        }
        if recovered:
            logging.info("MTU recovered translation regions inside paired white bubbles: %s", sorted(recovered))
        return matches

    async def refine_matched_regions(config, ctx):
        blocks = ctx.text_regions
        ctx.text_regions = [block for block in blocks if id(block) not in fallback_regions]
        try:
            if not ctx.text_regions:
                return np.zeros(ctx.img_rgb.shape[:2], dtype=np.uint8)
            return await refine(config, ctx)
        finally:
            ctx.text_regions = blocks

    async def inpaint_with_recovered_ink(config, ctx):
        if recovered_masks:
            if ctx.mask is None:
                ctx.mask = np.zeros(ctx.img_rgb.shape[:2], dtype=np.uint8)
            for ys, xs, erase in recovered_masks:
                ctx.mask[ys, xs][erase] = 255
        return await inpaint(config, ctx)

    async def render_with_artifacts(config, ctx):
        if ctx.img_inpainted is None or ctx.mask is None or not np.any(ctx.mask):
            raise RuntimeError("MTU 未生成有效的去字底图和蒙版。")
        inpainted = ctx.img_inpainted.copy()
        Image.fromarray(inpainted).save(work / "inpainted.png")
        Image.fromarray(np.uint8(ctx.mask > 0) * 255).save(work / "mask.png")
        if render_direction in {"vertical", "horizontal"}:
            for region in ctx.text_regions:
                if render_direction == "vertical":
                    straighten_vertical_region(region, rotate_polygons)
                else:
                    region._direction = "h"
        result = await render(config, ctx)
        if np.array_equal(result, inpainted):
            raise RuntimeError("MTU 已修补背景，但排版器未写入文字。")
        payload["regions"] = [region.to_dict() for region in ctx.text_regions]
        payload["applied_count"] = len(payload["regions"])
        return result

    translator._translate_until_translation = detect_with_context
    translator._run_mask_refinement = refine_matched_regions
    translator._run_inpainting = inpaint_with_recovered_ink
    translator._run_text_rendering = render_with_artifacts
    replace_translation.match_regions = match_with_recovery
    try:
        (ctx,) = await replace_translation.translate_batch_replace_translation(
            translator, [(str(work / "page.png"), config)],
        )
    finally:
        replace_translation.match_regions = native_match
        detection_contexts.clear()
    if not getattr(ctx, "success", False):
        raise RuntimeError(getattr(ctx, "translation_error", None) or "MTU 替换失败，请查看运行日志。")
    if payload["applied_count"]:
        ctx.result.convert("RGB").save(work / "final.png")
    (work / "result.json").write_text(
        json.dumps(payload, ensure_ascii=False, default=lambda value: value.tolist()),
        encoding="utf-8",
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    work, root, profile = map(Path, sys.argv[1:4])
    if sys.argv[4] == "--render-text-edits":
        asyncio.run(render_text_edits(work, root, profile))
    else:
        cap = int(sys.argv[5]) if len(sys.argv) > 5 else 4
        font_path = sys.argv[6] if len(sys.argv) > 6 else ""
        direction = sys.argv[7] if len(sys.argv) > 7 else "profile"
        asyncio.run(replace(work, root, profile, sys.argv[4], cap, font_path, direction))
