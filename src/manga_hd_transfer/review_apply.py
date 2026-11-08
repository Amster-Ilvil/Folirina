from __future__ import annotations
from .workspace_guard import guarded_page_write


from dataclasses import replace
from pathlib import Path
import shutil

import cv2
import numpy as np

from .config import PipelineConfig
from .export import export_openraster, export_psd_imagemagick, make_text_layer_rgba, write_rgba
from .inpainting import inpaint_image
from .geometry import rasterize_polygon
from .io_utils import load_json, read_image, save_json, write_image
from .lettering import composite_text, fit_text, polygon_safe_mask, textbox_safe_mask
from .masking import build_clear_mask
from .manual_effect import build_manual_effect_masks, apply_reveal_window, estimate_source_background, composite_source_text_delta, strip_border_ring_components, clean_manual_target_text, white_container_safe_mask
from .models import BubbleInstance, PagePair, TextBlock, TextUnit, UnitMatch
from .text_only_transfer import clear_to_target_paper, target_text_mask_in_container
from .schema_compat import as_dict, as_dict_rows, as_list, normalize_project, normalize_overrides, normalize_route_meta
from .result_state import ensure_manual_baseline, manual_baseline_path, commit_reviewed_result, resolve_result_state
from .mode_contracts import get_mode_contract, review_owner_compatible
from .review_target_layer import (
    _read_layer_alpha, _protected_chinese_mask, _clean_target_under_erase_mask,
    _apply_target_layer_erase_to_rendered, _apply_target_layer_restore_to_rendered,
    apply_target_layer_erase_review, reset_target_layer_erase_review,
    apply_target_layer_restore_review, reset_target_layer_restore_review,
)
from .review_clear_mask import project_automatic_clear_mask
from .review_common import (
    _dict_or_empty, _route_meta, _dict_rows, _text_block, _text_unit, _load_target_bubbles,
    _rect_mask, _clear_region_to_paper, _source_for_review, _polygon_mask,
    _project_text_ink_mask, _write_bgra, _alpha_over_bgra,
)
from .review_manual_force import (
    manual_force_auto_evidence_masks, _auto_evidence_touching, _manual_force_settings,
    _manual_force_mask_regions, _apply_manual_force_transfer_mask,
    apply_manual_force_transfer_review, reset_manual_force_transfer_review,
)
from .review_manual_effect import (
    _load_reveal_commit_patch, _apply_manual_effect_regions, _ensure_manual_effect_stable_base,
    _manual_effect_overlay_base_path, _commit_reviewed_result,
    _manual_effect_can_overlay_final, _apply_manual_effect_only_review,
)


















def _load_effective_clear_mask(page_dir: Path, shape: tuple[int, int]) -> tuple[np.ndarray, str]:
    """Load base clear mask plus the additive Japanese-cleanup brush.

    ``manual_clear_mask.png`` is the legacy authoritative full-mask editor.  The
    v1.3 ``manual_japanese_clear_mask.png`` is deliberately additive so a reviewer
    can brush missed Japanese without replacing the automatic detector mask.
    """
    base = np.zeros(shape, np.uint8)
    source = "none"
    candidates = [
        # The force editor can directly revise the blue OCR/automatic layer.
        # When present, that page-local override is the newest explicit clear
        # decision and must win over the original automatic detector artifact.
        (page_dir / "manual_force_auto_target_override.png", "manual_force_auto_target_override"),
        (page_dir / "manual_clear_mask.png", "manual_clear_mask"),
        (page_dir / "target_clear_mask.png", "target_clear_mask"),
        (page_dir / "clear_mask.png", "clear_mask"),
    ]
    for path, label in candidates:
        if not path.exists():
            continue
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != shape:
            if label in {"manual_clear_mask", "manual_force_auto_target_override"}:
                raise ValueError(f"{path.name} has invalid dimensions")
            continue
        base = (mask > 0).astype(np.uint8) * 255
        source = label
        if label in {"target_clear_mask", "clear_mask"}:
            base, projection = project_automatic_clear_mask(page_dir, base, source_name=label)
            if bool(projection.get("projected")):
                source = f"{label}:layout_seeded_text_projection"
        break

    additive = page_dir / "manual_japanese_clear_mask.png"
    if additive.exists():
        extra = cv2.imread(str(additive), cv2.IMREAD_GRAYSCALE)
        if extra is None or extra.shape != shape:
            raise ValueError("manual_japanese_clear_mask.png has invalid dimensions")
        base = np.maximum(base, (extra > 0).astype(np.uint8) * 255)
        source = f"{source}+manual_japanese_clear_mask" if source != "none" else "manual_japanese_clear_mask"
    return base, source


def _load_clear_brush_settings(page_dir: Path) -> dict:
    """Read page-local Japanese-cleanup behavior without mutating user config."""
    path = page_dir / "clear_brush_settings.json"
    data = load_json(path) if path.exists() else {}
    mode = str(data.get("mode", "strict")).strip().lower()
    if mode not in {"strict", "aggressive"}:
        mode = "strict"
    default_dilate = 1 if mode == "strict" else 3
    try:
        dilate = int(data.get("dilate_px", default_dilate))
    except Exception:
        dilate = default_dilate
    dilate = max(0, min(8, dilate))
    return {"mode": mode, "dilate_px": dilate}


def _apply_manual_brush_expansion(page_dir: Path, mask: np.ndarray) -> tuple[np.ndarray, dict]:
    """Expand only the additive brush; never shrink/crop explicit reviewer intent."""
    settings = _load_clear_brush_settings(page_dir)
    additive_path = page_dir / "manual_japanese_clear_mask.png"
    if not additive_path.exists():
        return mask.copy(), {**settings, "manual_pixels": 0, "expanded_pixels": 0}
    extra = cv2.imread(str(additive_path), cv2.IMREAD_GRAYSCALE)
    if extra is None or extra.shape != mask.shape:
        raise ValueError("manual_japanese_clear_mask.png has invalid dimensions")
    raw = (extra > 0).astype(np.uint8) * 255
    expanded = raw.copy()
    r = int(settings["dilate_px"])
    if r > 0 and cv2.countNonZero(expanded) > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r * 2 + 1, r * 2 + 1))
        expanded = cv2.dilate(expanded, k, iterations=1)
    out = np.maximum(mask, expanded)
    return out, {
        **settings,
        "manual_pixels": int(cv2.countNonZero(raw)),
        "expanded_pixels": int(cv2.countNonZero(expanded)),
        "explicit_mask_never_clipped": True,
    }


def _residual_dark_heatmap(target: np.ndarray, cleaned: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, dict]:
    """Visualize dark TARGET pixels that remain dark after the remove-text stage."""
    if target.shape != cleaned.shape or target.shape[:2] != mask.shape:
        raise ValueError("residual heatmap inputs must share shape")
    tgray = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
    cgray = cv2.cvtColor(cleaned, cv2.COLOR_BGR2GRAY)
    use = mask > 0
    target_dark = use & (tgray <= 205)
    residual = target_dark & (cgray <= 205)
    denom = max(1, int(np.count_nonzero(target_dark)))
    ratio = float(np.count_nonzero(residual) / denom)
    heat = target.copy()
    if np.any(residual):
        overlay = heat.copy()
        overlay[residual] = (0, 0, 255)
        heat = cv2.addWeighted(heat, 0.48, overlay, 0.52, 0.0)
    return heat, {
        "target_dark_pixels": int(np.count_nonzero(target_dark)),
        "residual_dark_pixels": int(np.count_nonzero(residual)),
        "residual_dark_ratio": ratio,
    }



















@guarded_page_write("remove_text_preview")
def generate_remove_text_preview(page_dir: str | Path, config: PipelineConfig | None = None) -> Path:
    """Run only the target-text removal stage for the current page.

    This is deliberately independent from Chinese raster transfer. It lets the
    user inspect/repair the clear mask without rerunning registration, detection,
    OCR or glyph placement. The result is safe to regenerate repeatedly.
    """
    page_dir = Path(page_dir)
    cfg = config or PipelineConfig()
    target = read_image(page_dir / "target_original.png")
    raw_mask, source = _load_effective_clear_mask(page_dir, target.shape[:2])
    mask, brush_diag = _apply_manual_brush_expansion(page_dir, raw_mask)
    # Persist exactly what the remove/apply stage will use. This is the
    # reviewer-facing "真实生效 mask", independent from the brush source file.
    effective_path = page_dir / "effective_clear_mask.png"
    write_image(effective_path, mask)
    if cv2.countNonZero(mask) == 0:
        preview = target.copy()
        backend = "none"
    else:
        result = inpaint_image(target, mask, cfg.inpainting)
        preview = result.image
        backend = str(getattr(result, "method", getattr(cfg.inpainting, "backend", "auto")))
    out = page_dir / "removed_text_preview.png"
    write_image(out, preview)
    heat, residual_diag = _residual_dark_heatmap(target, preview, mask)
    heat_path = page_dir / "japanese_residual_heatmap.png"
    write_image(heat_path, heat)
    save_json(page_dir / "remove_text_stage.json", {
        "schema": "manga_hd_translation_transfer.remove_text_stage.v2",
        "mask_source": source,
        "raw_mask_pixels": int(cv2.countNonZero(raw_mask)),
        "mask_pixels": int(cv2.countNonZero(mask)),
        "effective_mask": str(effective_path),
        "brush": brush_diag,
        "inpainting_backend": backend,
        **residual_diag,
        "residual_review_recommended": bool(residual_diag["target_dark_pixels"] >= 8 and residual_diag["residual_dark_ratio"] > 0.08),
        "residual_heatmap": str(heat_path),
        "output": str(out),
    })
    return out










































def _apply_manual_reletters(rendered: np.ndarray, target: np.ndarray, page_dir: Path, project: dict, overrides: dict, cfg: PipelineConfig) -> tuple[np.ndarray, list[np.ndarray], list[dict]]:
    rows = _dict_rows(overrides.get("manual_reletter"))
    if not rows:
        return rendered, [], []
    target_bubbles = _load_target_bubbles(page_dir, project.get("target_bubbles", []))
    bubbles_by_id = {b.id: b for b in target_bubbles}
    meta = _dict_or_empty(project.get("meta"))
    direct_meta = _route_meta(meta, "direct_patch")
    project_mode = str(meta.get("transfer_mode", "") or "").strip().lower()
    if bool(direct_meta.get("used")):
        active_meta = direct_meta
    elif project_mode == "hybrid":
        active_meta = _route_meta(meta, "hybrid")
    else:
        active_meta = _route_meta(meta, "mask_replace")
    manual_queue = _dict_rows(active_meta.get("manual_reletter_required"))
    queue_by_target = {str(x.get("target_bubble_id", "")): x for x in manual_queue if x.get("target_bubble_id")}
    out = rendered.copy()
    masks: list[np.ndarray] = []
    applied: list[dict] = []
    for i, row in enumerate(rows):
        text = str(row.get("text", "")).strip()
        if not text:
            continue
        bubble_id = str(row.get("target_bubble_id", "") or "")
        bubble = bubbles_by_id.get(bubble_id)
        safe = None
        polygon = None
        if bubble is not None:
            bubble_id = bubble.id
            polygon = bubble.polygon
            safe = bubble.safe_mask if bubble.safe_mask is not None and cv2.countNonZero(bubble.safe_mask) > 0 else bubble.mask
        bbox = row.get("target_bbox")
        if (not bbox) and bubble_id and bubble_id in queue_by_target:
            bbox = queue_by_target[bubble_id].get("target_bbox")
        if (safe is None or cv2.countNonZero(safe) == 0) and bbox:
            safe = _rect_mask(target.shape[:2], bbox, inset=3)
            x0, y0, x1, y1 = map(int, bbox)
            polygon = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        if safe is None or cv2.countNonZero(safe) == 0 or not polygon:
            continue
        out = _clear_region_to_paper(out, target, safe)
        if bubble_id in bubbles_by_id:
            from .white_bubble_composite import white_bubble_interior
            white_inner, _ = white_bubble_interior(target, bubbles_by_id[bubble_id])
            if white_inner is not None:
                out[white_inner > 0] = 255
        orientation = str(row.get("orientation", "auto") or "auto")
        lcfg = cfg.lettering.model_copy(deep=True) if hasattr(cfg.lettering, 'model_copy') else cfg.lettering.copy(deep=True)
        lcfg.orientation = orientation
        font_path = str(row.get("font_path") or "").strip()
        if font_path:
            lcfg.font_path = font_path
        manual_size = int(row.get("font_size") or 0)
        if manual_size > 0:
            lcfg.min_font_size = manual_size; lcfg.max_font_size = manual_size; lcfg.preferred_font_size = manual_size
        manual_columns = int(row.get("columns") or 0)
        if manual_columns > 0:
            lcfg.preferred_columns = manual_columns
        manual_break = str(row.get("line_break_mode") or "").strip().lower()
        if manual_break in {"smart", "balanced", "source"}:
            lcfg.line_break_mode = manual_break
        manual_layout = str(row.get("layout_mode") or "").strip().lower()
        if manual_layout in {"strict", "smart_scaling", "balloon_fill"}:
            lcfg.layout_mode = manual_layout
        manual_spacing = row.get("line_spacing_ratio")
        if manual_spacing is not None:
            try: lcfg.line_spacing_ratio = float(np.clip(float(manual_spacing), 0.0, 0.6))
            except Exception: pass
        unit = TextUnit(
            id=f"manual-reletter-{i:03d}",
            polygon=polygon,
            block_ids=[],
            text=text,
            confidence=1.0,
            kind=str(row.get("kind", "speech") or "speech"),
            reading_order=i,
            bubble_id=bubble_id,
            meta={"review_manual": True},
        )
        lr = fit_text(target.shape[:2], safe, unit, text, lcfg)
        if not lr.success or lr.text_mask is None:
            continue
        out = composite_text(out, lr, lcfg)
        masks.append(lr.text_mask)
        applied.append({
            "target_bubble_id": bubble_id or "",
            "text": text,
            "orientation": lr.orientation,
            "font_path": lr.font_path,
            "font_size": int(lr.font_size),
            "columns": int(manual_columns),
            "line_break_mode": str(getattr(lcfg, "line_break_mode", "smart")),
            "layout_mode": str(getattr(lcfg, "layout_mode", "smart_scaling")),
            "line_spacing_ratio": float(getattr(lcfg, "line_spacing_ratio", 0.16)),
            "lines": list(lr.lines),
            "bbox": list(lr.bbox),
        })
    return out, masks, applied


def _apply_mask_replace_review(page_dir: Path, project: dict, cfg: PipelineConfig) -> Path:
    target = read_image(page_dir / "target_original.png")
    overrides_probe = normalize_overrides(load_json(page_dir / "review_overrides.json") if (page_dir / "review_overrides.json").exists() else {})
    manual_force_present = (page_dir / "manual_force_transfer_mask.png").exists()
    # Clear-mask editing must also freeze the original automatic pixels BEFORE
    # the first review commit mirrors them into mutable final.png.  Otherwise
    # "恢复自动蒙版" cannot reconstruct the pre-edit result.
    manual_clear_active = (page_dir / "manual_clear_mask.png").exists()
    previous_review = (page_dir / "review_applied.json")
    previous_had_clear = False
    if previous_review.exists():
        try:
            previous_had_clear = bool(load_json(previous_review).get("manual_clear_mask", False))
        except (OSError, ValueError, TypeError, AttributeError):
            previous_had_clear = False
    if manual_force_present or manual_clear_active:
        ensure_manual_baseline(page_dir)
    meta = _dict_or_empty(project.get("meta"))
    project_mode = str(meta.get("transfer_mode", "") or "").strip().lower()
    # ``final.png`` is a compatibility mirror of the latest reviewed output.
    # Once manual OCR has been applied, feeding that mirror back into the core
    # review pass would compound the OCR on every Apply.  The first OCR render
    # freezes ``final_auto.png`` through ensure_manual_baseline(); subsequent core
    # rebuilds must therefore start from that immutable pre-OCR automatic base.
    ocr_active = False
    ocr_replay_base: Path | None = None
    try:
        blocks_mod, _renderer_mod = _ocr_replay_modules(project_mode)
        if blocks_mod is not None:
            ocr_active = any(
                str(row.get("render_text") or row.get("ocr_text") or "").strip()
                for row in blocks_mod.load_ocr_blocks(page_dir, project_mode)
            )
            if ocr_active:
                probe = Path(blocks_mod.ocr_edit_dir(page_dir, project_mode)) / "base.png"
                if probe.exists():
                    ocr_replay_base = probe
    except Exception:
        ocr_active = False
        ocr_replay_base = None
    if ocr_replay_base is not None:
        # The OCR scope base is the exact pre-OCR core result from the previous
        # replay.  Use it instead of final.png (which mirrors the OCR-reviewed
        # output) so repeated Apply is pixel-idempotent without broad bbox resets.
        automatic_path = ocr_replay_base
    elif _dict_rows(overrides_probe.get("manual_effect_regions")) or manual_force_present:
        automatic_path = _manual_effect_overlay_base_path(page_dir)
    else:
        # A reset happens after the explicit mask has been removed, but the
        # previous reviewed result is still mirrored in final.png at this point.
        # Prefer the immutable automatic baseline for that single replay.
        frozen = page_dir / "final_auto.png"
        automatic_path = frozen if (manual_clear_active or previous_had_clear) and frozen.exists() else page_dir / "final.png"
    automatic = read_image(automatic_path) if automatic_path.exists() else None
    if automatic is not None and automatic.shape != target.shape:
        automatic = None
    review_change_mask = np.zeros(target.shape[:2], np.uint8)
    direct_meta = _route_meta(meta, "direct_patch")
    direct_used = bool(direct_meta.get("used"))
    route = "direct_patch" if direct_used else "mask_replace"
    layer_path = page_dir / ("direct_patch_layer.png" if direct_used else "mask_transfer_layer.png")
    if not layer_path.exists():
        raise FileNotFoundError(f"{layer_path.name} is missing")
    bgra = cv2.imread(str(layer_path), cv2.IMREAD_UNCHANGED)
    if bgra is None or bgra.ndim != 3 or bgra.shape[2] != 4:
        raise ValueError("mask_transfer_layer.png must be RGBA")
    if bgra.shape[:2] != target.shape[:2]:
        raise ValueError("mask transfer layer size mismatch")

    overrides_path = page_dir / "review_overrides.json"
    overrides = normalize_overrides(load_json(overrides_path) if overrides_path.exists() else {})
    transfer_meta = _route_meta(meta, route)
    review_queue = _dict_rows(transfer_meta.get("review_regions") or transfer_meta.get("manual_reletter_required"))
    queue_by_target = {str(x.get("target_bubble_id", "")): x for x in review_queue if x.get("target_bubble_id")}
    restore_ids = set(map(str, overrides.get("restore_target_bubbles", []) or []))
    accept_ids = set(map(str, overrides.get("accept_candidate_targets", []) or []))
    manual_rows = [x for x in _dict_rows(overrides.get("manual_reletter")) if str(x.get("text", "")).strip()]
    edit_ids = {str(x.get("target_bubble_id", "")) for x in manual_rows if x.get("target_bubble_id")}

    patch_bgr = bgra[:, :, :3]
    original_alpha = bgra[:, :, 3]
    manual = page_dir / ("manual_direct_patch_regions.png" if direct_used else "manual_transfer_mask.png")
    if manual.exists():
        m = cv2.imread(str(manual), cv2.IMREAD_GRAYSCALE)
        if m is None or m.shape != target.shape[:2]:
            raise ValueError("manual_transfer_mask.png has invalid dimensions")
        alpha = np.minimum(original_alpha, m)
        review_change_mask[alpha != original_alpha] = 255
    else:
        alpha = original_alpha.copy()

    # v0.8.25: the clear mask is an independent editable overlay. When present,
    # run only inpainting on that mask first; the Chinese transfer layer is
    # composited afterwards. This mirrors the detector -> mask -> remove -> write
    # separation used by mature comic-translation editors.
    effective_clear_raw, clear_source = _load_effective_clear_mask(page_dir, target.shape[:2])
    effective_clear, brush_diag = _apply_manual_brush_expansion(page_dir, effective_clear_raw)
    write_image(page_dir / "effective_clear_mask.png", effective_clear)
    manual_clear = page_dir / "manual_clear_mask.png"
    manual_japanese_clear = page_dir / "manual_japanese_clear_mask.png"
    manual_force_auto_override = page_dir / "manual_force_auto_target_override.png"
    manual_clear_present = manual_clear.exists() or manual_japanese_clear.exists() or manual_force_auto_override.exists()
    if manual_clear_present:
        auto_clear = np.zeros(target.shape[:2], np.uint8)
        for candidate in (page_dir / "target_clear_mask.png", page_dir / "clear_mask.png"):
            if not candidate.exists():
                continue
            probe = cv2.imread(str(candidate), cv2.IMREAD_GRAYSCALE)
            if probe is not None and probe.shape == target.shape[:2]:
                raw_auto = (probe > 0).astype(np.uint8) * 255
                auto_clear, _auto_projection = project_automatic_clear_mask(
                    page_dir, raw_auto, target=target, source_name=candidate.name
                )
                break
        # Compare reviewer edits against the *review-safe automatic baseline*,
        # not the renderer's broad container/write mask. Merely opening/saving
        # the mask editor must therefore be a no-op on final pixels.
        clear_delta = cv2.absdiff((effective_clear > 0).astype(np.uint8) * 255, auto_clear)
        if cv2.countNonZero(clear_delta) > 0:
            # Small halo covers antialiased glyph edges affected by local inpaint.
            clear_delta = cv2.dilate(clear_delta, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)
            review_change_mask = np.maximum(review_change_mask, clear_delta)
    residual_diag = {"target_dark_pixels": 0, "residual_dark_pixels": 0, "residual_dark_ratio": 0.0}
    if manual_clear_present and cv2.countNonZero(effective_clear) > 0:
        base = inpaint_image(target, effective_clear, cfg.inpainting).image
        heat, residual_diag = _residual_dark_heatmap(target, base, effective_clear)
        write_image(page_dir / "japanese_residual_heatmap.png", heat)
        # TARGET clear authority and SOURCE write authority are independent.
        # Do not shrink transfer alpha when the clear mask is narrowed: doing so
        # re-exposes old Japanese under an otherwise-correct Direct/Mask patch.
        # Explicit "恢复 TARGET 日文层" is the inverse tool and owns removal of
        # Chinese/write authority in regions that should stay Japanese.
    else:
        base = target.copy()

    # Restore means the candidate disappears and the exact untouched Japanese
    # master becomes visible again. Edit also removes the candidate, but clears the
    # old Japanese text on a review base before drawing new HD Chinese text.
    for tid in sorted(restore_ids | edit_ids):
        row = queue_by_target.get(tid, {})
        box = row.get("target_bbox") or []
        if len(box) != 4:
            continue
        x0, y0, x1, y1 = map(int, box)
        x0=max(0,x0); y0=max(0,y0); x1=min(target.shape[1],x1); y1=min(target.shape[0],y1)
        if x1 <= x0 or y1 <= y0:
            continue
        review_change_mask[y0:y1, x0:x1] = 255
        alpha[y0:y1, x0:x1] = 0
        if tid in restore_ids:
            base[y0:y1, x0:x1] = target[y0:y1, x0:x1]
        elif tid in edit_ids:
            clear = _rect_mask(target.shape[:2], (x0,y0,x1,y1), inset=2)
            base = _clear_region_to_paper(base, target, clear)

    a = (alpha.astype(np.float32) / 255.0)[..., None]
    rendered = np.clip(patch_bgr.astype(np.float32) * a + base.astype(np.float32) * (1.0 - a), 0, 255).astype(np.uint8)
    if automatic is not None:
        # The automatic final may contain successful replacements from several
        # routes (Direct + supplemental Mask + safe lettering).  A review of one
        # local region must not flatten the whole page back to TARGET merely
        # because the chosen editable layer represents only one of those routes.
        untouched = review_change_mask == 0
        rendered[untouched] = automatic[untouched]
    final_path = page_dir / "final_reviewed.png"
    transfer_reviewed = page_dir / ("direct_patch_layer_reviewed.png" if direct_used else "mask_transfer_layer_reviewed.png")
    reviewed_base_path = page_dir / "review_base.png"
    write_image(reviewed_base_path, base)

    reviewed_bgra = bgra.copy(); reviewed_bgra[:, :, 3] = alpha
    write_image(transfer_reviewed, reviewed_bgra)

    rendered, manual_masks, manual_applied = _apply_manual_reletters(rendered, target, page_dir, project, overrides, cfg)
    rendered, effect_layer, effect_clear_mask, effect_applied = _apply_manual_effect_regions(rendered, target, page_dir, project, overrides, cfg)
    rendered, force_layer, force_clear_mask, force_diag = _apply_manual_force_transfer_mask(page_dir, rendered, target, project, cfg)
    erase_extra = list(manual_masks)
    if effect_layer is not None and effect_layer.ndim == 3 and effect_layer.shape[2] >= 4:
        erase_extra.append(effect_layer[:, :, 3])
    if force_layer is not None and force_layer.ndim == 3 and force_layer.shape[2] >= 4:
        erase_extra.append(force_layer[:, :, 3])
    rendered, target_erase_diag = _apply_target_layer_erase_to_rendered(
        page_dir, rendered, target, cfg, refresh_base=True, extra_protect_masks=erase_extra
    )
    rendered, target_restore_diag = _apply_target_layer_restore_to_rendered(
        page_dir, rendered, target, refresh_base=True
    )
    write_image(final_path, rendered)

    # Keep editable exports faithful to the reviewed result: target-only Japanese
    # strokes removed by a manual open-text region also disappear from the base,
    # while the recovered Chinese raster is merged into the transfer layer.
    if cv2.countNonZero(effect_clear_mask) > 0:
        effect_clean = inpaint_image(target, effect_clear_mask, cfg.inpainting.model_copy(update={"backend": "opencv"})).image
        from .white_bubble_composite import fill_verified_white_under_mask
        effect_clean = fill_verified_white_under_mask(target, effect_clean, effect_clear_mask, project.get("target_bubbles", []))
        base[effect_clear_mask > 0] = effect_clean[effect_clear_mask > 0]
        write_image(reviewed_base_path, base)
    merged_bgra = _alpha_over_bgra(reviewed_bgra, effect_layer) if np.any(effect_layer[:, :, 3] > 0) else reviewed_bgra
    if force_layer is not None and np.any(force_layer[:, :, 3] > 0):
        merged_bgra = _alpha_over_bgra(merged_bgra, force_layer)
    _write_bgra(transfer_reviewed, merged_bgra)
    transfer_rgba = cv2.cvtColor(merged_bgra, cv2.COLOR_BGRA2RGBA)
    text_rgba = make_text_layer_rgba(target.shape[:2], manual_masks, color=cfg.lettering.fill)
    text_path = page_dir / "text_layer_reviewed.png"
    write_rgba(text_path, text_rgba)
    psd_ok = False
    if bool(getattr(cfg.export, "layer_bundle", False)):
        export_openraster(page_dir / "editable_reviewed.ora", target, base, text_rgba, transfer_rgba)
        psd_ok = export_psd_imagemagick(page_dir / "editable_reviewed.psd", page_dir / "target_original.png", reviewed_base_path, text_path, transfer_reviewed)
    else:
        (page_dir / "editable_reviewed.ora").unlink(missing_ok=True)
        (page_dir / "editable_reviewed.psd").unlink(missing_ok=True)

    unresolved = [
        x for x in review_queue
        if str(x.get("target_bubble_id", "")) not in (restore_ids | accept_ids | edit_ids)
        and str(x.get("review_level", "required")) == "required"
    ]
    unreviewed_recommended = [
        x for x in review_queue
        if str(x.get("target_bubble_id", "")) not in (restore_ids | accept_ids | edit_ids)
        and str(x.get("review_level", "required")) != "required"
    ]
    save_json(page_dir / "review_applied.json", {
        "mode": route,
        "status": overrides.get("status", "reviewed"),
        "notes": overrides.get("notes", ""),
        "manual_transfer_mask": manual.exists(),
        "manual_clear_mask": manual_clear.exists(),
        "manual_japanese_clear_mask": manual_japanese_clear.exists(),
        "manual_force_auto_target_override": manual_force_auto_override.exists(),
        "clear_mask_source": clear_source,
        "clear_brush": brush_diag,
        "target_layer_erase": target_erase_diag,
        "target_layer_restore": target_restore_diag,
        "effective_clear_pixels": int(cv2.countNonZero(effective_clear)),
        "residual_dark_pixels": int(residual_diag.get("residual_dark_pixels", 0)),
        "residual_dark_ratio": float(residual_diag.get("residual_dark_ratio", 0.0)),
        "residual_review_recommended": bool(int(residual_diag.get("target_dark_pixels", 0)) >= 8 and float(residual_diag.get("residual_dark_ratio", 0.0)) > 0.08),
        "review_change_pixels": int(cv2.countNonZero(review_change_mask)),
        "automatic_final_preserved_outside_review": bool(automatic is not None),
        "manual_reletter_applied": manual_applied,
        "manual_effect_applied": effect_applied,
        "manual_effect_clear_pixels": int(cv2.countNonZero(effect_clear_mask)),
        "manual_force_transfer": force_diag,
        "manual_force_clear_pixels": int(cv2.countNonZero(force_clear_mask)),
        "manual_effect_preview_patch_verified": bool(all(
            (not bool(x.get("preview_patch_applied"))) or bool(x.get("preview_patch_exact"))
            for x in effect_applied if bool(x.get("success"))
        )),
        "restored_targets": sorted(restore_ids),
        "accepted_candidate_targets": sorted(accept_ids),
        "unresolved_candidates": unresolved,
        "unreviewed_recommended": unreviewed_recommended,
        "psd_exported": psd_ok,
        "final": str(final_path),
    })
    return final_path


def _apply_reletter_review(page_dir: Path, project: dict, overrides: dict, cfg: PipelineConfig) -> Path:
    """Apply manual edits to stable TARGET-driven reletter regions only.

    The automatic reletter result remains the pixel authority everywhere outside
    the edited region envelopes.  Each edited region is locally rebuilt from the
    pristine TARGET page, its Japanese text is cleared again, and only then is the
    user-supplied Chinese text rendered with per-region typography overrides.
    Detector/OCR/matching are never rerun here.
    """
    target = read_image(page_dir / "target_original.png")
    # Freeze the pre-review automatic result once. commit_reviewed_result mirrors
    # reviewed pixels to final.png for compatibility, so using final.png directly
    # on a second edit/reset would stack edits and make “恢复自动重排” impossible.
    automatic_path = ensure_manual_baseline(page_dir, preferred_source=page_dir / "final.png")
    if not automatic_path.exists():
        raise FileNotFoundError("automatic reletter baseline is missing")
    automatic = read_image(automatic_path)
    if automatic.shape != target.shape:
        raise ValueError("automatic final size mismatch")

    meta = _dict_or_empty(project.get("meta"))
    rmeta = _dict_or_empty(meta.get("reletter"))
    editable = _dict_rows(rmeta.get("editable_regions"))
    by_region = {str(x.get("target_region_id") or x.get("target_unit_id") or ""): x for x in editable}
    by_unit_region = {str(x.get("target_unit_id") or ""): x for x in editable if x.get("target_unit_id")}

    rows = [x for x in _dict_rows(overrides.get("manual_reletter")) if str(x.get("text", "")).strip()]
    target_units = [_text_unit(x) for x in project.get("target_units", [])]
    target_blocks = [_text_block(x) for x in project.get("target_blocks", [])]
    target_bubbles = _load_target_bubbles(page_dir, project.get("target_bubbles", []))
    target_by_id = {u.id: u for u in target_units}
    bubbles_by_id = {b.id: b for b in target_bubbles}

    out = automatic.copy()
    manual_masks: list[np.ndarray] = []
    applied: list[dict] = []
    failed: list[dict] = []
    changed_mask = np.zeros(target.shape[:2], np.uint8)

    for index, row in enumerate(rows):
        region_key = str(row.get("target_region_id") or row.get("target_unit_id") or row.get("target_bubble_id") or "")
        region = by_region.get(region_key) or by_unit_region.get(str(row.get("target_unit_id") or ""))
        if not region:
            failed.append({"target_region_id": region_key, "reason": "unknown_reletter_region"})
            continue
        unit_id = str(region.get("target_unit_id") or row.get("target_unit_id") or "")
        dst = target_by_id.get(unit_id)
        if dst is None:
            failed.append({"target_region_id": region_key, "reason": "missing_target_unit"})
            continue

        bubble = bubbles_by_id.get(str(dst.bubble_id or ""))
        bubble_safe = None
        if bubble is not None:
            bubble_safe = bubble.safe_mask if bubble.safe_mask is not None and cv2.countNonZero(bubble.safe_mask) > 0 else bubble.mask
        region_limit = rasterize_polygon(dst.polygon, target.shape[:2])
        rb = dst.bbox
        pad = max(3, int(round(min(max(1.0, rb[2]-rb[0]), max(1.0, rb[3]-rb[1])) * 0.18)))
        if cv2.countNonZero(region_limit) > 0 and pad > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
            region_limit = cv2.dilate(region_limit, k, iterations=1)
        if bubble_safe is not None and cv2.countNonZero(bubble_safe) > 0:
            base_safe = cv2.bitwise_and((bubble_safe > 0).astype(np.uint8) * 255, region_limit)
        else:
            base_safe = region_limit
        if cv2.countNonZero(base_safe) == 0:
            base_safe = polygon_safe_mask(dst, target.shape[:2], margin=2)
        if cv2.countNonZero(base_safe) == 0:
            failed.append({"target_region_id": region_key, "reason": "empty_region_safe_mask"})
            continue

        clear_result = build_clear_mask(
            target.shape[:2], target_blocks, target_units, target_bubbles,
            [UnitMatch("manual-source", dst.id, 1.0, 0.0, "one_to_one", ["manual_reletter_region"])],
            cfg.masking, min_match_confidence=0.0, allow_relations={"one_to_one"}, target_image=target,
        )
        clear = clear_result.per_unit.get(dst.id)
        if clear is None or cv2.countNonZero(clear) == 0:
            clear = rasterize_polygon(dst.polygon, target.shape[:2])
            clear = cv2.bitwise_and(clear, base_safe)

        orientation = str(row.get("orientation") or region.get("auto_orientation") or "auto")
        safe = textbox_safe_mask(base_safe, clear, orientation=orientation)
        if safe is None or cv2.countNonZero(safe) == 0:
            safe = base_safe

        text_value = str(row.get("text", "")).strip()
        lcfg = cfg.lettering.model_copy(deep=True) if hasattr(cfg.lettering, "model_copy") else cfg.lettering.copy(deep=True)
        lcfg.orientation = orientation
        font_path = str(row.get("font_path") or "").strip()
        if font_path:
            lcfg.font_path = font_path
        font_size = int(row.get("font_size") or 0)
        if font_size > 0:
            # A positive manual size is an explicit user choice, not a hint.
            lcfg.min_font_size = font_size
            lcfg.max_font_size = font_size
            lcfg.preferred_font_size = font_size
        else:
            # “自动” in the Region editor means re-fit around the automatic
            # typography, not restart from the global maximum size.
            auto_size = int(region.get("auto_font_size") or 0)
            if auto_size > 0:
                lcfg.preferred_font_size = auto_size
                lcfg.preferred_font_tolerance_ratio = max(0.12, min(0.30, float(getattr(lcfg, "preferred_font_tolerance_ratio", 0.22))))
        columns = int(row.get("columns") or 0)
        if columns > 0:
            lcfg.preferred_columns = columns
        elif int(region.get("columns") or 0) > 0:
            lcfg.preferred_columns = int(region.get("columns") or 0)
        line_break_mode = str(row.get("line_break_mode") or "").strip().lower()
        if line_break_mode in {"smart", "balanced", "source"}:
            lcfg.line_break_mode = line_break_mode
        layout_mode = str(row.get("layout_mode") or "").strip().lower()
        if layout_mode in {"strict", "smart_scaling", "balloon_fill"}:
            lcfg.layout_mode = layout_mode
        manual_spacing = row.get("line_spacing_ratio")
        if manual_spacing is not None:
            try: lcfg.line_spacing_ratio = float(np.clip(float(manual_spacing), 0.0, 0.6))
            except Exception: pass
        # Keep manual edits anchored to the original automatic TARGET text island.
        sb = cv2.boundingRect((safe > 0).astype(np.uint8))
        sx, sy, sw, sh = sb
        if sw > 0 and sh > 0:
            dx0, dy0, dx1, dy1 = dst.bbox
            lcfg.anchor_x_ratio = float(np.clip((((dx0+dx1)*0.5)-sx)/sw, 0.05, 0.95))
            lcfg.anchor_y_ratio = float(np.clip((((dy0+dy1)*0.5)-sy)/sh, 0.05, 0.95))
            lcfg.preferred_bbox_width_ratio = float(np.clip((dx1-dx0)/max(1.0,sw), 0.08, 1.0))
            lcfg.preferred_bbox_height_ratio = float(np.clip((dy1-dy0)/max(1.0,sh), 0.08, 1.0))

        edit_unit = TextUnit(
            id=dst.id,
            polygon=list(dst.polygon),
            block_ids=list(dst.block_ids),
            text=text_value,
            confidence=1.0,
            kind=dst.kind,
            reading_order=dst.reading_order,
            bubble_id=dst.bubble_id,
            meta={**dict(dst.meta or {}), "review_manual_reletter": True},
        )
        lr = fit_text(target.shape[:2], safe, edit_unit, text_value, lcfg)
        if not lr.success or lr.text_mask is None:
            # Keep the automatic region intact if a requested manual typography
            # setting cannot fit. Never replace a good automatic result with blank.
            failed.append({
                "target_region_id": str(region.get("target_region_id") or region_key),
                "target_unit_id": dst.id,
                "text": text_value,
                "reason": str(lr.reason or "manual_layout_failed"),
            })
            continue

        # Rebuild just this region from TARGET so old automatic Chinese glyphs do
        # not ghost underneath the edited text. Outside base_safe remains bit-exact.
        local_clean = inpaint_image(target, clear, cfg.inpainting).image
        use = base_safe > 0
        out[use] = target[use]
        cuse = clear > 0
        out[cuse] = local_clean[cuse]
        out = composite_text(out, lr, lcfg)
        changed_mask[use] = 255
        manual_masks.append(lr.text_mask)
        applied.append({
            "target_region_id": str(region.get("target_region_id") or region_key),
            "target_unit_id": dst.id,
            "target_bubble_id": str(dst.bubble_id or ""),
            "text": text_value,
            "orientation": lr.orientation,
            "font_path": lr.font_path,
            "font_size": int(lr.font_size),
            "columns": int(columns),
            "line_break_mode": str(getattr(lcfg, "line_break_mode", "smart")),
            "layout_mode": str(getattr(lcfg, "layout_mode", "smart_scaling")),
            "line_spacing_ratio": float(getattr(lcfg, "line_spacing_ratio", 0.16)),
            "lines": list(lr.lines),
            "bbox": list(lr.bbox),
            "coverage_inside_safe": float(lr.coverage_inside_safe),
        })

    # Preserve the rest of the review toolchain without involving another transfer
    # mode. These are additive/local review operations only.
    out, effect_layer, effect_clear_mask, effect_applied = _apply_manual_effect_regions(out, target, page_dir, project, overrides, cfg)
    out, force_layer, force_clear_mask, force_diag = _apply_manual_force_transfer_mask(page_dir, out, target, project, cfg)
    protect = list(manual_masks)
    if effect_layer is not None and effect_layer.ndim == 3 and effect_layer.shape[2] >= 4:
        protect.append(effect_layer[:, :, 3])
    if force_layer is not None and force_layer.ndim == 3 and force_layer.shape[2] >= 4:
        protect.append(force_layer[:, :, 3])
    out, target_erase_diag = _apply_target_layer_erase_to_rendered(page_dir, out, target, cfg, refresh_base=True, extra_protect_masks=protect)
    out, target_restore_diag = _apply_target_layer_restore_to_rendered(page_dir, out, target, refresh_base=True)

    final_path = page_dir / "final_reviewed.png"
    write_image(final_path, out)
    if manual_masks:
        text_rgba = make_text_layer_rgba(target.shape[:2], manual_masks, color=cfg.lettering.fill)
        write_rgba(page_dir / "text_layer_reviewed.png", text_rgba)

    save_json(page_dir / "review_applied.json", {
        "mode": "reletter_region_review",
        "status": overrides.get("status", "reviewed_with_manual_reletter"),
        "manual_reletter_applied": applied,
        "manual_reletter_failed": failed,
        "edited_region_count": len(applied),
        "edited_region_ids": [x["target_region_id"] for x in applied],
        "changed_region_pixels": int(cv2.countNonZero(changed_mask)),
        "automatic_final_preserved_outside_review": True,
        "manual_effect_applied": effect_applied,
        "manual_effect_clear_pixels": int(cv2.countNonZero(effect_clear_mask)),
        "manual_force_transfer": force_diag,
        "manual_force_clear_pixels": int(cv2.countNonZero(force_clear_mask)),
        "target_layer_erase": target_erase_diag,
        "target_layer_restore": target_restore_diag,
        "final": str(final_path),
    })
    return final_path


@guarded_page_write("force_rerun")
def rerun_page_with_force(page_dir: str | Path, mode: str, config: PipelineConfig | None = None) -> Path:
    """Re-run one page through an explicitly selected Direct/Mask route."""
    page_dir = Path(page_dir)
    if mode not in {"direct_patch", "mask_replace"}:
        raise ValueError(f"unsupported force mode: {mode}")
    project = normalize_project(load_json(page_dir / "project.json"))
    pair = PagePair(**project["pair"])
    cfg = (config or PipelineConfig()).model_copy(deep=True)
    cfg.transfer.mode = mode
    # Remove stale route-specific products before regenerating. This prevents a
    # failed Direct force from leaving an old Mask layer that Review could mistake
    # for the new result.
    for name in (
        "direct_patch_layer.png", "direct_patch_regions.png", "direct_patch.json",
        "mask_transfer_layer.png", "mask_transfer_mask.png", "mask_transfer.json",
        "hybrid_transfer_layer.png", "hybrid_transfer_mask.png", "hybrid_transfer.json", "hybrid_text_layer.png",
        "reletter_text_layer.png", "reletter.json",
        "direct_patch_layer_reviewed.png", "mask_transfer_layer_reviewed.png", "hybrid_transfer_layer_reviewed.png", "hybrid_text_layer_reviewed.png", "reletter_text_layer_reviewed.png",
        "final_reviewed.png",
    ):
        path = page_dir / name
        if path.exists():
            path.unlink()
    final_path = None
    book_final = str(as_dict(project.get("artifacts")).get("book_final", "") or "").strip()
    if book_final:
        final_path = Path(book_final)
    from .pipeline import TransferPipeline
    regenerated = TransferPipeline(cfg).process_page(pair, page_dir, final_path=final_path)
    result = page_dir / "final.png"
    save_json(page_dir / "force_action_result.json", {
        "schema": "manga_hd_translation_transfer.force_action.v1",
        "action": f"force_{mode}",
        "passthrough": bool((regenerated.meta or {}).get("passthrough")),
        "planner": (regenerated.meta or {}).get("transfer_planner", {}),
        "final": str(result),
    })
    return result


@guarded_page_write("review_apply_core")
def _apply_review_page_core(page_dir: str | Path, config: PipelineConfig | None = None) -> Path:
    page_dir = Path(page_dir)
    cfg = config or PipelineConfig()
    override_path = page_dir / "review_overrides.json"
    overrides = normalize_overrides(load_json(override_path) if override_path.exists() else {})
    force_action = str(overrides.get("page_force_action", "") or "")
    if force_action in {"force_direct_patch", "force_mask_replace"}:
        forced_mode = "direct_patch" if force_action == "force_direct_patch" else "mask_replace"
        forced_final = rerun_page_with_force(page_dir, forced_mode, cfg)
        overrides["page_force_action_consumed"] = force_action
        overrides["page_force_action"] = ""
        overrides["owner_transfer_mode"] = forced_mode
        save_json(override_path, overrides)
        project = normalize_project(load_json(page_dir / "project.json"))
        if bool(_dict_or_empty(project.get("meta")).get("passthrough")):
            return forced_final
    else:
        project = normalize_project(load_json(page_dir / "project.json"))
    meta = _dict_or_empty(project.get("meta"))
    project_mode = str(meta.get("transfer_mode", "") or "").strip().lower()
    # Validate mode up-front so review dispatch cannot silently invent a route.
    get_mode_contract(project_mode)
    review_owner = str(overrides.get("owner_transfer_mode", "") or "").strip().lower()
    if review_owner and not review_owner_compatible(review_owner, project_mode):
        raise ValueError(
            f"Review state belongs to transfer mode '{review_owner}', but current page mode is '{project_mode}'. "
            "Recreate or explicitly convert the review state instead of silently mixing modes."
        )
    manual_effect_rows_all = _dict_rows(overrides.get("manual_effect_regions"))
    manual_effect_rows = [
        row for row in manual_effect_rows_all
        if not str(row.get("owner_transfer_mode", "") or "").strip().lower()
        or str(row.get("owner_transfer_mode", "") or "").strip().lower() == project_mode
    ]
    manual_force_present = (page_dir / "manual_force_transfer_mask.png").exists()
    ocr_active_for_page = _has_active_manual_ocr(page_dir, project_mode)
    # Never freeze final.png as a non-OCR manual baseline after manual OCR is
    # already visible.  OCR owns its own exact pre-OCR base.
    if (manual_effect_rows or manual_force_present) and not ocr_active_for_page:
        _ensure_manual_effect_stable_base(page_dir)
    # Reletter has its own stable Region editor. It must never be hijacked by a
    # leftover standalone manual-force mask before the reletter dispatcher runs.
    if project_mode == "reletter":
        unit_actions_probe = {str(k): str(v) for k, v in dict(overrides.get("unit_actions", {}) or {}).items()}
        reletter_unit_override = bool(dict(overrides.get("text_overrides", {}) or {})) or bool(dict(overrides.get("match_overrides", {}) or {})) or bool(list(overrides.get("accepted_source_units", []) or [])) or any(
            action in {"force_match", "skip_unit"} for action in unit_actions_probe.values()
        )
        if not reletter_unit_override:
            return _commit_reviewed_result(page_dir, _apply_reletter_review(page_dir, project, overrides, cfg))
    if manual_force_present and project_mode in {"auto", "direct_patch", "mask_replace", "hybrid"} and not ((page_dir / "direct_patch_layer.png").exists() or (page_dir / "mask_transfer_layer.png").exists() or (page_dir / "hybrid_transfer_layer.png").exists()):
        return apply_manual_force_transfer_review(page_dir, cfg)
    # Manual omission repair is an additive overlay.  When it is the only
    # visual review operation, never rebuild the whole page from a single
    # Direct/Mask layer; use the already-good automatic final as the base.
    if manual_effect_rows and not ocr_active_for_page and (
        _manual_effect_can_overlay_final(page_dir, overrides)
        or bool(meta.get("passthrough"))
        or not ((page_dir / "direct_patch_layer.png").exists() or (page_dir / "mask_transfer_layer.png").exists() or (page_dir / "hybrid_transfer_layer.png").exists())
    ):
        return _commit_reviewed_result(page_dir, _apply_manual_effect_only_review(page_dir, project, overrides, cfg))
    # Raster-review is the fast/default route for Auto/Mask/Direct pages, but an
    # actual unit-level text/match override means the reviewer explicitly wants
    # regenerated lettering. normalize_overrides() always inserts empty keys, so
    # route on *non-empty values* rather than key presence.
    unit_actions_probe = {str(k): str(v) for k, v in dict(overrides.get("unit_actions", {}) or {}).items()}
    unit_level_override = bool(dict(overrides.get("text_overrides", {}) or {})) or bool(dict(overrides.get("match_overrides", {}) or {})) or bool(list(overrides.get("accepted_source_units", []) or [])) or any(
        action in {"force_match", "skip_unit"} for action in unit_actions_probe.values()
    )
    if project_mode in {"hybrid", "aligned_overlay_reveal", "transparent_bubble_reveal"} and ocr_active_for_page and not unit_level_override:
        # These modes do not use the generic unit-reletter compositor as their
        # automatic pixel authority.  With OCR active, preserve the exact pre-OCR
        # mode result and apply only additive review tools before replaying OCR.
        return _commit_reviewed_result(page_dir, _apply_ocr_base_preserving_review(page_dir, project, overrides, cfg))
    if meta.get("transfer_mode") in {"mask_replace", "direct_patch", "auto"} and not unit_level_override:
        return _commit_reviewed_result(page_dir, _apply_mask_replace_review(page_dir, project, cfg))

    source_units = [_text_unit(x) for x in project.get("source_units", [])]
    target_units = [_text_unit(x) for x in project.get("target_units", [])]
    target_blocks = [_text_block(x) for x in project.get("target_blocks", [])]
    target_bubbles = _load_target_bubbles(page_dir, project.get("target_bubbles", []))
    target = read_image(page_dir / "target_original.png")

    source_by_id = {u.id: u for u in source_units}
    target_by_id = {u.id: u for u in target_units}
    bubbles_by_id = {b.id: b for b in target_bubbles}

    for source_id, text in dict(overrides.get("text_overrides", {})).items():
        if source_id in source_by_id:
            source_by_id[source_id].text = str(text)

    existing = {}
    for row in project.get("matches", []):
        if row.get("relation") == "one_to_one":
            existing[row["source_unit_id"]] = row["target_unit_id"]
    existing.update({str(k): str(v) for k, v in dict(overrides.get("match_overrides", {})).items()})

    if "accepted_source_units" in overrides:
        accepted_ids = set(map(str, overrides.get("accepted_source_units", [])))
    else:
        accepted_ids = {
            x.split("->", 1)[0]
            for x in _dict_or_empty(project.get("meta")).get("auto_applied_match_ids", [])
            if "->" in x
        }
    unit_actions = {str(k): str(v) for k, v in dict(overrides.get("unit_actions", {}) or {}).items()}
    for source_id, action in unit_actions.items():
        if action == "force_match":
            accepted_ids.add(source_id)
        elif action == "skip_unit":
            accepted_ids.discard(source_id)
    matches: list[UnitMatch] = []
    for source_id in accepted_ids:
        target_id = existing.get(source_id)
        if source_id in source_by_id and target_id in target_by_id:
            matches.append(UnitMatch(source_id, target_id, 1.0, 0.0, "one_to_one", ["review_accepted"]))

    manual_mask = page_dir / "manual_clear_mask.png"
    additive_mask = page_dir / "manual_japanese_clear_mask.png"
    if manual_mask.exists() or additive_mask.exists():
        mask, _clear_source = _load_effective_clear_mask(page_dir, target.shape[:2])
        mask, _brush_diag = _apply_manual_brush_expansion(page_dir, mask)
        write_image(page_dir / "effective_clear_mask.png", mask)
        from .masking import MaskBuildResult
        mask_result = MaskBuildResult((mask > 0).astype("uint8") * 255, {}, 0, int(cv2.countNonZero(mask)))
    else:
        mask_result = build_clear_mask(
            target.shape[:2], target_blocks, target_units, target_bubbles, matches, cfg.masking,
            min_match_confidence=0.0, allow_relations={"one_to_one"}, target_image=target
        )

    inpainted = inpaint_image(target, mask_result.mask, cfg.inpainting).image
    rendered = inpainted.copy()
    lettering = []
    masks = []
    for match in matches:
        src = source_by_id[match.source_unit_id]
        dst = target_by_id[match.target_unit_id]
        safe = bubbles_by_id.get(dst.bubble_id).safe_mask if dst.bubble_id and dst.bubble_id in bubbles_by_id else None
        if safe is None or cv2.countNonZero(safe) == 0:
            safe = polygon_safe_mask(dst, target.shape[:2], margin=max(2, cfg.bubbles.safe_margin_px // 2))
        lr = fit_text(target.shape[:2], safe, dst, src.text, cfg.lettering)
        lettering.append(lr)
        if lr.success and lr.text_mask is not None:
            rendered = composite_text(rendered, lr, cfg.lettering)
            masks.append(lr.text_mask)

    from .white_bubble_composite import compose_white_bubbles, fill_verified_white_under_mask
    white = compose_white_bubbles(target, rendered, None, target_bubbles,
                                   text_rgba=make_text_layer_rgba(target.shape[:2], masks, color=cfg.lettering.fill))
    rendered = white.image
    inpainted[white.clear_mask > 0] = 255
    rendered, effect_layer, effect_clear_mask, effect_applied = _apply_manual_effect_regions(rendered, target, page_dir, project, overrides, cfg)
    if cv2.countNonZero(effect_clear_mask) > 0:
        effect_clean = inpaint_image(target, effect_clear_mask, cfg.inpainting.model_copy(update={"backend": "opencv"})).image
        effect_clean = fill_verified_white_under_mask(target, effect_clean, effect_clear_mask, project.get("target_bubbles", []))
        inpainted[effect_clear_mask > 0] = effect_clean[effect_clear_mask > 0]
    rendered, force_layer, force_clear_mask, force_diag = _apply_manual_force_transfer_mask(page_dir, rendered, target, project, cfg)
    erase_extra = list(masks)
    if effect_layer is not None and effect_layer.ndim == 3 and effect_layer.shape[2] >= 4:
        erase_extra.append(effect_layer[:, :, 3])
    if force_layer is not None and force_layer.ndim == 3 and force_layer.shape[2] >= 4:
        erase_extra.append(force_layer[:, :, 3])
    rendered, target_erase_diag = _apply_target_layer_erase_to_rendered(
        page_dir, rendered, target, cfg, refresh_base=True, extra_protect_masks=erase_extra
    )
    rendered, target_restore_diag = _apply_target_layer_restore_to_rendered(
        page_dir, rendered, target, refresh_base=True
    )
    final_path = page_dir / "final_reviewed.png"
    inpainted_path = page_dir / "inpainted_reviewed.png"
    text_path = page_dir / "text_layer_reviewed.png"
    write_image(final_path, rendered)
    write_image(inpainted_path, inpainted)
    text_rgba = make_text_layer_rgba(target.shape[:2], masks, color=cfg.lettering.fill)
    write_rgba(text_path, text_rgba)
    transfer_rgba = cv2.cvtColor(effect_layer, cv2.COLOR_BGRA2RGBA) if np.any(effect_layer[:, :, 3] > 0) else None
    transfer_path = page_dir / "manual_effect_transfer_layer.png" if transfer_rgba is not None else None
    psd_ok = False
    if bool(getattr(cfg.export, "layer_bundle", False)):
        export_openraster(page_dir / "editable_reviewed.ora", target, inpainted, text_rgba, transfer_rgba)
        psd_ok = export_psd_imagemagick(page_dir / "editable_reviewed.psd", page_dir / "target_original.png", inpainted_path, text_path, transfer_path)
    else:
        (page_dir / "editable_reviewed.ora").unlink(missing_ok=True)
        (page_dir / "editable_reviewed.psd").unlink(missing_ok=True)
    save_json(
        page_dir / "review_applied.json",
        {
            "status": overrides.get("status", "reviewed"),
            "notes": overrides.get("notes", ""),
            "accepted_source_units": sorted(accepted_ids),
            "matches": [m.to_dict() for m in matches],
            "lettering": [x.to_dict() for x in lettering],
            "manual_mask": manual_mask.exists(),
            "manual_effect_applied": effect_applied,
            "manual_effect_clear_pixels": int(cv2.countNonZero(effect_clear_mask)),
            "manual_force_transfer": force_diag,
            "manual_force_clear_pixels": int(cv2.countNonZero(force_clear_mask)),
            "target_layer_erase": target_erase_diag,
        "target_layer_restore": target_restore_diag,
            "psd_exported": psd_ok,
            "final": str(final_path),
        },
    )
    return _commit_reviewed_result(page_dir, final_path)


def _ocr_replay_modules(mode: str):
    key = str(mode or "").strip().lower()
    if key == "hybrid":
        from .modes.hybrid import ocr_edit_blocks as blocks
        from .modes.hybrid import ocr_edit_render as renderer
        return blocks, renderer
    if key == "reletter":
        from .modes.reletter import ocr_edit_blocks as blocks
        from .modes.reletter import ocr_edit_render as renderer
        return blocks, renderer
    from . import ocr_edit_blocks as shared_blocks
    if shared_blocks.is_ocr_edit_mode(key):
        from . import ocr_edit_render as shared_renderer
        return shared_blocks, shared_renderer
    return None, None


def clear_ocr_review_blocks(page_dir: str | Path, config: PipelineConfig | None = None) -> Path:
    """Remove *only* the manual OCR overlay and preserve every other review pixel.

    Manual OCR is a late review overlay.  Immediately before the overlay is
    rendered, :func:`apply_review_page` stores the exact no-OCR composite in the
    OCR scope's ``base.png``.  That raster already contains the automatic mode
    result plus durable Region/brush/restore edits.  Clearing OCR must therefore
    restore that exact raster; rebuilding the page from TARGET/final_auto can
    silently discard earlier replacement work (the v2.3.75 regression).

    Safety contract:
      * trusted ``base.png`` -> restore it byte-for-pixel, then clear OCR state;
      * missing/invalid base -> fail closed before changing anything;
      * automatic mode-owned artifacts are never touched;
      * if publication fails, blocks and visible review artifacts roll back.
    """
    page_dir = Path(page_dir)
    cfg = config or PipelineConfig()
    project_path = page_dir / "project.json"
    if not project_path.exists():
        raise FileNotFoundError("当前页缺少 project.json，无法清空人工 OCR。")
    project = normalize_project(load_json(project_path))
    mode = str(_dict_or_empty(project.get("meta")).get("transfer_mode", "") or cfg.transfer.mode or "").strip().lower()
    blocks_mod, _renderer_mod = _ocr_replay_modules(mode)
    if blocks_mod is None:
        raise ValueError(f"当前模式不支持人工 OCR：{mode or 'unknown'}")

    rows = list(blocks_mod.load_ocr_blocks(page_dir, mode))
    if not rows:
        reviewed = page_dir / "final_reviewed.png"
        return reviewed if reviewed.exists() else page_dir / "final.png"

    scope_dir = Path(blocks_mod.ocr_edit_dir(page_dir, mode))
    base_path = scope_dir / "base.png"
    base_state_path = scope_dir / "base_state.json"
    if not base_path.exists() or not base_state_path.exists():
        raise RuntimeError(
            "人工 OCR 的无 OCR 基线缺失；为避免把之前的替换/区域编辑恢复成日文，已拒绝清空。"
            "请先重新应用一次当前人工 OCR，使程序重建安全基线后再清空。"
        )
    try:
        base_state = load_json(base_state_path)
    except Exception as exc:
        raise RuntimeError("人工 OCR 基线状态损坏；为保护已有替换结果，已拒绝清空。") from exc
    if str(base_state.get("schema") or "") != "folirina.ocr_edit.base.v2":
        raise RuntimeError("人工 OCR 基线版本不可验证；为保护已有替换结果，已拒绝清空。")
    state_mode = str(base_state.get("mode") or mode).strip().lower()
    if state_mode and state_mode != mode:
        raise RuntimeError("人工 OCR 基线属于其他处理模式；为保护已有替换结果，已拒绝清空。")

    target_path = page_dir / "target_original.png"
    if not target_path.exists():
        raise FileNotFoundError("当前页缺少 target_original.png，无法验证人工 OCR 基线。")
    no_ocr = read_image(base_path)
    target = read_image(target_path)
    if no_ocr.shape != target.shape:
        raise RuntimeError("人工 OCR 基线尺寸与当前页面不一致；为保护已有替换结果，已拒绝清空。")

    blocks_path = Path(blocks_mod.ocr_blocks_path(page_dir, mode))
    mutable = [
        blocks_path,
        page_dir / "final_reviewed.png",
        page_dir / "final.png",
        page_dir / "review_sync.json",
        page_dir / "review_replay.json",
        project_path,
    ]
    previous: dict[Path, bytes | None] = {}
    for path in mutable:
        try:
            previous[path] = path.read_bytes() if path.exists() else None
        except OSError as exc:
            raise RuntimeError(f"无法建立清空人工 OCR 的回滚快照：{path.name}") from exc

    try:
        # Publish the exact pre-OCR review composite.  Do not call
        # apply_review_page() here: its core dispatcher is allowed to reconstruct
        # from automatic/TARGET artifacts and was the source of the v2.3.75
        # all-Japanese regression on Reveal pages.
        blocks_mod.save_ocr_blocks(page_dir, mode, [])
        reviewed = page_dir / "final_reviewed.png"
        write_image(reviewed, no_ocr)
        final = Path(commit_reviewed_result(page_dir, reviewed))
        save_json(page_dir / "review_replay.json", {
            "schema": "folirina.review_replay.v1",
            "mode": mode,
            "core": str(reviewed),
            "ocr_applied": False,
            "ocr_cleared": True,
            "ocr_clear_restore": "exact_pre_ocr_review_base",
            "ocr_clear_base": str(base_path),
            "target_erase_replayed": False,
            "target_restore_replayed": False,
        })
    except Exception:
        # Restore exact bytes for every visible/state artifact touched above.
        for path, payload in previous.items():
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                if payload is None:
                    path.unlink(missing_ok=True)
                else:
                    tmp = path.with_name(path.name + ".ocr-clear-rollback.tmp")
                    tmp.write_bytes(payload)
                    tmp.replace(path)
            except OSError:
                pass
        raise

    # Only after the exact no-OCR result has been committed may the OCR raster
    # caches be removed.  Keep blocks.json (now empty) and clear_state.json as the
    # durable record.  Mode-owned automatic artifacts and non-OCR review state are
    # intentionally outside this list.
    for name in ("base.png", "base_state.json", "final.png", "render_state.json"):
        try:
            (scope_dir / name).unlink(missing_ok=True)
        except OSError:
            pass
    save_json(scope_dir / "clear_state.json", {
        "schema": "folirina.ocr_edit.clear_state.v2",
        "mode": mode,
        "cleared": True,
        "cleared_block_count": len(rows),
        "restore_policy": "exact_pre_ocr_review_base",
        "final": str(final),
    })
    return final


@guarded_page_write("review_apply")


def _has_active_manual_ocr(page_dir: Path, mode: str) -> bool:
    try:
        blocks_mod, renderer_mod = _ocr_replay_modules(mode)
        if blocks_mod is None or renderer_mod is None:
            return False
        return any(str(row.get("render_text") or row.get("ocr_text") or "").strip() for row in blocks_mod.load_ocr_blocks(page_dir, mode))
    except Exception:
        return False


def _apply_ocr_base_preserving_review(page_dir: Path, project: dict, overrides: dict, cfg: PipelineConfig) -> Path:
    """Apply non-OCR review tools over the exact pre-OCR mode result.

    Hybrid and Reveal automatic outputs cannot be reconstructed by the generic
    unit-level review compositor.  When manual OCR already exists, use the OCR
    scope's frozen no-OCR base as the page authority, apply additive review tools,
    then let :func:`apply_review_page` replay OCR afterwards.
    """
    mode = str(_dict_or_empty(project.get("meta")).get("transfer_mode", "") or cfg.transfer.mode or "").strip().lower()
    blocks_mod, _renderer_mod = _ocr_replay_modules(mode)
    if blocks_mod is None:
        raise ValueError(f"No OCR scope for mode: {mode}")
    base_path, _base_state = _ensure_manual_ocr_local_base(page_dir, mode, blocks_mod)
    target = read_image(page_dir / "target_original.png")
    rendered = read_image(base_path)
    if rendered.shape != target.shape:
        raise ValueError("pre-OCR review base size mismatch")

    rendered, manual_masks, manual_reletters = _apply_manual_reletters(rendered, target, page_dir, project, overrides, cfg)
    rendered, effect_layer, effect_clear_mask, effect_applied = _apply_manual_effect_regions(rendered, target, page_dir, project, overrides, cfg)
    rendered, force_layer, force_clear_mask, force_diag = _apply_manual_force_transfer_mask(page_dir, rendered, target, project, cfg)
    protect = list(manual_masks)
    if effect_layer is not None and effect_layer.ndim == 3 and effect_layer.shape[2] >= 4:
        protect.append(effect_layer[:, :, 3])
    if force_layer is not None and force_layer.ndim == 3 and force_layer.shape[2] >= 4:
        protect.append(force_layer[:, :, 3])
    rendered, erase_diag = _apply_target_layer_erase_to_rendered(
        page_dir, rendered, target, cfg, refresh_base=True, extra_protect_masks=protect
    )
    rendered, restore_diag = _apply_target_layer_restore_to_rendered(
        page_dir, rendered, target, refresh_base=True
    )
    final_path = page_dir / "final_reviewed.png"
    write_image(final_path, rendered)
    write_image(page_dir / "review_base.png", read_image(base_path))
    save_json(page_dir / "review_applied.json", {
        "mode": "ocr_base_preserving_review",
        "status": overrides.get("status", "reviewed"),
        "manual_reletter": manual_reletters,
        "manual_effect_applied": effect_applied,
        "manual_effect_clear_pixels": int(cv2.countNonZero(effect_clear_mask)),
        "manual_force_transfer": force_diag,
        "manual_force_clear_pixels": int(cv2.countNonZero(force_clear_mask)),
        "target_layer_erase": erase_diag,
        "target_layer_restore": restore_diag,
        "pre_ocr_base": str(base_path),
        "final": str(final_path),
    })
    return final_path

def _hybrid_pre_ocr_base_from_mode_artifacts(page_dir: Path) -> tuple[np.ndarray | None, dict[str, object]]:
    """Recover the automatic Hybrid composite without consuming a reviewed mirror.

    v2.3.82 could inject a generic review result into ``ocr_edit/mask_ocr/base.png``.
    On Hybrid pages that generic review result may contain only TARGET pixels, so an
    existing broken base must not be reused.  Hybrid's own transfer/text capsules are
    sufficient to reconstruct the pre-OCR automatic raster without calling another
    mode renderer.
    """
    target_path = page_dir / "target_original.png"
    transfer_path = page_dir / "hybrid_transfer_layer.png"
    if not target_path.exists() or not transfer_path.exists():
        return None, {"recovered": False, "reason": "hybrid_artifacts_missing"}
    target = read_image(target_path)
    bgra = cv2.imread(str(transfer_path), cv2.IMREAD_UNCHANGED)
    if bgra is None or bgra.ndim != 3 or bgra.shape[2] != 4 or bgra.shape[:2] != target.shape[:2]:
        return None, {"recovered": False, "reason": "hybrid_transfer_layer_invalid"}
    out = target.copy()
    a = (bgra[:, :, 3].astype(np.float32) / 255.0)[..., None]
    out = np.clip(bgra[:, :, :3].astype(np.float32) * a + out.astype(np.float32) * (1.0 - a), 0, 255).astype(np.uint8)
    text_path = page_dir / "hybrid_text_layer.png"
    text_used = False
    if text_path.exists():
        text = cv2.imread(str(text_path), cv2.IMREAD_UNCHANGED)
        if text is not None and text.ndim == 3 and text.shape[2] == 4 and text.shape[:2] == target.shape[:2]:
            ta = (text[:, :, 3].astype(np.float32) / 255.0)[..., None]
            out = np.clip(text[:, :, :3].astype(np.float32) * ta + out.astype(np.float32) * (1.0 - ta), 0, 255).astype(np.uint8)
            text_used = bool(np.any(text[:, :, 3] > 0))
    return out, {
        "recovered": True,
        "reason": "hybrid_mode_artifacts_recovery",
        "transfer_layer": str(transfer_path),
        "text_layer": str(text_path) if text_path.exists() else "",
        "text_layer_used": text_used,
    }


def _reveal_pre_ocr_base_from_mode_artifacts(page_dir: Path) -> tuple[np.ndarray | None, dict[str, object]]:
    """Recover the flattened automatic Reveal result from its durable layers.

    Both Reveal modes persist the Japanese upper RGBA layer and the aligned
    Chinese lower RGB layer.  Compositing those artifacts reconstructs the
    automatic visible result without dispatching either Reveal renderer.
    """
    jp_path = page_dir / "jp_layer_rgba.png"
    cn_path = page_dir / "cn_layer_rgb.png"
    if not jp_path.exists() or not cn_path.exists():
        return None, {"recovered": False, "reason": "reveal_artifacts_missing"}
    top = cv2.imread(str(jp_path), cv2.IMREAD_UNCHANGED)
    bottom = read_image(cn_path)
    if top is None or top.ndim != 3 or top.shape[2] != 4 or top.shape[:2] != bottom.shape[:2]:
        return None, {"recovered": False, "reason": "reveal_layer_invalid"}
    alpha = (top[:, :, 3].astype(np.float32) / 255.0)[..., None]
    out = np.clip(top[:, :, :3].astype(np.float32) * alpha + bottom.astype(np.float32) * (1.0 - alpha), 0, 255).astype(np.uint8)
    return out, {
        "recovered": True,
        "reason": "reveal_mode_artifacts_recovery",
        "jp_layer": str(jp_path),
        "cn_layer": str(cn_path),
    }


def _ensure_manual_ocr_local_base(page_dir: Path, mode: str, blocks_mod) -> tuple[Path, dict[str, object]]:
    """Return the immutable pre-OCR visible raster for a manual OCR editing session.

    The OCR editor is a local overlay.  Its base must therefore be captured *before*
    any generic review compositor runs.  Existing trusted bases are reused so editing
    or deleting one OCR block replays all remaining blocks from the same no-OCR page.
    """
    scope_dir = Path(blocks_mod.ocr_edit_dir(page_dir, mode))
    scope_dir.mkdir(parents=True, exist_ok=True)
    base_path = scope_dir / "base.png"
    state_path = scope_dir / "base_state.json"
    state: dict[str, object] = {}
    if state_path.exists():
        try:
            raw = load_json(state_path)
            state = raw if isinstance(raw, dict) else {}
        except Exception:
            state = {}
    trusted = (
        base_path.exists()
        and str(state.get("schema") or "") == "folirina.ocr_edit.base.v2"
        and str(state.get("mode") or mode).strip().lower() == mode
        and str(state.get("authority") or "") == "pre_ocr_visible_result"
    )
    if trusted:
        return base_path, state

    # Migration guard for the v2.3.82 whole-page replay failure.  Hybrid and
    # both Reveal modes could receive a generic compositor raster that did not
    # contain their mode-owned automatic result.  Recover only from each mode's
    # own durable artifacts; never call another renderer during migration.
    legacy_injected = base_path.exists() and str(state.get("reason") or "") == "review_replay_base_injection"
    if legacy_injected and mode in {"hybrid", "aligned_overlay_reveal", "transparent_bubble_reveal"}:
        if mode == "hybrid":
            recovered, diag = _hybrid_pre_ocr_base_from_mode_artifacts(page_dir)
            migration_reason = "v2382_hybrid_base_migration"
        else:
            recovered, diag = _reveal_pre_ocr_base_from_mode_artifacts(page_dir)
            migration_reason = "v2382_reveal_base_migration"
        if recovered is not None:
            write_image(base_path, recovered)
            state = {
                "schema": "folirina.ocr_edit.base.v2", "scope": scope_dir.name, "mode": mode,
                **diag, "authority": "pre_ocr_visible_result", "reason": migration_reason,
            }
            save_json(state_path, state)
            return base_path, state
        raise RuntimeError(
            f"Cannot safely recover the v2.3.82 manual OCR base for {mode}; "
            "mode-owned recovery artifacts are missing or invalid."
        )

    # Older Direct/Mask/Reletter bases were produced by mode-aware review paths.
    # Promote those exact no-OCR rasters rather than sampling a visible image that
    # may already contain manual OCR.
    if base_path.exists() and str(state.get("schema") or "") == "folirina.ocr_edit.base.v2":
        state = {**state, "authority": "pre_ocr_visible_result", "promoted_by": "v2.3.83"}
        save_json(state_path, state)
        return base_path, state

    # First manual OCR on a fresh page: final.png is the current published visible
    # result and already includes all automatic and non-OCR review effects.
    source = page_dir / "final.png"
    if not source.exists():
        source = page_dir / "final_reviewed.png"
    if not source.exists():
        raise FileNotFoundError(f"No visible pre-OCR result in {page_dir}")
    base = read_image(source)
    write_image(base_path, base)
    state = {
        "schema": "folirina.ocr_edit.base.v2", "scope": scope_dir.name, "mode": mode,
        "authority": "pre_ocr_visible_result", "reason": "manual_ocr_local_base", "source": str(source),
    }
    save_json(state_path, state)
    return base_path, state


def _manual_ocr_allowed_change_mask(shape: tuple[int, int], rows: list[dict], render_state: dict) -> np.ndarray:
    """Build a conservative page-local fence for manual OCR pixel publication."""
    allowed = np.zeros(shape, np.uint8)
    for row in rows:
        box = list(row.get("target_bbox") or [])
        if len(box) == 4:
            x0, y0, x1, y1 = map(int, box)
            x0=max(0,x0); y0=max(0,y0); x1=min(shape[1],x1); y1=min(shape[0],y1)
            if x1>x0 and y1>y0: allowed[y0:y1, x0:x1] = 255
        # A manual layout frame is presentation authority only (never TARGET
        # erase authority) but the locality fence must allow its text pixels.
        layout_box = list(row.get("layout_bbox") or []) if str(row.get("layout_box_mode") or "auto").lower()=="manual" else []
        if len(layout_box)==4:
            lx0,ly0,lx1,ly1=map(int,layout_box)
            lx0=max(0,lx0); ly0=max(0,ly0); lx1=min(shape[1],lx1); ly1=min(shape[0],ly1)
            if lx1>lx0 and ly1>ly0: allowed[ly0:ly1,lx0:lx1]=255
    for item in list(render_state.get("applied") or []):
        if not isinstance(item, dict):
            continue
        clear_diag = item.get("clear") if isinstance(item.get("clear"), dict) else {}
        white_diag = clear_diag.get("white_bubble_blank_first") if isinstance(clear_diag.get("white_bubble_blank_first"), dict) else {}
        for polygon in white_diag.get("white_bubble_polygons", []) or []:
            points = np.asarray(polygon, np.float32)
            if points.ndim == 2 and points.shape[0] >= 3 and points.shape[1] == 2 and np.all(np.isfinite(points)):
                cv2.fillPoly(allowed, [np.rint(points).astype(np.int32)], 255)
        layout = item.get("layout") if isinstance(item.get("layout"), dict) else {}
        box = list(layout.get("container_bbox") or [])
        if len(box) == 4:
            x0, y0, x1, y1 = map(int, box)
            x0=max(0,x0); y0=max(0,y0); x1=min(shape[1],x1); y1=min(shape[0],y1)
            if x1>x0 and y1>y0: allowed[y0:y1, x0:x1] = 255
    return allowed


@guarded_page_write("manual_ocr_local_apply")
def apply_manual_ocr_review(page_dir: str | Path, config: PipelineConfig | None = None) -> Path:
    """Apply manual OCR as a strictly local overlay on the current reviewed page.

    Unlike :func:`apply_review_page`, this entry point never invokes the generic
    whole-page review compositor.  The page outside the OCR selection/container is
    restored bit-for-bit from the frozen pre-OCR visible result before publication.
    """
    page_dir = Path(page_dir)
    cfg = config or PipelineConfig()
    project = normalize_project(load_json(page_dir / "project.json"))
    mode = str(_dict_or_empty(project.get("meta")).get("transfer_mode", "") or cfg.transfer.mode or "").strip().lower()
    blocks_mod, renderer_mod = _ocr_replay_modules(mode)
    if blocks_mod is None or renderer_mod is None:
        raise ValueError(f"Current mode does not support manual OCR: {mode}")
    rows = blocks_mod.load_ocr_blocks(page_dir, mode)
    active_rows = [row for row in rows if str(row.get("render_text") or row.get("ocr_text") or "").strip()]
    # Persist canonical active rows before rendering. This self-heals legacy
    # projects that accumulated overlapping OCR blocks, so deleting/clearing a
    # current block can never resurrect an older hidden duplicate.
    if active_rows:
        blocks_mod.save_ocr_blocks(page_dir, mode, rows)
    if not active_rows:
        current = page_dir / "final_reviewed.png"
        return current if current.exists() else page_dir / "final.png"

    base_path, base_state = _ensure_manual_ocr_local_base(page_dir, mode, blocks_mod)
    base = read_image(base_path)
    result_path = Path(renderer_mod.apply_ocr_edit_blocks(page_dir, project, cfg))
    rendered = read_image(result_path)
    if rendered.shape != base.shape:
        raise ValueError("Manual OCR result shape differs from pre-OCR base")
    scope_dir = Path(blocks_mod.ocr_edit_dir(page_dir, mode))
    state_path = scope_dir / "render_state.json"
    render_state: dict = {}
    if state_path.exists():
        try:
            raw = load_json(state_path); render_state = raw if isinstance(raw, dict) else {}
        except Exception:
            render_state = {}
    suppressed_ids = {
        str(item.get("id") or "")
        for item in list(render_state.get("suppressed_render_conflicts") or [])
        if isinstance(item, dict) and str(item.get("id") or "")
    }
    if suppressed_ids:
        rows = [row for row in rows if str(row.get("id") or "") not in suppressed_ids]
        active_rows = [row for row in rows if str(row.get("render_text") or row.get("ocr_text") or "").strip()]
        blocks_mod.save_ocr_blocks(page_dir, mode, rows)
    allowed = _manual_ocr_allowed_change_mask(base.shape[:2], active_rows, render_state)
    if cv2.countNonZero(allowed) == 0:
        raise RuntimeError("Manual OCR produced no valid local influence region")
    fenced = base.copy()
    fenced[allowed > 0] = rendered[allowed > 0]
    outside_changed = int(np.count_nonzero(np.any(fenced[allowed == 0] != base[allowed == 0], axis=1))) if np.any(allowed == 0) else 0
    if outside_changed:
        raise RuntimeError(f"Manual OCR locality violation: {outside_changed} pixels outside OCR region")
    final_reviewed = page_dir / "final_reviewed.png"
    write_image(final_reviewed, fenced)
    write_image(scope_dir / "final.png", fenced)
    render_state.update({
        "locality_contract": "ocr_region_only_v1",
        "allowed_pixels": int(cv2.countNonZero(allowed)),
        "outside_changed_pixels": 0,
        "base_authority": str(base_state.get("authority") or ""),
        "base_reason": str(base_state.get("reason") or ""),
    })
    save_json(state_path, render_state)

    # This entry point is deliberately OCR-only.  Non-OCR finishing brushes are
    # applied by their own review actions and are already part of the current
    # no-OCR base.  Re-running them here would allow an OCR button press to modify
    # pixels outside the OCR influence region.
    replay_diag: dict[str, object] = {
        "schema": "folirina.review_replay.v1", "mode": mode,
        "core": str(base_path), "ocr_applied": True, "ocr_block_count": len(active_rows),
        "ocr_apply_policy": "strict_local_pre_ocr_base", "outside_changed_pixels": 0,
        "target_erase_replayed": False, "target_restore_replayed": False,
    }
    write_image(final_reviewed, fenced)
    write_image(scope_dir / "final.png", fenced)
    save_json(page_dir / "review_replay.json", replay_diag)
    return commit_reviewed_result(page_dir, final_reviewed)

def apply_review_page(page_dir: str | Path, config: PipelineConfig | None = None) -> Path:
    """Apply page review and deterministically replay durable downstream layers.

    The core review compositor may rebuild the page from its automatic renderer
    artifacts.  Manual OCR blocks and TARGET finishing brushes are durable user
    decisions and must survive that rebuild.  Their fixed order is therefore:

        core review -> manual OCR -> TARGET erase -> TARGET restore

    TARGET restore is last by design: it is the explicit inverse authority that
    says a region must remain the original Japanese TARGET.
    """
    page_dir = Path(page_dir)
    cfg = config or PipelineConfig()
    core_path = Path(_apply_review_page_core(page_dir, cfg))
    project = normalize_project(load_json(page_dir / "project.json"))
    mode = str(_dict_or_empty(project.get("meta")).get("transfer_mode", "") or cfg.transfer.mode or "").strip().lower()
    current = core_path
    replay_diag: dict[str, object] = {
        "schema": "folirina.review_replay.v1",
        "mode": mode,
        "core": str(core_path),
        "ocr_applied": False,
        "target_erase_replayed": False,
        "target_restore_replayed": False,
    }

    blocks_mod, renderer_mod = _ocr_replay_modules(mode)
    rows = blocks_mod.load_ocr_blocks(page_dir, mode) if blocks_mod is not None else []
    active_rows = [row for row in rows if str(row.get("render_text") or row.get("ocr_text") or "").strip()]
    if blocks_mod is not None and active_rows:
        blocks_mod.save_ocr_blocks(page_dir, mode, rows)
    if renderer_mod is not None and active_rows:
        # The core result is the newest complete page *without OCR*.  Persist it
        # as the authoritative OCR base so later OCR edits/deletes/clears retain
        # every non-OCR review action performed after OCR was first created.
        scope_dir = Path(blocks_mod.ocr_edit_dir(page_dir, mode))
        scope_dir.mkdir(parents=True, exist_ok=True)
        replay_base = read_image(current)
        base_path = scope_dir / "base.png"
        write_image(base_path, replay_base)
        base_state = {
            "schema": "folirina.ocr_edit.base.v2",
            "scope": scope_dir.name,
            "mode": mode,
            "authority": "pre_ocr_visible_result",
            "rebuilt": True,
            "reason": "full_review_no_ocr_base_refresh",
            "source": str(current),
        }
        save_json(scope_dir / "base_state.json", base_state)
        raw_ocr_path = Path(renderer_mod.apply_ocr_edit_blocks(page_dir, project, cfg))
        raw_ocr = read_image(raw_ocr_path)
        state_path = scope_dir / "render_state.json"
        try:
            raw_state = load_json(state_path) if state_path.exists() else {}
            render_state = raw_state if isinstance(raw_state, dict) else {}
        except Exception:
            render_state = {}
        suppressed_ids = {
            str(item.get("id") or "")
            for item in list(render_state.get("suppressed_render_conflicts") or [])
            if isinstance(item, dict) and str(item.get("id") or "")
        }
        if suppressed_ids:
            rows = [row for row in rows if str(row.get("id") or "") not in suppressed_ids]
            active_rows = [row for row in rows if str(row.get("render_text") or row.get("ocr_text") or "").strip()]
            blocks_mod.save_ocr_blocks(page_dir, mode, rows)
        allowed = _manual_ocr_allowed_change_mask(replay_base.shape[:2], active_rows, render_state)
        if cv2.countNonZero(allowed) == 0:
            raise RuntimeError("Manual OCR replay produced no valid local influence region")
        fenced = replay_base.copy()
        fenced[allowed > 0] = raw_ocr[allowed > 0]
        outside_changed = int(np.count_nonzero(np.any(fenced[allowed == 0] != replay_base[allowed == 0], axis=1))) if np.any(allowed == 0) else 0
        if outside_changed:
            raise RuntimeError(f"Manual OCR replay locality violation: {outside_changed} pixels outside OCR region")
        current = page_dir / "final_reviewed.png"
        write_image(current, fenced)
        write_image(scope_dir / "final.png", fenced)
        render_state.update({
            "locality_contract": "ocr_region_only_v1",
            "allowed_pixels": int(cv2.countNonZero(allowed)),
            "outside_changed_pixels": 0,
            "base_authority": "pre_ocr_visible_result",
            "base_reason": "full_review_no_ocr_base_refresh",
        })
        save_json(state_path, render_state)
        replay_diag["ocr_applied"] = True
        replay_diag["ocr_block_count"] = len(active_rows)
        replay_diag["ocr_apply_policy"] = "full_review_then_strict_local_ocr"
        replay_diag["outside_changed_pixels"] = 0

        # OCR is intentionally before TARGET finishing brushes. Reapply these
        # masks over the fresh OCR result so residual-JP cleanup and exact TARGET
        # restore remain the final authorities.
        target = read_image(page_dir / "target_original.png")
        rendered = read_image(current)
        if (page_dir / "manual_target_layer_erase_mask.png").exists():
            rendered, erase_diag = _apply_target_layer_erase_to_rendered(
                page_dir, rendered, target, cfg, refresh_base=True
            )
            replay_diag["target_erase_replayed"] = bool(erase_diag.get("used"))
            replay_diag["target_erase"] = erase_diag
        if (page_dir / "manual_target_layer_restore_mask.png").exists():
            rendered, restore_diag = _apply_target_layer_restore_to_rendered(
                page_dir, rendered, target, refresh_base=True
            )
            replay_diag["target_restore_replayed"] = bool(restore_diag.get("used"))
            replay_diag["target_restore"] = restore_diag
        current = page_dir / "final_reviewed.png"
        write_image(current, rendered)

    save_json(page_dir / "review_replay.json", replay_diag)
    return commit_reviewed_result(page_dir, current)
