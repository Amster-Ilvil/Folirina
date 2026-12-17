from __future__ import annotations

"""Persistence boundary for explicit/auto Reveal routes.

Pixel planners/executors stay file-free.  This module owns the route-specific
artifacts, project metadata, QA summaries, and mode-isolation checks without
importing the main pipeline orchestrator.
"""

from pathlib import Path

import cv2
import numpy as np

from .modes.aligned_overlay_reveal.core import AlignedOverlayResult
from .transparent_bubble_reveal import TransparentBubbleResult
from .layout_evidence import collect_koharu_layout_evidence_cached
from .debug import mask_overlay
from .storage_clone import publish_independent_file, publish_independent_png, workspace_png_params, write_workspace_png
from .io_utils import atomic_hardlink, save_json, stem_id, write_image
from .export import write_rgba
from .models import PagePair, PageProject, QAItem, RegistrationResult
from .page_management import PageMark
from .page_pairing import PagePairingCheck
from .result_state import commit_automatic_result
from .detector_policy import auxiliary_detectors, detector_strategy, primary_detector
from .cache import PageStageCache, page_job_fingerprint
from .runtime import runtime_summary
from .qa import qa_summary
from .mode_contracts import get_mode_contract, mode_artifact_violations, mode_execution_violations


def _explicit_reveal_gate(accepted: bool, result_image: np.ndarray, target: np.ndarray) -> str:
    """Publication gate for an explicitly requested pixel-replacement mode.

    A safe refusal preserves the Japanese target, but must not be scored as a
    successful translation.  Matching pixels also require review.  Validation
    is intentionally independent of the number of planned detection regions.
    """
    if result_image.shape != target.shape:
        raise ValueError("reveal final image / TARGET shape mismatch")
    if not accepted:
        return "rejected"
    return "applied" if bool(np.any(result_image != target)) else "no_effect"


def _summarize_reveal_regions(regions: list[dict[str, object]]) -> dict[str, object]:
    total = len(regions)
    triage_counts = {"SAFE": 0, "REVIEW": 0, "REJECT": 0}
    for row in regions:
        triage = str(row.get("triage", "") or "").strip().upper()
        if triage in triage_counts:
            triage_counts[triage] += 1
    applied = int(total - triage_counts["REJECT"])
    required = [
        {
            "id": str(row.get("id", "") or ""),
            "target_bbox": list(row.get("target_bbox", []) or []),
            "source_bbox": list(row.get("source_bbox", []) or []),
            "reason": str(row.get("reason", "") or ""),
            "triage": "REJECT",
            "review_level": "required",
        }
        for row in regions
        if str(row.get("triage", "") or "").strip().upper() == "REJECT"
    ]
    recommended = [
        {
            "id": str(row.get("id", "") or ""),
            "target_bbox": list(row.get("target_bbox", []) or []),
            "source_bbox": list(row.get("source_bbox", []) or []),
            "reason": str(row.get("reason", "") or ""),
            "triage": "REVIEW",
            "review_level": "recommended",
        }
        for row in regions
        if str(row.get("triage", "") or "").strip().upper() == "REVIEW"
    ]
    return {
        "detected_regions": int(total),
        "applied_regions": int(applied),
        "safe_regions": int(triage_counts["SAFE"]),
        "review_regions": int(triage_counts["REVIEW"]),
        "rejected_regions": int(triage_counts["REJECT"]),
        "applied_fraction": float(applied / max(1, total)),
        "manual_review_required": bool(required),
        "manual_review_recommended": bool(recommended),
        "required_regions": required,
        "recommended_regions": recommended,
    }


def _aligned_overlay_review_qa(gate: str, page_triage: str, region_summary: dict[str, object], result, target: np.ndarray) -> list[QAItem]:
    qa: list[QAItem] = []
    if gate == "rejected":
        qa.append(QAItem(
            "aligned_overlay_reveal_rejected", "error",
            "Aligned erase-to-reveal did not run; TARGET is unchanged and this page still needs translation review.",
            meta={"reason": result.plan.reason, "changed_pixels": 0, **dict(result.diagnostics)},
        ))
        return qa
    if gate == "no_effect":
        qa.append(QAItem(
            "aligned_overlay_reveal_no_effect", "error",
            "Aligned erase-to-reveal produced no pixel changes; verify detected text, masks and SOURCE content before publication.",
            meta={"applied_count": result.applied_count, "changed_pixels": 0},
        ))
        return qa
    required = int(region_summary.get("rejected_regions", 0) or 0)
    recommended = int(region_summary.get("review_regions", 0) or 0)
    detected = int(region_summary.get("detected_regions", 0) or 0)
    applied = int(region_summary.get("applied_regions", 0) or 0)
    if required > 0:
        qa.append(QAItem(
            "aligned_overlay_reveal_incomplete", "error",
            "Aligned erase-to-reveal left untreated detected regions; this page must stay in manual review until those text areas are handled.",
            meta={
                "detected_regions": detected,
                "applied_regions": applied,
                "required_regions": required,
                "recommended_regions": recommended,
                "page_triage": str(page_triage or ""),
            },
        ))
    elif page_triage == "REVIEW":
        qa.append(QAItem(
            "aligned_overlay_reveal_review", "warning",
            "Experimental aligned erase-to-reveal produced reviewable regions; inspect the diagnostic overlay or finish with manual Reveal.",
            meta={"applied_count": result.applied_count, "review_regions": recommended},
        ))
    elif page_triage == "SAFE":
        qa.append(QAItem(
            "aligned_overlay_reveal_safe", "info",
            "Experimental aligned erase-to-reveal passed strict white-region and registration gates.",
            meta={"applied_count": result.applied_count},
        ))
    return qa


def _draw_layout_items_overlay(image: np.ndarray, items, *, labels: tuple[str, ...], title: str = "") -> np.ndarray:
    out = image.copy()
    wanted = {str(x).strip().lower() for x in labels}
    for row in items:
        if str(getattr(row, "label", "")).strip().lower() not in wanted:
            continue
        poly = np.asarray(getattr(row, "polygon", []), dtype=np.int32)
        if poly.ndim == 2 and poly.shape[0] >= 3:
            cv2.polylines(out, [poly.reshape((-1, 1, 2))], True, (255, 0, 255), 2, cv2.LINE_AA)
        x0, y0, x1, y1 = [int(v) for v in getattr(row, "box", (0, 0, 0, 0))]
        if x1 > x0 and y1 > y0:
            cv2.rectangle(out, (x0, y0), (x1, y1), (255, 0, 255), 1, cv2.LINE_AA)
        label = f"{getattr(row, 'label', '')}:{float(getattr(row, 'confidence', 0.0)):.2f}"
        if x1 > x0 and y1 > y0:
            cv2.putText(out, label, (x0, max(14, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(out, label, (x0, max(14, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1, cv2.LINE_AA)
    if title:
        cv2.putText(out, title, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2, cv2.LINE_AA)
        cv2.putText(out, title, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (32,32,32), 1, cv2.LINE_AA)
    return out


def _collect_text_only_erase_mask(result: TransparentBubbleResult) -> np.ndarray:
    shape = result.clear_mask.shape[:2]
    out = np.zeros(shape, np.uint8)
    for region in result.plan.applied_regions:
        if str(getattr(region, 'clear_mode', '')).strip().lower() != 'text_only':
            continue
        if region.clear_mask.shape != out.shape:
            mask = cv2.resize(region.clear_mask, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_NEAREST)
        else:
            mask = region.clear_mask
        out = np.maximum(out, mask)
    return out


def _write_transparent_reveal_debug_artifacts(
    page_root: Path, target: np.ndarray, result: TransparentBubbleResult, bubble_cfg,
    *, target_path: str | Path | None = None,
) -> dict[str, str]:
    # The page-flow has already paid for TARGET Koharu before this persistence
    # boundary. Reuse that exact page cache instead of launching a second RF-DETR
    # inference merely to draw diagnostics. Besides wasting CPU, the duplicate
    # inference can dominate/timeout an otherwise completed transparent run.
    stage_cache = PageStageCache(page_root, enabled=True)
    layout = collect_koharu_layout_evidence_cached(
        target, bubble_cfg, role='target',
        image_path=str(target_path) if target_path is not None else None,
        cache=stage_cache, cache_enabled=True, allow_missing=True,
    )
    shape = target.shape[:2]
    if bool(getattr(layout, 'available', False)):
        bubble_mask = layout.combined_mask(('bubble',), dilate_px=0)
        text_sfx_mask = layout.combined_mask(('text', 'sfx'), dilate_px=0)
        bubble_overlay = _draw_layout_items_overlay(target, layout.items, labels=('bubble',), title='Koharu bubble')
        text_sfx_overlay = _draw_layout_items_overlay(target, layout.items, labels=('text','sfx'), title='Koharu text / sfx')
    else:
        bubble_mask = np.zeros(shape, np.uint8)
        text_sfx_mask = np.zeros(shape, np.uint8)
        bubble_overlay = target.copy()
        text_sfx_overlay = target.copy()
        note = 'Koharu unavailable'
        for img in (bubble_overlay, text_sfx_overlay):
            cv2.putText(img, note, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2, cv2.LINE_AA)
            cv2.putText(img, note, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 1, cv2.LINE_AA)

    refined_text_erase = _collect_text_only_erase_mask(result)

    bubble_mask_path = page_root / 'koharu_bubble_mask.png'
    text_sfx_mask_path = page_root / 'koharu_text_sfx_mask.png'
    bubble_overlay_path = page_root / 'koharu_bubble_overlay.png'
    text_sfx_overlay_path = page_root / 'koharu_text_sfx_overlay.png'
    refined_text_erase_path = page_root / 'refined_jp_text_erase_mask.png'

    write_image(bubble_mask_path, bubble_mask)
    write_image(text_sfx_mask_path, text_sfx_mask)
    write_image(bubble_overlay_path, bubble_overlay)
    write_image(text_sfx_overlay_path, text_sfx_overlay)
    write_image(refined_text_erase_path, refined_text_erase)

    return {
        'koharu_bubble_mask': str(bubble_mask_path),
        'koharu_text_sfx_mask': str(text_sfx_mask_path),
        'koharu_bubble_overlay': str(bubble_overlay_path),
        'koharu_text_sfx_overlay': str(text_sfx_overlay_path),
        'refined_jp_text_erase_mask': str(refined_text_erase_path),
        'koharu_available': bool(getattr(layout, 'available', False)),
        'koharu_items': int(len(getattr(layout, 'items', []))),
        'koharu_bubble_pixels': int(cv2.countNonZero(bubble_mask)),
        'koharu_text_sfx_pixels': int(cv2.countNonZero(text_sfx_mask)),
        'refined_jp_text_erase_pixels': int(cv2.countNonZero(refined_text_erase)),
    }

def _write_semantic_artifacts(page_root: Path, target: np.ndarray, result: TransparentBubbleResult, semantic_cfg) -> dict[str, object]:
    payload = dict((result.plan.diagnostics or {}).get("semantic_layout") or {})
    if not payload or not bool(payload.get("available", False)):
        return {"available": False, "provider": str(payload.get("provider", "unavailable"))}
    artifacts: dict[str, object] = {
        "available": True,
        "provider": str(payload.get("provider", "unknown")),
        "block_count": int(len(payload.get("blocks", []) or [])),
    }
    if bool(getattr(semantic_cfg, "save_json", True)):
        semantic_json = page_root / "semantic_layout.json"
        save_json(semantic_json, payload)
        artifacts["semantic_layout_json"] = str(semantic_json)
    if bool(getattr(semantic_cfg, "save_overlay", False)):
        overlay = target.copy()
        for idx, row in enumerate(payload.get("blocks", []) or []):
            bbox = row.get("bbox", []) if isinstance(row, dict) else []
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                continue
            x0, y0, x1, y1 = [int(v) for v in bbox]
            action = str(row.get("action", "REVIEW"))
            color = (40,180,40) if action == "PROCESS" else ((40,40,230) if action == "IGNORE" else (0,180,230))
            cv2.rectangle(overlay, (x0,y0), (x1,y1), color, 2, cv2.LINE_AA)
            label = f"{idx}:{action} {row.get('raw_label','unknown')} {float(row.get('confidence',0.0)):.2f}"
            ty = max(16, y0 - 4)
            cv2.putText(overlay, label, (x0,ty), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255,255,255), 3, cv2.LINE_AA)
            cv2.putText(overlay, label, (x0,ty), cv2.FONT_HERSHEY_SIMPLEX, 0.44, color, 1, cv2.LINE_AA)
        overlay_path = page_root / "semantic_layout_overlay.png"
        write_image(overlay_path, overlay)
        artifacts["semantic_layout_overlay"] = str(overlay_path)
    return artifacts


def emit_aligned_overlay_page(
    config,
    pair: PagePair,
    page_root: str | Path,
    final_path: str | Path | None,
    mark: PageMark,
    *,
    source: np.ndarray,
    target: np.ndarray,
    registration: RegistrationResult,
    pair_check: PagePairingCheck,
    result: AlignedOverlayResult,
    requested_mode: str,
    planner_decision,
    cache_stats: dict[str, str],
) -> PageProject:
    """Persist one aligned-overlay candidate without invoking OCR/Mask.

    The pixel module owns no files.  This pipeline boundary and result_state
    own automatic artifacts/final output so manual Reveal can safely layer on
    top later.
    """
    page_root = Path(page_root)
    page_root.mkdir(parents=True, exist_ok=True)
    persistent_level = config.export.persistent_png_compression
    sparse_png = workspace_png_params(config.export.sparse_png_compression)
    local_final, book_final = commit_automatic_result(page_root, result.image, final_path, png_level=persistent_level)

    source_original = page_root / "source_original.png"
    target_original = page_root / "target_original.png"
    layer_path = page_root / "aligned_overlay_reveal_layer.png"
    mask_path = page_root / "aligned_overlay_reveal_mask.png"
    source_mask_path = page_root / "aligned_overlay_reveal_source_ink.png"
    hole_mask_path = page_root / "aligned_overlay_reveal_hole_mask.png"
    erase_mask_path = page_root / "aligned_overlay_reveal_erase_mask.png"
    regions_path = page_root / "aligned_overlay_reveal_regions.png"
    meta_path = page_root / "aligned_overlay_reveal.json"
    review_preview = page_root / "review_preview.png"
    target_clear_mask = page_root / "target_clear_mask.png"

    source_method = publish_independent_png(pair.source_path, source_original) if bool(getattr(config.export, "prefer_input_reflink", True)) else None
    target_method = publish_independent_png(pair.target_path, target_original) if bool(getattr(config.export, "prefer_input_reflink", True)) else None
    if source_method is None:
        write_workspace_png(source_original, source, level=persistent_level)
    if target_method is None:
        write_workspace_png(target_original, target, level=persistent_level)
    write_rgba(layer_path, result.layer_rgba, params=sparse_png)
    write_image(mask_path, result.erase_mask, params=sparse_png)
    write_image(source_mask_path, result.source_ink_mask, params=sparse_png)
    write_image(hole_mask_path, result.plan.full_raster_mask, params=sparse_png)
    publish_independent_file(mask_path, erase_mask_path)
    publish_independent_file(mask_path, target_clear_mask)
    write_workspace_png(regions_path, result.regions_overlay, level=persistent_level)

    # Aligned whole-page mode owns only its dedicated diagnostics.  Do not borrow
    # Transparent Reveal debug writers/artifacts.
    debug_artifacts: dict[str, str] = {}

    regions = [r.to_dict() for r in result.plan.regions]
    manual_candidates = list(result.diagnostics.get("manual_effect_candidates", []) or [])
    region_summary = _summarize_reveal_regions(regions)
    review_regions = [
        {
            "id": r.get("id", ""),
            "target_bbox": list(r.get("target_bbox", [])),
            "source_bbox": list(r.get("source_bbox", [])),
            "reason": r.get("reason", ""),
            "triage": r.get("triage", "REVIEW"),
            "review_level": "required" if r.get("triage") == "REJECT" else "recommended",
            "restorable": True,
            "editable": True,
        }
        for r in regions if r.get("triage") in {"REVIEW", "REJECT"}
    ]
    if config.export.save_review_preview_always:
        publish_independent_file(regions_path if review_regions else local_final, review_preview)
    else:
        review_preview.unlink(missing_ok=True)
        review_preview = regions_path if review_regions else local_final

    # A requested translation mode that returns the unchanged Japanese master
    # must not be treated as a successful translated page.  Fail safely while
    # preserving the original page for manual review or a different route.
    gate = _explicit_reveal_gate(bool(result.plan.accepted), result.image, target)
    qa = _aligned_overlay_review_qa(gate, result.plan.page_triage, region_summary, result, target)

    payload = {
        "schema": "manga_hd_translation_transfer.aligned_overlay_reveal.v2",
        "requested_mode": requested_mode,
        "used": bool(result.applied_count > 0),
        "accepted": bool(result.plan.accepted),
        "reason": result.plan.reason,
        "page_triage": result.plan.page_triage,
        "contract": str(result.diagnostics.get("contract", "target_upper_layer__bubble_holes__registered_cn_lower_layer")),
        "diagnostics": dict(result.diagnostics),
        "debug_artifacts": debug_artifacts,
        "regions": regions,
        "review_regions": review_regions,
        "coverage": region_summary,
        "manual_review_queue": list(region_summary.get("required_regions", [])),
        "manual_effect_candidates": manual_candidates,
        "planner": planner_decision.to_dict(),
        "page_pairing_check": pair_check.to_dict(),
    }
    save_json(meta_path, payload)

    artifacts = {
        "source_original": str(source_original),
        "target_original": str(target_original),
        "target_clear_mask": str(target_clear_mask),
        "aligned_overlay_reveal_layer": str(layer_path),
        "aligned_overlay_reveal_mask": str(mask_path),
        "aligned_overlay_reveal_source_ink": str(source_mask_path),
        "aligned_overlay_reveal_hole_mask": str(hole_mask_path),
        "aligned_overlay_reveal_erase_mask": str(erase_mask_path),
        "aligned_overlay_reveal_regions": str(regions_path),
        "aligned_overlay_reveal_json": str(meta_path),
        "review_preview": str(review_preview),
        "final": str(local_final),
        "book_final": str(book_final) if book_final is not None else str(local_final),
    }
    project = PageProject(
        page_id=stem_id(pair.target_path), pair=pair, registration=registration,
        source_blocks=[], target_blocks=[], source_bubbles=[], target_bubbles=[],
        source_units=[], target_units=[], matches=[], lettering=[], qa=qa,
        artifacts=artifacts,
        meta={
            "page_management": mark.to_dict(),
            "transfer_mode": requested_mode,
            "mode_contract": get_mode_contract(requested_mode).to_dict(),
            "transfer_planner": planner_decision.to_dict(),
            "page_pairing_check": pair_check.to_dict(),
            "aligned_overlay_reveal": payload,
            "direct_patch": {"used": False, "manual_effect_candidates": []},
            "mask_replace": {"used": False, "review_regions": []},
            "auto_applied_count": int(result.applied_count),
            "job_fingerprint": page_job_fingerprint(pair, config),
            "cache": dict(cache_stats),
            "layout_evidence": {
                "engine": primary_detector(config.bubbles),
                "preferred": True,
                "authority_policy": detector_strategy(config.bubbles),
                "auxiliary_detectors": auxiliary_detectors(config.bubbles),
                "legacy_preference_value": bool(getattr(config.bubbles, "prefer_koharu_layout", True)),
                "cache_enabled": bool(config.cache.bubbles) and bool(getattr(config.bubbles, "koharu_layout_cache_enabled", True)),
                "prefetch": str(cache_stats.get("layout_prefetch", "")),
                "source_cache": str(cache_stats.get("layout_source_cache", "")),
                "target_cache": str(cache_stats.get("layout_target_cache", "")),
                "ocr_independent": True,
            },
            "runtime": runtime_summary(config.runtime.device),
            "registration_route": registration.diagnostics.get("route", registration.method),
            "qa_summary": qa_summary(qa),
        },
    )
    aligned_exec_violations = mode_execution_violations(requested_mode, aligned_used=True)
    project.meta["mode_execution"] = {
        "pass": not bool(aligned_exec_violations), "violations": aligned_exec_violations,
        "direct_used": False, "mask_used": False, "reletter_used": False,
        "transparent_used": False, "aligned_used": True,
        "ocr_used": False,
        "ocr_source_route": "skipped_explicit_reveal_contract",
        "ocr_target_route": "skipped_explicit_reveal_contract",
    }
    aligned_violations = mode_artifact_violations(requested_mode, page_root, selected_strategy=planner_decision.strategy)
    project.meta["mode_isolation"] = {
        "pass": not bool(aligned_violations), "violations": aligned_violations,
        "requested_mode": requested_mode, "selected_strategy": str(planner_decision.strategy),
    }
    if aligned_violations:
        qa.append(QAItem("mode_artifact_leak", "error", "Aligned reveal workspace contains artifacts owned by another transfer mode.", meta={"violations": aligned_violations}))
        project.qa = qa
    project.meta["qa_summary"] = qa_summary(qa)
    save_json(page_root / "qa.json", {"summary": qa_summary(qa), "issues": [x.to_dict() for x in qa]})
    if config.export.save_project_json:
        save_json(page_root / "project.json", project.to_dict())
    return project

def emit_transparent_bubble_page(
    config,
    pair: PagePair,
    page_root: str | Path,
    final_path: str | Path | None,
    mark: PageMark,
    *,
    source: np.ndarray,
    target: np.ndarray,
    registration: RegistrationResult,
    pair_check: PagePairingCheck,
    result: TransparentBubbleResult,
    planner_decision,
    cache_stats: dict[str, str],
) -> PageProject:
    """Persist the explicit TARGET-alpha reveal route.

    The flattened final.png is the compatibility preview/publication image.
    final_rgba.png and jp_layer_rgba.png preserve the transparent TARGET top
    layer so a layer-aware viewer/editor can place cn_layer_rgb.png beneath it.
    """
    page_root = Path(page_root)
    page_root.mkdir(parents=True, exist_ok=True)
    persistent_level = config.export.persistent_png_compression
    sparse_png = workspace_png_params(config.export.sparse_png_compression)
    local_final, book_final = commit_automatic_result(page_root, result.image_rgb, final_path, png_level=persistent_level)

    source_original = page_root / "source_original.png"
    target_original = page_root / "target_original.png"
    final_rgba = page_root / "final_rgba.png"
    jp_layer = page_root / "jp_layer_rgba.png"
    cn_layer = page_root / "cn_layer_rgb.png"
    clear_mask = page_root / "clear_mask.png"
    target_clear_mask = page_root / "target_clear_mask.png"
    meta_path = page_root / "transparent_bubble_reveal.json"
    review_preview = page_root / "review_preview.png"

    source_method = publish_independent_png(pair.source_path, source_original) if bool(getattr(config.export, "prefer_input_reflink", True)) else None
    target_method = publish_independent_png(pair.target_path, target_original) if bool(getattr(config.export, "prefer_input_reflink", True)) else None
    if source_method is None:
        write_workspace_png(source_original, source, level=persistent_level)
    if target_method is None:
        write_workspace_png(target_original, target, level=persistent_level)
    write_rgba(final_rgba, result.image_rgba, params=sparse_png)
    if np.array_equal(result.image_rgba, result.jp_layer_rgba):
        publish_independent_file(final_rgba, jp_layer)
    else:
        write_rgba(jp_layer, result.jp_layer_rgba, params=sparse_png)
    write_workspace_png(cn_layer, result.cn_layer_rgb, level=persistent_level)
    write_image(clear_mask, result.clear_mask, params=sparse_png)
    if not atomic_hardlink(target_clear_mask, clear_mask):
        write_image(target_clear_mask, result.clear_mask, params=sparse_png)
    if config.export.save_debug or config.export.save_review_preview_always:
        write_workspace_png(review_preview, mask_overlay(target, result.clear_mask) if cv2.countNonZero(result.clear_mask) else target, level=persistent_level)
    else:
        review_preview.unlink(missing_ok=True)
        review_preview = local_final
    debug_artifacts = {}
    if config.export.save_debug:
        debug_artifacts = _write_transparent_reveal_debug_artifacts(page_root, target, result, config.bubbles, target_path=pair.target_path)
    semantic_artifacts = _write_semantic_artifacts(page_root, target, result, config.semantic)

    regions = [r.to_dict() for r in result.plan.regions]
    review_regions = [
        {
            "id": row.get("id", ""),
            "target_bbox": list(row.get("target_bbox", [])),
            "reason": row.get("reason", ""),
            "triage": row.get("triage", "REVIEW"),
            "applied": bool(row.get("applied", False)),
            "editable": True,
            "restorable": True,
        }
        for row in regions if row.get("triage") in {"REVIEW", "REJECT"}
    ]
    qa: list[QAItem] = []
    gate = _explicit_reveal_gate(bool(result.plan.accepted), result.image_rgb, target)
    if gate == "rejected":
        qa.append(QAItem(
            "transparent_bubble_reveal_rejected", "error",
            "Transparent reveal did not run; TARGET is unchanged and this page still needs translation review.",
            meta={"reason": result.plan.reason, "changed_pixels": 0, **dict(result.diagnostics)},
        ))
    elif gate == "no_effect":
        qa.append(QAItem(
            "transparent_bubble_reveal_no_effect", "error",
            "Transparent reveal produced no pixel changes; check Koharu SOURCE glyph masks or pre-cleaned TARGET before publication.",
            meta={"applied_count": result.applied_count, "changed_pixels": 0, **dict(result.diagnostics)},
        ))
    elif result.plan.page_triage == "REVIEW":
        qa.append(QAItem(
            "transparent_bubble_reveal_review", "warning",
            "Transparent bubble reveal completed with regions that require review.",
            meta={"applied_count": result.applied_count, **dict(result.diagnostics)},
        ))
    else:
        qa.append(QAItem(
            "transparent_bubble_reveal_safe", "info",
            "Transparent bubble reveal passed registration and page-area gates.",
            meta={"applied_count": result.applied_count},
        ))

    payload = {
        "schema": "manga_hd_translation_transfer.transparent_bubble_reveal.v1",
        "requested_mode": "transparent_bubble_reveal",
        "used": bool(result.plan.accepted and result.applied_count > 0),
        "accepted": bool(result.plan.accepted),
        "reason": result.plan.reason,
        "page_triage": result.plan.page_triage,
        "contract": ("aligned_cn_glyph_alpha_holes_on_jp_top"
                     if result.plan.diagnostics.get("glyph_reveal_only")
                     else "registered_cn_lower_layer__transparent_target_bubble_holes"),
        "source_detection_used": bool(result.plan.diagnostics.get("source_detector_used", False)),
        "target_only_detection": bool(result.plan.diagnostics.get("target_only_detection", True)),
        "diagnostics": dict(result.diagnostics),
        "regions": regions,
        "review_regions": review_regions,
        "planner": planner_decision.to_dict(),
        "page_pairing_check": pair_check.to_dict(),
    }
    save_json(meta_path, payload)

    artifacts = {
        "source_original": str(source_original),
        "target_original": str(target_original),
        "final": str(local_final),
        "book_final": str(book_final) if book_final is not None else str(local_final),
        "final_rgba": str(final_rgba),
        "jp_layer_rgba": str(jp_layer),
        "cn_layer_rgb": str(cn_layer),
        "clear_mask": str(clear_mask),
        "target_clear_mask": str(target_clear_mask),
        "transparent_bubble_reveal_json": str(meta_path),
        "review_preview": str(review_preview),
    }
    for key in ("koharu_bubble_mask", "koharu_text_sfx_mask", "koharu_bubble_overlay",
                "koharu_text_sfx_overlay", "refined_jp_text_erase_mask"):
        if key in debug_artifacts:
            artifacts[key] = str(debug_artifacts[key])
    if semantic_artifacts.get("semantic_layout_json"):
        artifacts["semantic_layout_json"] = str(semantic_artifacts["semantic_layout_json"])
    if semantic_artifacts.get("semantic_layout_overlay"):
        artifacts["semantic_layout_overlay"] = str(semantic_artifacts["semantic_layout_overlay"])
    project = PageProject(
        page_id=stem_id(pair.target_path), pair=pair, registration=registration,
        source_blocks=[], target_blocks=[], source_bubbles=[], target_bubbles=[],
        source_units=[], target_units=[], matches=[], lettering=[], qa=qa, artifacts=artifacts,
        meta={
            "page_management": mark.to_dict(),
            "transfer_mode": "transparent_bubble_reveal",
            "mode_contract": get_mode_contract("transparent_bubble_reveal").to_dict(),
            "transfer_planner": planner_decision.to_dict(),
            "page_pairing_check": pair_check.to_dict(),
            "transparent_bubble_reveal": payload,
            "transparent_reveal_debug": debug_artifacts,
            "semantic_layout": semantic_artifacts,
            "direct_patch": {"used": False, "manual_effect_candidates": []},
            "mask_replace": {"used": False, "review_regions": []},
            "auto_applied_count": int(result.applied_count),
            "job_fingerprint": page_job_fingerprint(pair, config),
            "cache": dict(cache_stats),
            "layout_evidence": {
                "engine": primary_detector(config.bubbles),
                "preferred": True,
                "authority_policy": detector_strategy(config.bubbles),
                "auxiliary_detectors": auxiliary_detectors(config.bubbles),
                "legacy_preference_value": bool(getattr(config.bubbles, "prefer_koharu_layout", True)),
                "cache_enabled": bool(config.cache.bubbles) and bool(getattr(config.bubbles, "koharu_layout_cache_enabled", True)),
                "prefetch": str(cache_stats.get("layout_prefetch", "")),
                "source_cache": str(cache_stats.get("layout_source_cache", "")),
                "target_cache": str(cache_stats.get("layout_target_cache", "")),
                "ocr_independent": True,
            },
            "runtime": runtime_summary(config.runtime.device),
            "registration_route": registration.diagnostics.get("route", registration.method),
            "qa_summary": qa_summary(qa),
        },
    )
    transparent_exec_violations = mode_execution_violations("transparent_bubble_reveal", transparent_used=True)
    project.meta["mode_execution"] = {
        "pass": not bool(transparent_exec_violations), "violations": transparent_exec_violations,
        "direct_used": False, "mask_used": False, "reletter_used": False,
        "transparent_used": True, "aligned_used": False,
        "ocr_used": False,
        "ocr_source_route": "skipped_explicit_reveal_contract",
        "ocr_target_route": "skipped_explicit_reveal_contract",
    }
    transparent_violations = mode_artifact_violations("transparent_bubble_reveal", page_root, selected_strategy=planner_decision.strategy)
    project.meta["mode_isolation"] = {
        "pass": not bool(transparent_violations), "violations": transparent_violations,
        "requested_mode": "transparent_bubble_reveal", "selected_strategy": str(planner_decision.strategy),
    }
    if transparent_violations:
        qa.append(QAItem("mode_artifact_leak", "error", "Transparent reveal workspace contains artifacts owned by another transfer mode.", meta={"violations": transparent_violations}))
        project.qa = qa
    project.meta["qa_summary"] = qa_summary(qa)
    save_json(page_root / "qa.json", {"summary": qa_summary(qa), "issues": [x.to_dict() for x in qa]})
    if config.export.save_project_json:
        save_json(page_root / "project.json", project.to_dict())
    return project

__all__ = ["emit_aligned_overlay_page", "emit_transparent_bubble_page"]
