from __future__ import annotations

"""Transfer renderer orchestration extracted from the main page pipeline.

Only sequencing, completion/fallback policy, clear-mask/inpaint coordination and
mode QA live here. Stable Direct/Mask/Reletter pixel renderer implementations
remain in their original modules and are called without algorithm rewrites.
"""

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from ...geometry import rasterize_polygon
from ...models import BubbleInstance, QAItem
from ...qa import run_direct_patch_qa, run_mask_replace_qa, run_page_qa
from .pixel_stage import run_pixel_transfer_stage, _merge_mask_transfer
from ...pipeline_transfer_authority import (
    collect_transfer_layout_authority,
    _filter_completion_pairs_by_koharu_authority,
    apply_target_koharu_protect_guard,
    apply_target_koharu_page_furniture_guard,
)
from ...pipeline_transfer_qa import (
    _append_koharu_semantic_coverage_qa,
    _registered_text_raster_equivalent,
    append_photo_pair_evidence_qa,
)




def _resolve_mode_runtime_primitives(mode: str, *, direct_container_fast: bool):
    from . import masking_ops, inpainting_ops
    return "direct_patch", masking_ops, inpainting_ops, None, None


@dataclass
class TransferExecutionState:
    mask_transfer: Any
    unseeded_white_pair_count: int
    completion_display_source: list[BubbleInstance]
    completion_display_target: list[BubbleInstance]
    transfer_rgba: np.ndarray
    fallback_matches: list[Any]
    rendered: np.ndarray
    inpaint_result: Any
    mask_result: Any
    lettering: list[Any]
    lettering_masks: list[np.ndarray]
    qa: list[QAItem]
    # Pixel-only modes have no OCR layout units.
    constrained_layout_units: int = 0
    target_layout_hint_units: int = 0






# Compatibility alias for tests/plugins written against the v2.3.11 symbol.
# Semantics are now the stronger OCR paper-first implementation.










def _layout_item_is_page_furniture(row: Any, evidence: Any) -> bool:
    """Return True for running header/footer text, never dialogue content.

    Keep this deliberately geometry-only and narrow.  It is used only by the
    zero-candidate QA downgrade; it never grants renderer authority or changes
    pixels on an ordinary Direct page.  The thresholds mirror the existing
    Koharu page-furniture protection contract.
    """
    if str(getattr(row, "label", "") or "").strip().lower() != "text":
        return False
    shape = (getattr(evidence, "diagnostics", {}) or {}).get("shape")
    box = getattr(row, "box", None)
    if not isinstance(shape, (list, tuple)) or len(shape) != 2:
        return False
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return False
    h, w = int(shape[0]), int(shape[1])
    x0, y0, x1, y1 = [int(v) for v in box]
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    narrow = bw <= w * 0.18
    short = bh <= h * 0.12
    edge = bool(y1 <= h * 0.10 or y0 >= h * 0.94)
    return bool(edge and narrow and short)


def _layout_text_is_sfx_alias(row: Any, evidence: Any) -> bool:
    """Return True when a low-level ``text`` item duplicates an SFX item.

    Koharu can emit the same stylised glyph group twice, once as ``sfx`` and once
    as ``text``.  When Direct is configured with SFX transfer disabled, that alias
    must not turn an otherwise SFX-only page into a blocking no-candidate error.
    This is geometry-based and does not suppress independent interior text.
    """
    if str(getattr(row, "label", "") or "").strip().lower() != "text":
        return False
    rm = getattr(row, "mask", None)
    rb = getattr(row, "box", None)
    if not isinstance(rm, np.ndarray) or cv2.countNonZero(rm) <= 0:
        return False
    for other in list(getattr(evidence, "items", []) or []):
        if str(getattr(other, "label", "") or "").strip().lower() != "sfx":
            continue
        om = getattr(other, "mask", None)
        if isinstance(om, np.ndarray) and om.shape == rm.shape and cv2.countNonZero(om) > 0:
            ra = max(1, int(cv2.countNonZero(rm)))
            oa = max(1, int(cv2.countNonZero(om)))
            inter = int(np.count_nonzero((rm > 0) & (om > 0)))
            area_similarity = min(ra, oa) / max(1, max(ra, oa))
            if inter / max(1, min(ra, oa)) >= 0.72 and area_similarity >= 0.50:
                return True
        ob = getattr(other, "box", None)
        if isinstance(rb, (list, tuple)) and len(rb) == 4 and isinstance(ob, (list, tuple)) and len(ob) == 4:
            ax0, ay0, ax1, ay1 = [float(v) for v in rb]
            bx0, by0, bx1, by1 = [float(v) for v in ob]
            ix0, iy0 = max(ax0, bx0), max(ay0, by0)
            ix1, iy1 = min(ax1, bx1), min(ay1, by1)
            inter = max(0.0, ix1-ix0) * max(0.0, iy1-iy0)
            aa = max(1.0, (ax1-ax0)*(ay1-ay0)); bb = max(1.0, (bx1-bx0)*(by1-by0))
            area_similarity = min(aa, bb) / max(1.0, max(aa, bb))
            if inter / max(1.0, min(aa, bb)) >= 0.82 and area_similarity >= 0.55:
                return True
    return False


def _layout_has_transferable_content(evidence: Any, *, include_sfx: bool = False) -> bool | None:
    """Return whether an available layout authority contains translatable semantics.

    ``None`` means the detector result is unavailable, so callers must keep the
    conservative zero-candidate QA error. Panels alone are structural evidence,
    not translation content. Running headers/page numbers are publication
    furniture and therefore do not make an SFX-only page translatable.
    """
    if evidence is None or not bool(getattr(evidence, "available", False)):
        return None
    labels = {"bubble", "text"}
    if include_sfx:
        labels.add("sfx")
    for row in list(getattr(evidence, "items", []) or []):
        label = str(getattr(row, "label", "") or "").strip().lower()
        if label not in labels:
            continue
        if label == "text":
            if _layout_item_is_page_furniture(row, evidence):
                continue
            if not include_sfx and _layout_text_is_sfx_alias(row, evidence):
                continue
        return True
    return False


def _layout_transferable_items(evidence: Any, *, include_sfx: bool = False) -> list[Any] | None:
    if evidence is None or not bool(getattr(evidence, "available", False)):
        return None
    labels = {"bubble", "text"}
    if include_sfx:
        labels.add("sfx")
    out = []
    for row in list(getattr(evidence, "items", []) or []):
        label = str(getattr(row, "label", "") or "").strip().lower()
        if label not in labels:
            continue
        if label == "text":
            if _layout_item_is_page_furniture(row, evidence):
                continue
            if not include_sfx and _layout_text_is_sfx_alias(row, evidence):
                continue
        out.append(row)
    return out


def _aggregate_registered_text_union_equivalent(
    *, source_rows: list[Any], target_rows: list[Any], registration: Any,
    source_image: np.ndarray | None, target_image: np.ndarray | None,
    strict_equivalent_count: int,
) -> bool:
    """Prove a text-heavy zero-output page is globally unchanged after registration.

    Koharu may split the same printed diagram/caption differently between two scans
    (Vol.04 p0179 class), so exact detector counts are not a reliable equivalence
    criterion.  This fallback grants **no write authority**.  It only validates an
    already-zero-output Direct page when: registration is strong, every TARGET text
    groups independently match a SOURCE raster, and the union of every bilateral
    text raw-box is nearly identical after tolerant stroke comparison.

    A translated page with even one genuinely changed label raises the union stroke
    delta and therefore remains publication-blocking.
    """
    if source_image is None or target_image is None or registration is None:
        return False
    if not isinstance(source_image, np.ndarray) or not isinstance(target_image, np.ndarray):
        return False
    if source_image.ndim != 3 or target_image.ndim != 3:
        return False
    if not source_rows or not target_rows or max(len(source_rows), len(target_rows)) > 20:
        return False
    if min(len(source_rows), len(target_rows)) <= 0:
        return False
    if max(len(source_rows), len(target_rows)) / max(1, min(len(source_rows), len(target_rows))) > 2.0:
        return False
    # A single unmatched/changed target label is enough to make the page
    # non-equivalent. A 40% quorum let one short translated label hide inside a
    # page of unchanged diagram text (for example CN -> JP with similar strokes).
    # Keep the no-op fail-closed: every target text item must have a strict
    # registered SOURCE raster match before the aggregate detector-split check.
    if strict_equivalent_count < len(target_rows):
        return False
    try:
        if float(getattr(registration, "confidence", 0.0) or 0.0) < 0.85:
            return False
        matrix = np.asarray(getattr(registration, "matrix", None), dtype=np.float64)
        if matrix.shape != (3, 3):
            return False
    except Exception:
        return False

    h, w = target_image.shape[:2]
    gate = np.zeros((h, w), np.uint8)

    def _paint_box(box) -> None:
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            return
        x0, y0, x1, y1 = [float(v) for v in box]
        ix0=max(0, int(np.floor(x0))-4); iy0=max(0, int(np.floor(y0))-4)
        ix1=min(w, int(np.ceil(x1))+4); iy1=min(h, int(np.ceil(y1))+4)
        if ix1 > ix0 and iy1 > iy0:
            gate[iy0:iy1, ix0:ix1] = 255

    for row in target_rows:
        meta=getattr(row, "meta", {}) or {}
        _paint_box(list(meta.get("raw_box") or getattr(row, "box", ()) or ()))
    for row in source_rows:
        meta=getattr(row, "meta", {}) or {}
        raw=list(meta.get("raw_box") or getattr(row, "box", ()) or ())
        if len(raw) != 4:
            continue
        pts=np.asarray([[float(raw[0]),float(raw[1])],[float(raw[2]),float(raw[1])],
                        [float(raw[2]),float(raw[3])],[float(raw[0]),float(raw[3])]],
                       np.float32).reshape(-1,1,2)
        mapped=cv2.perspectiveTransform(pts,matrix).reshape(-1,2)
        if mapped.size == 0 or not np.all(np.isfinite(mapped)):
            continue
        _paint_box([float(mapped[:,0].min()),float(mapped[:,1].min()),
                    float(mapped[:,0].max()),float(mapped[:,1].max())])

    gate_pixels=int(cv2.countNonZero(gate))
    if gate_pixels < 128:
        return False
    gate_ratio=float(gate_pixels / max(1, h*w))
    if gate_ratio > 0.18:
        return False

    aligned=cv2.warpPerspective(
        source_image, matrix, (w,h), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(255,255,255),
    )
    ag=cv2.cvtColor(aligned,cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg=cv2.cvtColor(target_image,cv2.COLOR_BGR2GRAY).astype(np.float32)
    ah=ag-cv2.GaussianBlur(ag,(0,0),4)
    bh=bg-cv2.GaussianBlur(bg,(0,0),4)
    mask=gate > 0
    A=ah[mask]; B=bh[mask]
    if A.size < 128 or B.size != A.size or float(A.std()) < 1.0 or float(B.std()) < 1.0:
        return False
    corr=float(np.mean(((A-float(A.mean()))/float(A.std()))*((B-float(B.mean()))/float(B.std()))))
    if corr < 0.65:
        return False

    ad=(ah < -18.0) & mask
    bd=(bh < -18.0) & mask
    if min(int(np.count_nonzero(ad)), int(np.count_nonzero(bd))) < 80:
        return False
    k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
    an=cv2.dilate(ad.astype(np.uint8)*255,k) > 0
    bn=cv2.dilate(bd.astype(np.uint8)*255,k) > 0
    unique=(ad & ~bn) | (bd & ~an)
    union=ad | bd
    change_ratio=float(np.count_nonzero(unique) / max(1, int(np.count_nonzero(union))))
    return bool(change_ratio <= 0.06)


def _verified_equivalent_text_only_noop(
    *, source_evidence: Any, target_evidence: Any, registration: Any,
    source_image: np.ndarray | None, target_image: np.ndarray | None,
    include_sfx: bool = False,
) -> bool:
    """Prove that zero-output Direct only contains unchanged bilateral scene/SFX text.

    Koharu occasionally labels stylised SFX as plain ``text`` or splits a
    text-heavy diagram differently between scans.  Do not turn that into a
    blocking no-candidate error when SOURCE and TARGET contain the same registered
    raster.  This grants no write authority; it only validates an already-zero-
    output page.
    """
    src = _layout_transferable_items(source_evidence, include_sfx=include_sfx)
    dst = _layout_transferable_items(target_evidence, include_sfx=include_sfx)
    if src is None or dst is None or not src or not dst:
        return False
    if any(str(getattr(r, "label", "") or "").strip().lower() != "text" for r in src + dst):
        return False

    strict = [
        _registered_text_raster_equivalent(
            row, source_evidence, registration,
            source_image=source_image, target_image=target_image,
            min_raw_overlap=0.78, min_corr=0.55, min_dark_f1=0.82,
        )
        for row in dst
    ]
    if len(src) == len(dst) and len(src) <= 4 and all(strict):
        return True
    return _aggregate_registered_text_union_equivalent(
        source_rows=src, target_rows=dst, registration=registration,
        source_image=source_image, target_image=target_image,
        strict_equivalent_count=sum(bool(x) for x in strict),
    )


def _downgrade_verified_empty_direct_qa(
    qa: list[QAItem], *, source_evidence: Any, target_evidence: Any, include_sfx: bool = False,
    registration: Any = None, source_image: np.ndarray | None = None, target_image: np.ndarray | None = None,
) -> list[QAItem]:
    source_has = _layout_has_transferable_content(source_evidence, include_sfx=include_sfx)
    target_has = _layout_has_transferable_content(target_evidence, include_sfx=include_sfx)
    verified_empty = source_has is False and target_has is False
    equivalent_text_only = False
    if not verified_empty:
        equivalent_text_only = _verified_equivalent_text_only_noop(
            source_evidence=source_evidence, target_evidence=target_evidence, registration=registration,
            source_image=source_image, target_image=target_image, include_sfx=include_sfx,
        )
    if not verified_empty and not equivalent_text_only:
        return qa
    out = [item for item in qa if item.code != "direct_patch_no_candidates"]
    if len(out) != len(qa):
        out.append(QAItem(
            "direct_patch_no_transfer_content", "info",
            "SOURCE and TARGET layout authority verify that zero-output Direct has no translated content to apply; TARGET is intentionally preserved.",
            meta={
                "source_layout_available": True, "target_layout_available": True,
                "equivalent_text_only": bool(equivalent_text_only),
            },
        ))
    return out

def _pair_mismatch_is_safe_verified_empty_noop(
    *, pair_check: Any, qa: list[QAItem], mask_transfer: Any
) -> bool:
    """Allow a structurally verified *zero-output* Direct page to remain non-blocking.

    A low edge score can happen when the same physical illustration exists in two
    editions with different screentone/scan rendering.  When Direct has already
    been independently verified as an intentional no-op, and no destructive
    pixels were written, treating that low edge score as a publication blocker is
    contradictory.  Keep the mismatch visible as a warning, but only when the
    structural and registration evidence are both strong.
    """
    if pair_check is None or bool(getattr(pair_check, "same_page", True)):
        return False
    if not any(str(getattr(item, "code", "")) == "direct_patch_no_transfer_content" for item in qa):
        return False
    if mask_transfer is None:
        return False
    if int(getattr(mask_transfer, "applied_count", 0) or 0) != 0:
        return False
    composite = getattr(mask_transfer, "composite_mask", None)
    if composite is not None and cv2.countNonZero(composite) != 0:
        return False
    structure = float(getattr(pair_check, "structure_score", 0.0) or 0.0)
    registration_score = float(getattr(pair_check, "registration_score", 0.0) or 0.0)
    return structure >= 0.95 and registration_score >= 0.78


def run_transfer_execution_stage(
    *, config, pair, registration, pair_check, mode, mode_contract, source, target,
    source_blocks, target_blocks, source_units, target_units, matches, accepted,
    paired_diff, direct_container_fast, direct_container_plan, mask_source_bubbles,
    mask_target_bubbles, source_bubbles, target_bubbles,
    check_cancel, cancel_cb=None, trace=None, stage_cache=None, cache_stats: dict | None = None,
    source_path: str | None = None, target_path: str | None = None,
) -> TransferExecutionState:
    if str(mode or "").strip().lower() not in {"direct_patch", "auto"}:
        raise RuntimeError("direct_patch execution stage cannot execute mode=" + str(mode))
    runtime_owner, masking_ops, inpainting_ops, lettering_ops, ocr_cleanup_ops = _resolve_mode_runtime_primitives(
        mode, direct_container_fast=direct_container_fast
    )
    MaskBuildResult = masking_ops.MaskBuildResult
    build_clear_mask = masking_ops.build_clear_mask
    InpaintResult = inpainting_ops.InpaintResult
    inpaint_image = inpainting_ops.inpaint_image
    if lettering_ops is not None:
        composite_text = lettering_ops.composite_text
        fit_text = lettering_ops.fit_text
        polygon_safe_mask = lettering_ops.polygon_safe_mask
        textbox_safe_mask = lettering_ops.textbox_safe_mask
    else:
        composite_text = fit_text = polygon_safe_mask = textbox_safe_mask = None
    _ocr_paper_first_clear = getattr(ocr_cleanup_ops, "_ocr_paper_first_clear", None) if ocr_cleanup_ops is not None else None
    if cache_stats is not None:
        cache_stats["active_runtime_capsule"] = runtime_owner
    # Semantic authority is evidence-only and lives behind a dedicated boundary.
    # Auxiliary detectors never gain destructive ownership.
    authority = collect_transfer_layout_authority(
        config=config, source=source, target=target, stage_cache=stage_cache,
        cache_stats=cache_stats, source_path=source_path, target_path=target_path, registration=registration,
    )
    source_layout_authority = authority.source
    target_layout_authority = authority.target

    check_cancel(cancel_cb, "before_transfer")
    pixel_state = run_pixel_transfer_stage(
        config=config, pair_check=pair_check, registration=registration, mode=mode,
        mode_contract=mode_contract, source=source, target=target, source_blocks=source_blocks,
        target_blocks=target_blocks, source_units=source_units, target_units=target_units,
        matches=matches, accepted=accepted, paired_diff=paired_diff,
        direct_container_fast=direct_container_fast, direct_container_plan=direct_container_plan,
        mask_source_bubbles=mask_source_bubbles, mask_target_bubbles=mask_target_bubbles,
        target_bubbles=target_bubbles, source_layout_authority=source_layout_authority,
        target_layout_authority=target_layout_authority, stage_cache=stage_cache,
        cache_stats=cache_stats, target_path=target_path,
    )
    mask_transfer = pixel_state.mask_transfer
    koharu_protect_diag = apply_target_koharu_protect_guard(
        mask_transfer, target, target_layout_authority, allow_dilate_px=12,
    ) if mask_transfer is not None else {"enabled": False, "protect_pixels": 0, "restored_pixels": 0, "mask_pixels_removed": 0}
    if cache_stats is not None:
        cache_stats["koharu_target_protect_guard"] = dict(koharu_protect_diag)
    koharu_page_furniture_diag = apply_target_koharu_page_furniture_guard(
        mask_transfer, target, target_layout_authority,
    ) if mask_transfer is not None else {"enabled": False, "protected_items": 0, "restored_pixels": 0}
    if cache_stats is not None:
        cache_stats["koharu_page_furniture_guard"] = dict(koharu_page_furniture_diag)
    unseeded_white_pair_count = pixel_state.unseeded_white_pair_count
    completion_display_source = pixel_state.completion_display_source
    completion_display_target = pixel_state.completion_display_target
    transfer_rgba = pixel_state.transfer_rgba
    fallback_matches = pixel_state.fallback_matches
    semantic_layout_evidence = pixel_state.semantic_layout_evidence

    # Strict pixel modes never become OCR text renderers just because no safe
    # pixel transfer was found. Auto may orchestrate Direct→Mask, but Reletter
    # is a separate explicit mode. Preserve TARGET and surface QA/review instead.
    if mode in {"auto", "mask_replace", "direct_patch"} and mask_transfer is None:
        fallback_matches = []
        operation_mask = np.zeros(target.shape[:2], np.uint8)
        rendered = target.copy()
        mask_result = MaskBuildResult(
            mask=operation_mask, per_unit={}, clipped_pixels=0, source_pixels=0,
        )
        inpaint_result = InpaintResult(target.copy(), f"{mode}-no-safe-pixel-transfer", {"applied": 0})
        lettering = []
        lettering_masks = []
        qa = run_mask_replace_qa(
            pair, registration, source_units, mask_source_bubbles, [],
            config.qa, config.mask_replace,
        )
        qa.append(QAItem(
            "strict_mode_no_safe_transfer", "warning",
            "No safe pixel/mask transfer was found; TARGET was preserved. Reletter was not invoked because the selected mode is isolated.",
            meta={"requested_mode": mode},
        ))
    elif mode in {"auto", "direct_patch", "mask_replace"} and not fallback_matches:
        assert mask_transfer is not None
        rendered = mask_transfer.image.copy()
        operation_mask = mask_transfer.composite_mask
        mask_result = MaskBuildResult(
            mask=operation_mask,
            per_unit={},
            clipped_pixels=0,
            source_pixels=int(cv2.countNonZero(operation_mask)),
        )
        # No Japanese inpainting is needed: the aligned Chinese bubble interior
        # itself covers the Japanese text. Keep the untouched HD page as base layer.
        inpaint_method = "direct-patch-no-inpaint" if mode == "direct_patch" else "mask-replace-no-inpaint"
        inpaint_result = InpaintResult(target.copy(), inpaint_method, {"applied": mask_transfer.applied_count})
        lettering = []
        lettering_masks: list[np.ndarray] = []
        if mode == "direct_patch":
            # Whole-container Direct and semantic-only Direct have different
            # candidate identities.  In semantic-only mode Koharu records own
            # completion; do not demand that the rejected source-bubble plan also
            # produced a matching Direct container record.
            qa_source_bubbles = mask_source_bubbles if direct_container_fast else []
            qa = run_direct_patch_qa(
                pair, registration, source_units, qa_source_bubbles, mask_transfer.records,
                config.qa, config.direct_patch,
            )
            if not list(getattr(mask_transfer, "records", []) or []):
                qa = _downgrade_verified_empty_direct_qa(
                    qa, source_evidence=source_layout_authority, target_evidence=target_layout_authority,
                    include_sfx=bool(getattr(config.direct_patch, "koharu_semantic_include_sfx", False)),
                    registration=registration, source_image=source, target_image=target,
                )
        else:
            qa = run_mask_replace_qa(
                pair, registration, source_units, mask_source_bubbles, mask_transfer.records,
                config.qa, config.mask_replace,
            )
        if mode == "direct_patch" and direct_container_plan is not None and not direct_container_plan.safe_to_skip_other_paths:
            semantic_applied = sum(
                1 for r in list(getattr(mask_transfer, "records", []) or [])
                if bool(getattr(r, "applied", False))
                and bool((getattr(r, "meta", {}) or {}).get("semantic_completion"))
            )
            qa.append(QAItem(
                "direct_patch_partial_review", "warning",
                "Direct whole-container planning was not publication-safe; only bounded Direct/Koharu semantic recovery was allowed and remaining regions require review.",
                meta={
                    "diagnostics": dict(direct_container_plan.diagnostics),
                    "semantic_applied": int(semantic_applied),
                    "direct_semantic_only": bool(not direct_container_fast),
                },
            ))
    # v2.0.93: QA must validate semantic *coverage*, not only the subset of
    # regions that earlier matchers happened to accept.  This makes a strong
    # Koharu hit that was silently dropped by Paired Diff visible as incomplete.
    qa_layout_evidence = semantic_layout_evidence or target_layout_authority
    if (
        mask_transfer is not None
        and qa_layout_evidence is not None
        and bool(getattr(qa_layout_evidence, "available", False))
        and mode in {"auto", "direct_patch", "mask_replace"}
    ):
        semantic_qa_cfg = config.direct_patch if direct_container_fast else config.mask_replace
        _append_koharu_semantic_coverage_qa(
            qa, evidence=qa_layout_evidence, mask_transfer=mask_transfer,
            shape=target.shape[:2], cfg=semantic_qa_cfg, stats=cache_stats,
            source_evidence=source_layout_authority, registration=registration,
            source_image=source, target_image=target,
        )

    if mode == "direct_patch" and mask_transfer is not None:
        for record in mask_transfer.records:
            if getattr(record, "reason", "") == "unsafe_semantic_telea_brightening":
                qa.append(QAItem(
                    "direct_unsafe_semantic_telea_brightening", "error",
                    "Unsafe brightening contradicted by both SOURCE and TARGET. Region left unchanged; review required.",
                    unit_id=record.source_bubble_id,
                    meta={"target": record.target_bubble_id, **(record.meta.get("telea_brightening_guard") or {})},
                ))

    append_photo_pair_evidence_qa(
        qa, paired_diff=paired_diff, config=config, mode=mode, mode_contract=mode_contract,
        registration=registration, source_blocks=source_blocks, target_blocks=target_blocks,
        mask_transfer=mask_transfer,
    )

    # A verified SOURCE/TARGET page mismatch is qualitatively different from
    # ordinary low registration or an empty Direct candidate set.  Surface one
    # explicit blocking error so the UI/review layer points the user at the
    # physical page mapping instead of implying that the transfer algorithm
    # merely failed to find a bubble.  This is intentionally applied *after*
    # semantic coverage QA so no generic diagnostics can obscure the root cause.
    if mode == "direct_patch" and pair_check is not None and not bool(getattr(pair_check, "same_page", True)):
        drop_codes = {
            "registration_low_confidence",
            "page_pair_low_confidence",
            "direct_patch_no_candidates",
            "direct_patch_partial_review",
        }
        qa = [item for item in qa if str(getattr(item, "code", "")) not in drop_codes]
        pair_meta = {
            "structure_score": float(getattr(pair_check, "structure_score", 0.0) or 0.0),
            "edge_score": float(getattr(pair_check, "edge_score", 0.0) or 0.0),
            "registration_score": float(getattr(pair_check, "registration_score", 0.0) or 0.0),
            "source_path": str(source_path or ""),
            "target_path": str(target_path or ""),
        }
        if _pair_mismatch_is_safe_verified_empty_noop(
            pair_check=pair_check, qa=qa, mask_transfer=mask_transfer
        ):
            qa.append(QAItem(
                "page_pair_verification_low_edge_safe_noop", "warning",
                "Page-pair edge confidence is low, but both layout authorities verify an empty Direct page, structural/registration evidence is strong, and no destructive pixels were written; TARGET is preserved unchanged.",
                value=float(getattr(pair_check, "confidence", 0.0) or 0.0),
                threshold=float((getattr(pair_check, "diagnostics", {}) or {}).get("threshold", 0.72) or 0.72),
                meta=pair_meta,
            ))
        else:
            qa.append(QAItem(
                "page_pair_verification_failed", "error",
                "SOURCE and TARGET are not the same physical manga page. Destructive transfer is blocked; fix page mapping before continuing.",
                value=float(getattr(pair_check, "confidence", 0.0) or 0.0),
                threshold=float((getattr(pair_check, "diagnostics", {}) or {}).get("threshold", 0.72) or 0.72),
                meta=pair_meta,
            ))

    return TransferExecutionState(
        mask_transfer=mask_transfer,
        unseeded_white_pair_count=unseeded_white_pair_count,
        completion_display_source=completion_display_source,
        completion_display_target=completion_display_target,
        transfer_rgba=transfer_rgba,
        fallback_matches=fallback_matches,
        rendered=rendered,
        inpaint_result=inpaint_result,
        mask_result=mask_result,
        lettering=lettering,
        lettering_masks=lettering_masks,
        qa=qa,
    )


__all__ = ["TransferExecutionState", "run_transfer_execution_stage"]
