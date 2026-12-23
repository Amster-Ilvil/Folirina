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
    append_photo_pair_evidence_qa,
)




def _resolve_mode_runtime_primitives(mode: str, *, direct_container_fast: bool):
    from . import masking_ops, inpainting_ops
    return "mask_replace", masking_ops, inpainting_ops, None, None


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










def run_transfer_execution_stage(
    *, config, pair, registration, pair_check, mode, mode_contract, source, target,
    source_blocks, target_blocks, source_units, target_units, matches, accepted,
    paired_diff, direct_container_fast, direct_container_plan, mask_source_bubbles,
    mask_target_bubbles, source_bubbles, target_bubbles,
    check_cancel, cancel_cb=None, trace=None, stage_cache=None, cache_stats: dict | None = None,
    source_path: str | None = None, target_path: str | None = None,
) -> TransferExecutionState:
    if str(mode or "").strip().lower() not in {"mask_replace", "auto"}:
        raise RuntimeError("mask_replace execution stage cannot execute mode=" + str(mode))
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
        inpaint_method = "direct-patch-no-inpaint" if direct_container_fast else "mask-replace-no-inpaint"
        inpaint_result = InpaintResult(target.copy(), inpaint_method, {"applied": mask_transfer.applied_count})
        lettering = []
        lettering_masks: list[np.ndarray] = []
        if direct_container_fast:
            qa = run_direct_patch_qa(
                pair, registration, source_units, mask_source_bubbles, mask_transfer.records,
                config.qa, config.direct_patch,
            )
        else:
            qa = run_mask_replace_qa(
                pair, registration, source_units, mask_source_bubbles, mask_transfer.records,
                config.qa, config.mask_replace,
            )
        if mode == "direct_patch" and direct_container_plan is not None and not direct_container_plan.safe_to_skip_other_paths:
            qa.append(QAItem(
                "direct_patch_partial_review", "warning",
                "Direct Patch applied only regions that passed the whole-raster safety gate, but one or more container-like regions were skipped for review.",
                meta={"diagnostics": dict(direct_container_plan.diagnostics)},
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
        )

    append_photo_pair_evidence_qa(
        qa, paired_diff=paired_diff, config=config, mode=mode, mode_contract=mode_contract,
        registration=registration, source_blocks=source_blocks, target_blocks=target_blocks,
        mask_transfer=mask_transfer,
    )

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
