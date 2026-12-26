from __future__ import annotations

"""Single-page application flow orchestration.

This module owns only the sequencing between already-isolated pipeline stages.
It deliberately does not implement registration, OCR, matching, rendering,
composition, persistence algorithms, or renderer internals.
"""

from pathlib import Path
from typing import Callable
import time
import cv2
import numpy as np

from .config import PipelineConfig
from .layout_evidence import (
    prepare_page_layout_evidence, collect_koharu_layout_evidence_cached, classify_layout_authority,
    koharu_semantic_text_ink_mask, require_reliable_primary_layout,
)
from .detector_policy import (
    STRATEGY_ALWAYS, auxiliary_detectors, detector_strategy, primary_detector, koharu_is_primary,
)
from .mode_contracts import get_mode_contract, mode_ocr_execution_violations
from .models import PagePair, PageProject, QAItem
from .page_management import PageMark
from .pipeline_page_prep import prepare_workspace, load_page_inputs
from .pipeline_bubble_service import primary_bubbles_cached
from .pipeline_route_stage import run_page_route_stage
from .pipeline_content_gate import source_has_no_transferable_text
from .ocr import NullOCRBackend
from .pipeline_registration_service import register_page_cached, verify_same_page
from .page_pairing import refine_pairing_with_layout_evidence
from .pipeline_paired_diff_service import run_paired_diff_stage
from .pipeline_text_stage import run_text_stage
from .pipeline_match_service import run_text_matching_stage
from .pipeline_transfer_execution import run_transfer_execution_stage
from .pipeline_transfer_composition import compose_transfer_state
from .pipeline_project_assembly import assemble_page_project, finalize_page_project
from .pipeline_artifact_export import export_page_artifacts
from .storage_clone import workspace_png_params, write_workspace_png
from .koharu_sfx_cleanup import clean_koharu_text_on_flat_backgrounds
from .lama_manga_runtime import inpaint_koharu_text, status as lama_manga_status
from .colored_target_composition import compose_coloured_containers




def _layout_region_kind_for_unit(unit) -> str:
    """Map OCR/reletter units to Koharu's bubble vs free-text authority domain.

    Target-driven Reletter regions use geometry=reletter_text_region even when
    they are narration/speech inside a detected bubble. Treating that geometry
    as free_text raises the text-overlap threshold and can incorrectly PROTECT
    a valid matched bubble. Bubble membership and speech/narration semantics are
    therefore authoritative before the low-level geometry tag.
    """
    meta = dict(getattr(unit, "meta", {}) or {})
    geometry = str(meta.get("geometry") or "").strip().lower()
    kind = str(getattr(unit, "kind", "") or meta.get("kind") or "").strip().lower()
    bubble_id = str(getattr(unit, "bubble_id", "") or meta.get("bubble_id") or "").strip()
    if bubble_id:
        return "bubble"
    if geometry == "bubble":
        return "bubble"
    if kind in {"speech", "narration", "dialogue", "dialog"}:
        return "bubble"
    return "free_text"


def run_page_flow(
    *,
    config: PipelineConfig,
    pair: PagePair,
    page_root: str | Path,
    final_path: str | Path | None = None,
    page_mark: PageMark | dict | None = None,
    cancel_cb=None,
    progress_cb=None,
    prefetched_images=None,
    trace=None,
    check_cancel: Callable | None = None,
    passthrough_page: Callable,
    get_source_backend: Callable,
    get_target_backend: Callable,
) -> PageProject:
    """Run one already-transaction-wrapped page without owning domain algorithms."""

    if check_cancel is None:
        check_cancel = lambda _cb, _stage="": None

    flow_started = time.perf_counter()
    stage_timings: dict[str, float] = {}

    def _stage_done(name: str, started: float) -> None:
        stage_timings[str(name)] = round(max(0.0, time.perf_counter() - started), 6)

    def _attach_timings(project: PageProject) -> PageProject:
        payload = {
            "schema": "folirina.stage_timings.v1",
            "seconds": dict(stage_timings),
            "total_through_current_stage_seconds": round(max(0.0, time.perf_counter() - flow_started), 6),
        }
        if isinstance(getattr(project, "meta", None), dict):
            project.meta["stage_timings"] = payload
        if trace is not None:
            trace.event("stage_timings", **payload)
        return project

    def emit_progress(percent: int, stage: str, message: str) -> None:
        if progress_cb is None:
            return
        try:
            progress_cb(int(max(0, min(100, percent))), str(stage), str(message))
        except Exception:
            # UI progress must never be able to fail a page transaction.
            pass

    mode = config.transfer.mode.lower().strip()
    stage_started = time.perf_counter()
    emit_progress(2, "workspace", "准备页面工作区")
    mode_contract = get_mode_contract(mode)
    prepared = prepare_workspace(pair, page_root, page_mark, mode=mode)
    page_root = prepared.page_root
    mark = prepared.mark
    review_mode_archive = prepared.review_mode_archive
    stale_mode_cleanup = prepared.stale_mode_cleanup
    if trace is not None:
        trace.event(
            "workspace_prepared", selected_mode=mode,
            stale_mode_cleanup=prepared.stale_mode_cleanup,
            review_mode_archive=prepared.review_mode_archive,
        )
    check_cancel(cancel_cb, "before_page")
    if not mark.should_process:
        emit_progress(100, "skip", "页面已标记跳过")
        _stage_done("workspace_decode", stage_started)
        return _attach_timings(passthrough_page(pair, page_root, final_path, mark))

    inputs = load_page_inputs(pair, page_root, config, prefetched_images=prefetched_images)
    authority_source_path = inputs.authority_source_path
    source_path_local = inputs.source_path_local
    target_path_local = inputs.target_path_local
    authority_source = inputs.authority_source
    source = inputs.source
    target = inputs.target
    replace_source_specs = inputs.replace_source_specs
    secondary_source_available = inputs.secondary_source_available
    stage_cache = inputs.stage_cache
    cache_stats = inputs.cache_stats
    if trace is not None:
        trace.event(
            "images_loaded", source_shape=list(source.shape), target_shape=list(target.shape),
            source_path=str(authority_source_path), target_path=str(target_path_local),
        )
    source_exclusion_diag = None
    exclusion_dir = str(getattr(config.direct_patch, 'approved_source_exclusion_dir', '') or '').strip()
    if mode == 'direct_patch' and exclusion_dir:
        from .approved_source_exclusion import load_approved_source
        source, filtered_path, source_exclusion_diag = load_approved_source(exclusion_dir, source, target, page_root)
        if filtered_path is not None:
            source_path_local = filtered_path
        # No unapproved alternate may bypass a pair-bound exclusion.
        replace_source_specs = []
        secondary_source_available = False
        if trace is not None:trace.event('approved_source_exclusion', **source_exclusion_diag)
    check_cancel(cancel_cb, "after_decode")
    emit_progress(9, "decode", "已读取 SOURCE / TARGET")
    _stage_done("workspace_decode", stage_started)

    stage_started = time.perf_counter()
    emit_progress(12, "registration", "正在配准 SOURCE / TARGET")
    registration = register_page_cached(
        pair, authority_source if source_exclusion_diag is not None else source, target, config.registration, cache=stage_cache,
        cache_enabled=bool(config.cache.registration), stats=cache_stats,
    )
    if trace is not None:
        trace.event(
            "registration_done", registration_confidence=float(registration.confidence),
            registration_method=str(registration.method), cache=cache_stats.get("registration", ""),
        )
    check_cancel(cancel_cb, "after_registration")
    emit_progress(24, "registration", f"配准完成 · {registration.method} · {registration.confidence:.3f}")
    pair_check = verify_same_page(authority_source if source_exclusion_diag is not None else source, target, registration, config.pairing)
    _stage_done("registration", stage_started)
    if mode == "direct_patch" and bool(getattr(config.direct_patch,"mr_compat_direct",False)):
        from .modes.direct_patch.mr_route import run
        project=run(config,pair,page_root,final_path,mark,source,target,registration,pair_check,cache_stats,
                    cancel_cb=cancel_cb,check_cancel=check_cancel,emit_progress=emit_progress,source_exclusion=source_exclusion_diag is not None)
        return _attach_timings(project)
    if mode == "mtu_replace":
        from .modes.mtu_replace.route import run_page
        stage_started = time.perf_counter()
        project = run_page(
            config, pair, page_root, final_path, mark, source=source, target=target,
            registration=registration, pair_check=pair_check, cache_stats=cache_stats,
            cancel_cb=cancel_cb, check_cancel=check_cancel, emit_progress=emit_progress,
        )
        _stage_done("mtu_replace", stage_started)
        emit_progress(96, "mtu_replace", "MTU 结果已写入工作区")
        return _attach_timings(project)
    stage_started = time.perf_counter()
    emit_progress(27, "layout", "正在运行主布局检测器")

    # v2.0.91: run the selected primary detector before any mode-specific
    # detector/OCR route.  Koharu receives its richer SOURCE+TARGET layout
    # prefetch when it is primary.  A non-Koharu primary is cached as bubble
    # geometry first; Koharu auxiliary evidence is never allowed to run before it.
    selected_primary = primary_detector(config.bubbles)
    koharu_target_evidence = None
    koharu_source_evidence = None
    if selected_primary == "koharu_layout":
        layout_prefetch = prepare_page_layout_evidence(
            mode, source, target, source_path=source_path_local, target_path=target_path_local,
            bubble_cfg=config.bubbles, cache=stage_cache,
            cache_enabled=bool(config.cache.bubbles) and bool(getattr(config.bubbles, "koharu_layout_cache_enabled", True)),
            stats=cache_stats,
        )
        require_reliable_primary_layout(mode, layout_prefetch, trace=trace)
        koharu_target_evidence = layout_prefetch.get("target")
        koharu_source_evidence = layout_prefetch.get("source")
        pair_check = refine_pairing_with_layout_evidence(
            pair_check, registration, layout_prefetch.get("source"), layout_prefetch.get("target"),
        )
        if bool((pair_check.diagnostics or {}).get("semantic_layout_rescue")):
            cache_stats["same_page_semantic_rescue"] = "koharu_layout"
        # Also materialize the canonical primary-bubble cache so later generic
        # bubble stages do not need a second primary adapter call.
        primary_bubbles_cached(
            "source", source, source_path_local, bubble_config=config.bubbles, cache=stage_cache,
            cache_enabled=bool(config.cache.bubbles), stats=cache_stats,
        )
        primary_bubbles_cached(
            "target", target, target_path_local, bubble_config=config.bubbles, cache=stage_cache,
            cache_enabled=bool(config.cache.bubbles), stats=cache_stats,
        )
    else:
        primary_bubbles_cached(
            "source", source, source_path_local, bubble_config=config.bubbles, cache=stage_cache,
            cache_enabled=bool(config.cache.bubbles), stats=cache_stats,
        )
        primary_bubbles_cached(
            "target", target, target_path_local, bubble_config=config.bubbles, cache=stage_cache,
            cache_enabled=bool(config.cache.bubbles), stats=cache_stats,
        )
        cache_stats["layout_prefetch"] = f"skipped_primary:{selected_primary}"
        # In 'always auxiliary' mode a selected Koharu auxiliary may be warmed,
        # but only *after* the chosen primary has completed. Conditional mode
        # stays lazy and invokes it only when an actual gap requires fallback.
        if detector_strategy(config.bubbles) == STRATEGY_ALWAYS and "koharu_layout" in auxiliary_detectors(config.bubbles):
            prepare_page_layout_evidence(
                mode, source, target, source_path=source_path_local, target_path=target_path_local,
                bubble_cfg=config.bubbles, cache=stage_cache,
                cache_enabled=bool(config.cache.bubbles) and bool(getattr(config.bubbles, "koharu_layout_cache_enabled", True)),
                stats=cache_stats,
            )

    if trace is not None:
        trace.event(
            "layout_evidence_ready",
            route=str(cache_stats.get("layout_prefetch", "")),
            source=str(cache_stats.get("layout_source_cache", "")),
            target=str(cache_stats.get("layout_target_cache", "")),
            primary_detector=primary_detector(config.bubbles),
            detector_strategy=detector_strategy(config.bubbles),
            device_receipts=cache_stats.get("layout_device_receipts", {}),
        )
    check_cancel(cancel_cb, "after_layout_evidence")
    emit_progress(42, "layout", "主布局检测完成")
    _stage_done("layout", stage_started)

    stage_started = time.perf_counter()
    emit_progress(45, "route", "正在规划当前模式路线")
    lama_model_path = getattr(config.inpainting, "lama_model_path", None)
    lama_status = lama_manga_status(lama_model_path)
    lama_inpaint_callback = (
        (lambda image, mask: inpaint_koharu_text(image, mask, model_path=lama_model_path))
        if lama_status.ready else None
    )
    route = run_page_route_stage(
        config=config, mode=mode, mode_contract=mode_contract, pair=pair,
        page_root=page_root, final_path=final_path, mark=mark,
        authority_source=source if source_exclusion_diag is not None else authority_source,
        authority_source_path=source_path_local if source_exclusion_diag is not None else authority_source_path,
        source=source, source_path_local=source_path_local, target=target,
        registration=registration, pair_check=pair_check,
        replace_source_specs=replace_source_specs,
        secondary_source_available=bool(secondary_source_available), cache_stats=cache_stats,
        stage_cache=stage_cache, inpaint_callback=lama_inpaint_callback,
    )
    if route.early_project is not None:
        if trace is not None and mode == "aligned_overlay_reveal":
            reveal_meta = route.early_project.meta.get("aligned_overlay_reveal", {})
            decisions = (reveal_meta.get("diagnostics") or {}).get("candidate_decisions", [])
            trace.event("aligned_hole_candidate_decisions", candidates=decisions)
        emit_progress(100, "route", "页面按模式策略直接完成")
        _stage_done("route", stage_started)
        return _attach_timings(route.early_project)
    source = route.source
    registration = route.registration
    pair_check = route.pair_check
    source_path_local = route.source_path_local
    direct_container_plan = route.direct_container_plan
    direct_container_fast = route.direct_container_fast
    selected_source_kind = route.selected_source_kind
    selected_secondary_source = route.selected_secondary_source
    dual_source_arbitration = route.dual_source_arbitration
    selected_arbitration_evidence = route.selected_arbitration_evidence
    decision = route.decision
    _stage_done("route", stage_started)

    stage_started = time.perf_counter()
    emit_progress(50, "paired_diff", "正在分析 SOURCE / TARGET 差异")
    from dataclasses import replace
    effective_pair = replace(pair, source_path=str(source_path_local)) if source_exclusion_diag is not None else pair
    paired_stage = run_paired_diff_stage(
        effective_pair, source, target, registration, mode=mode,
        direct_container_fast=direct_container_fast, config=config,
        cache=stage_cache, stats=cache_stats,
    )
    paired_diff = paired_stage.paired_diff
    use_paired_diff = paired_stage.use_paired_diff
    if trace is not None:
        trace.event(
            "paired_diff_done", paired_used=bool(use_paired_diff),
            paired_method=str(getattr(paired_diff, "method", "") or "") if paired_diff is not None else "",
            source_bubbles=len(getattr(paired_diff, "source_bubbles", []) or []) if paired_diff is not None else 0,
            target_bubbles=len(getattr(paired_diff, "target_bubbles", []) or []) if paired_diff is not None else 0,
            cache=cache_stats.get("paired_diff", ""),
        )
    check_cancel(cancel_cb, "after_paired_diff")
    emit_progress(60, "paired_diff", "版本差异分析完成")
    _stage_done("paired_diff", stage_started)

    stage_started = time.perf_counter()
    emit_progress(63, "text", "正在处理文字 / 气泡候选")
    text_stage = run_text_stage(
        config=config, mode=mode,
        direct_container_fast=direct_container_fast,
        direct_container_plan=direct_container_plan,
        use_paired_diff=use_paired_diff, paired_diff=paired_diff,
        source=source, target=target,
        source_path=source_path_local, target_path=target_path_local,
        registration=registration, cache=stage_cache, stats=cache_stats,
        get_source_backend=get_source_backend,
        get_target_backend=get_target_backend,
    )
    source_backend = text_stage.source_backend
    source_blocks = text_stage.source_blocks
    target_blocks = text_stage.target_blocks
    source_bubbles = text_stage.source_bubbles
    target_bubbles = text_stage.target_bubbles

    ocr_contract_violations = mode_ocr_execution_violations(mode, cache_stats)
    if ocr_contract_violations:
        if trace is not None:
            trace.event(
                "mode_ocr_contract_violation",
                selected_mode=mode,
                violations=list(ocr_contract_violations),
                ocr_source=str(cache_stats.get("ocr_source", "")),
                ocr_target=str(cache_stats.get("ocr_target", "")),
            )
        raise RuntimeError(
            "OCR mode isolation violation: " + ", ".join(ocr_contract_violations)
        )

    no_transferable_source_text = source_has_no_transferable_text(
        config=config, source_backend=source_backend, source_blocks=source_blocks,
        source_bubbles=source_bubbles, paired_diff=paired_diff, cache_stats=cache_stats,
    )
    if (bool(config.page_management.skip_transfer_when_source_has_no_text_boxes)
            and no_transferable_source_text):
        no_text_mark = PageMark(
            page_type="content", origin=mark.origin if mark.origin in {"default", "manual"} else "default",
            confidence=1.0, reason="source_no_transferable_chinese_text_box;keep_target_unchanged",
            bubble_regions=0, free_text_regions=0,
            registration_confidence=float(registration.confidence),
            source_name=Path(pair.source_path).name, target_name=Path(pair.target_path).name,
        )
        emit_progress(100, "content_gate", "SOURCE 无可迁移文字，保持 TARGET")
        _stage_done("text_ocr", stage_started)
        return _attach_timings(passthrough_page(
            pair, page_root, final_path, no_text_mark, source=source, target=target,
            registration=registration, passthrough_reason="source_no_transferable_text",
        ))

    if trace is not None:
        trace.event(
            "ocr_and_bubbles_done",
            ocr_source=cache_stats.get("ocr_source", ""), ocr_target=cache_stats.get("ocr_target", ""),
            source_blocks=len(source_blocks), target_blocks=len(target_blocks),
            source_bubbles=len(source_bubbles), target_bubbles=len(target_bubbles),
            recognized_regions=sum(bool(str(b.text or "").strip()) for b in source_blocks),
        )
    check_cancel(cancel_cb, "after_ocr_and_bubbles")
    emit_progress(73, "text", "文字 / 气泡候选完成")
    _stage_done("text_ocr", stage_started)
    mask_source_bubbles = paired_diff.source_bubbles if use_paired_diff else source_bubbles
    mask_target_bubbles = paired_diff.target_bubbles if use_paired_diff else target_bubbles

    stage_started = time.perf_counter()
    emit_progress(76, "matching", "正在建立 SOURCE / TARGET 文字对应")
    match_stage = run_text_matching_stage(
        pair, registration, source_blocks, target_blocks, source_bubbles, target_bubbles,
        config=config, mode_contract=mode_contract, mode=mode,
        use_paired_diff=use_paired_diff,
    )
    source_units = match_stage.source_units
    target_units = match_stage.target_units
    match_result = match_stage.match_result
    matches = match_stage.matches
    accepted = match_stage.accepted

    # v2.0.90: OCR/text matching remains a content layer underneath Koharu's
    # first semantic authority.  OCR-confirmed matches may fill UNKNOWN gaps,
    # but they may not destructively override a positive panel/artwork PROTECT
    # decision on either edition.
    if accepted and bool(mode_contract.may_use_ocr) and koharu_is_primary(config.bubbles):
        cache_enabled_layout = bool(config.cache.bubbles) and bool(getattr(config.bubbles, "koharu_layout_cache_enabled", True))
        src_authority = collect_koharu_layout_evidence_cached(
            source, config.bubbles, role="ocr_match_authority_source", image_path=source_path_local,
            cache=stage_cache, cache_enabled=cache_enabled_layout, stats=cache_stats, allow_missing=True,
        )
        tgt_authority = collect_koharu_layout_evidence_cached(
            target, config.bubbles, role="ocr_match_authority_target", image_path=target_path_local,
            cache=stage_cache, cache_enabled=cache_enabled_layout, stats=cache_stats, allow_missing=True,
        )
        su_by = {u.id: u for u in source_units}
        tu_by = {u.id: u for u in target_units}
        authority_kept = []
        authority_rejected = []
        for m in accepted:
            su = su_by.get(m.source_unit_id); tu = tu_by.get(m.target_unit_id)
            if su is None or tu is None:
                continue
            sk = _layout_region_kind_for_unit(su)
            tk = _layout_region_kind_for_unit(tu)
            sd = classify_layout_authority(src_authority, su, source.shape[:2], region_kind=sk, cfg=config.mask_replace)
            td = classify_layout_authority(tgt_authority, tu, target.shape[:2], region_kind=tk, cfg=config.mask_replace)
            if sd.state == "PROTECT" or td.state == "PROTECT":
                authority_rejected.append({
                    "source_unit_id": su.id, "target_unit_id": tu.id,
                    "source": sd.to_dict(), "target": td.to_dict(),
                    "rescued": False,
                })
                continue
            authority_kept.append(m)
        accepted = authority_kept
        cache_stats["ocr_match_authority"] = "koharu_first"
        rejected_rows = [x for x in authority_rejected if not bool(x.get("rescued"))]
        rescued_rows = [x for x in authority_rejected if bool(x.get("rescued"))]
        cache_stats["ocr_match_authority_rejected"] = str(len(rejected_rows))
        cache_stats["ocr_match_authority_rescued"] = str(len(rescued_rows))
        if trace is not None and rejected_rows:
            trace.event("ocr_match_authority_rejected", count=len(rejected_rows), rows=rejected_rows[:12])
        if trace is not None and rescued_rows:
            trace.event("ocr_match_authority_rescued", count=len(rescued_rows), rows=rescued_rows[:12])

    if trace is not None:
        trace.event(
            "matching_done", route=str((getattr(match_result, "diagnostics", {}) or {}).get("route") or "geometric"),
            total_matches=len(matches), accepted_matches=len(accepted),
            pair_confidence=float(pair.confidence),
            registration_confidence=float(registration.confidence),
            unmatched_source=len(getattr(match_result, "unmatched_source", []) or []),
            unmatched_target=len(getattr(match_result, "unmatched_target", []) or []),
        )

    _stage_done("matching", stage_started)
    stage_started = time.perf_counter()
    emit_progress(82, "transfer", "正在生成安全迁移 / 蒙版")
    transfer_stage = run_transfer_execution_stage(
        config=config, pair=pair, registration=registration, pair_check=pair_check,
        mode=mode, mode_contract=mode_contract, source=source, target=target,
        source_blocks=source_blocks, target_blocks=target_blocks,
        source_units=source_units, target_units=target_units, matches=matches, accepted=accepted,
        paired_diff=paired_diff, direct_container_fast=direct_container_fast,
        direct_container_plan=direct_container_plan,
        mask_source_bubbles=mask_source_bubbles, mask_target_bubbles=mask_target_bubbles,
        source_bubbles=source_bubbles, target_bubbles=target_bubbles,
        check_cancel=check_cancel, cancel_cb=cancel_cb, trace=trace,
        stage_cache=stage_cache, cache_stats=cache_stats,
        source_path=str(source_path_local), target_path=str(target_path_local),
    )
    mask_transfer = transfer_stage.mask_transfer
    unseeded_white_pair_count = transfer_stage.unseeded_white_pair_count
    completion_display_source = transfer_stage.completion_display_source
    completion_display_target = transfer_stage.completion_display_target
    transfer_rgba = transfer_stage.transfer_rgba
    fallback_matches = transfer_stage.fallback_matches
    rendered = transfer_stage.rendered
    inpaint_result = transfer_stage.inpaint_result
    mask_result = transfer_stage.mask_result
    lettering = transfer_stage.lettering
    lettering_masks = transfer_stage.lettering_masks
    qa = transfer_stage.qa
    # Keep the mode-owned Chinese foreground before any TARGET-based cleanup
    # can be baked into a transfer layer. Otherwise missed Japanese can later
    # be mistaken for translated foreground during final composition.
    white_bubble_foreground = transfer_rgba.copy() if transfer_rgba is not None else None

    # Koharu's disconnected foreground text masks survive OCR-free and OCR modes
    # alike. Apply only the flat-background cleanup policy here, after each
    # mode's own renderer and before the common artifact/export boundary. This
    # does not call an OCR backend or alter the mode's matching/transfer logic.
    koharu_text_blocks = []
    if koharu_target_evidence is not None and bool(getattr(koharu_target_evidence, "available", False)):
        koharu_text_blocks = [
            block for block in koharu_target_evidence.text_blocks(
                include_sfx=True, backend_name="koharu_layout", target_only=True,
            )
            if str(getattr(block, "kind", "") or "").strip().lower() in {"speech", "sfx"}
        ]
    # SOURCE text remains authoritative even when a common CJK glyph or numeral
    # happens to have identical TARGET pixels. Pixel difference alone cannot
    # distinguish an untranslated glyph from already correct shared lettering.
    source_ink = koharu_semantic_text_ink_mask(
        source, koharu_source_evidence, labels=("text", "sfx"),
        min_confidence=0.50, pad_px=3, dilate_px=2,
    )
    protected_source_ink = cv2.warpPerspective(
        source_ink, np.asarray(registration.matrix, dtype=np.float64),
        (target.shape[1], target.shape[0]), flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    # Protect lettering, not the SOURCE detector's surrounding paper corridor.
    protected_source_ink[cv2.cvtColor(rendered, cv2.COLOR_BGR2GRAY) > 210] = 0
    koharu_cleanup = clean_koharu_text_on_flat_backgrounds(
        target, rendered, inpaint_result.image, koharu_text_blocks,
        protected_mask=protected_source_ink,
        aligned_source=cv2.warpPerspective(
            source, np.asarray(registration.matrix, dtype=np.float64),
            (target.shape[1], target.shape[0]), borderValue=(255, 255, 255),
        ),
        inpaint_callback=(
            lama_inpaint_callback
            if lama_status.ready else None
        ),
    )
    rendered = koharu_cleanup.rendered
    if int(koharu_cleanup.diagnostics.get("applied", 0) or 0) > 0:
        inpaint_result.image = koharu_cleanup.editable_base
        cache_stats["koharu_text_cleanup"] = str(koharu_cleanup.diagnostics["applied"])
        if trace is not None:
            trace.event("koharu_text_cleanup", diagnostics=koharu_cleanup.diagnostics)
    elif koharu_cleanup.diagnostics.get("candidates"):
        cache_stats["koharu_text_cleanup"] = "deferred"
        if trace is not None:
            trace.event("koharu_text_cleanup", diagnostics=koharu_cleanup.diagnostics)
    if int(koharu_cleanup.diagnostics.get("needs_model_inpainting", 0) or 0) > 0:
        # Do not silently report a clean page when Koharu found high-confidence
        # foreground text over a textured/color background that this conservative
        # stage intentionally left untouched. The dedicated inpainting model is
        # optional and may not be installed on the host.
        qa.append(QAItem(
            "koharu_text_cleanup_deferred", "warning",
            "Koharu detected Japanese text/SFX on a non-uniform background, but no safe flat fill was applied; Japanese may remain. Use a configured inpainting model or review this region manually.",
            meta={
                "needs_model_inpainting": int(koharu_cleanup.diagnostics.get("needs_model_inpainting", 0) or 0),
                "unresolved_foreground_pixels": int(koharu_cleanup.diagnostics.get("unresolved_foreground_pixels", 0) or 0),
                "model_inpainting_error": str(koharu_cleanup.diagnostics.get("model_inpainting_error", "") or ""),
                "runner_status": lama_status.detail,
                "rows": [
                    row for row in koharu_cleanup.diagnostics.get("rows", [])
                    if str(row.get("status", "")) == "skipped_non_uniform_background"
                ],
            },
        ))

    target_first = None
    if mode in {"direct_patch", "mask_replace", "auto"} and mask_transfer is not None:
        source_letters = koharu_semantic_text_ink_mask(
            source, koharu_source_evidence, labels=("text",),
            min_confidence=0.35, pad_px=4, dilate_px=2,
        )
        matrix = np.asarray(registration.matrix, dtype=np.float64)
        aligned_letters = cv2.warpPerspective(source_letters, matrix,
            (target.shape[1], target.shape[0]), flags=cv2.INTER_NEAREST)
        aligned_raster = cv2.warpPerspective(source, matrix,
            (target.shape[1], target.shape[0]), borderValue=(255, 255, 255))
        white_geometry_bubbles = []
        if direct_container_plan is not None:
            white_geometry_bubbles.extend(list(getattr(direct_container_plan, "target_bubbles", []) or []))
        white_geometry_bubbles.extend(list(completion_display_target or []))
        white_geometry_bubbles.extend(list(mask_target_bubbles or target_bubbles or []))
        target_first = compose_coloured_containers(
            target, rendered, aligned_raster, aligned_letters,
            mask_transfer.records, lama_inpaint_callback,
            target_bubbles=white_geometry_bubbles,
            preserve_neutral_dark_ink=(mode == "direct_patch"),
        )
        if target_first.diagnostics.get("applied", 0):
            rendered = target_first.image
            use = target_first.authority > 0
            # The later white-bubble pass must use the completed lettering,
            # not the pre-cleanup snapshot containing a partial detector mask.
            # Otherwise it blanks the repaired strokes again (JP006).
            if white_bubble_foreground is None:
                white_bubble_foreground = np.zeros((*target.shape[:2], 4), np.uint8)
            if mode == "direct_patch":
                # Direct uses one complete foreground in the final container.
                # Mixing the locally fitted raster and globally registered
                # supplemental ink draws two slightly different glyph grids.
                # Match the reference Direct compositor's single authority.
                white_bubble_foreground[use] = target_first.source_layer[..., [2, 1, 0, 3]][use]
                target_first.diagnostics["direct_foreground_policy"] = "single_target_first_source_layer"
            else:
                # Target-first lettering is reconstructed from the page-level
                # registered raster. Direct Patch already has a locally aligned,
                # higher-fidelity SOURCE raster; replacing its whole authority
                # region with this secondary raster can turn a valid dark stroke
                # pixel into white when the global warp misses it (visible as
                # isolated white pinholes in glyphs such as 人). Keep existing
                # mode-owned ink and use target-first ink only to fill genuine gaps.
                target_first_foreground = target_first.source_layer[..., [2, 1, 0, 3]]
                existing_mode_ink = (
                    (white_bubble_foreground[..., 3] > 0)
                    & (white_bubble_foreground[..., :3].min(axis=2) < 249)
                )
                target_first_ink = (
                    (target_first_foreground[..., 3] > 0)
                    & (target_first_foreground[..., :3].min(axis=2) < 249)
                )
                supplemental_ink = use & target_first_ink & ~existing_mode_ink
                white_bubble_foreground[supplemental_ink] = target_first_foreground[supplemental_ink]
                target_first.diagnostics["preserved_mode_ink_pixels"] = int(
                    np.count_nonzero(use & existing_mode_ink)
                )
                target_first.diagnostics["supplemental_source_ink_pixels"] = int(
                    np.count_nonzero(supplemental_ink)
                )
            inpaint_result.image[use] = target_first.clean_base[use]
            mask_transfer.image = rendered
            rgb = cv2.cvtColor(rendered, cv2.COLOR_BGR2RGB)
            mask_transfer.layer_rgba[use, :3] = rgb[use]
            mask_transfer.layer_rgba[use, 3] = 255
            mask_transfer.composite_mask[use] = 255
            if mask_transfer.clear_mask is not None:
                mask_transfer.clear_mask[use] = target_first.clear_mask[use]
            transfer_rgba = mask_transfer.layer_rgba
            koharu_cleanup.clear_mask[use] = target_first.clear_mask[use]
    _stage_done("transfer", stage_started)
    stage_started = time.perf_counter()
    emit_progress(91, "composition", "正在合成迁移结果")
    composition = compose_transfer_state(
        pair=pair, registration=registration, pair_check=pair_check, decision=decision,
        mode=mode, config=config, cache_stats=cache_stats,
        source_blocks=source_blocks, target_blocks=target_blocks,
        source_units=source_units, target_units=target_units, matches=matches,
        accepted=accepted, match_result=match_result, paired_diff=paired_diff,
        mask_transfer=mask_transfer, direct_container_fast=direct_container_fast,
        direct_container_plan=direct_container_plan,
        unseeded_white_pair_count=unseeded_white_pair_count,
        fallback_matches=fallback_matches, lettering=lettering,
        source_bubbles=source_bubbles, target_bubbles=target_bubbles,
        completion_display_source=completion_display_source,
        completion_display_target=completion_display_target, qa=qa,
    )
    source_bubbles = composition.source_bubbles
    target_bubbles = composition.target_bubbles

    project = assemble_page_project(
        config=config, pair=pair, mark=mark, registration=registration,
        source_blocks=source_blocks, target_blocks=target_blocks,
        source_units=source_units, target_units=target_units, matches=matches,
        lettering=lettering, qa=qa, mode=mode, mode_contract=mode_contract,
        stale_mode_cleanup=stale_mode_cleanup, review_mode_archive=review_mode_archive,
        fallback_matches=fallback_matches, mask_transfer=mask_transfer,
        direct_container_fast=direct_container_fast, direct_container_plan=direct_container_plan,
        use_paired_diff=use_paired_diff, paired_diff=paired_diff,
        inpaint_result=inpaint_result, mask_result=mask_result, match_result=match_result,
        decision=decision, pair_check=pair_check, cache_stats=cache_stats,
        authority_source_path=authority_source_path, source_path_local=source_path_local,
        selected_source_kind=selected_source_kind,
        secondary_source_available=secondary_source_available,
        selected_secondary_source=selected_secondary_source,
        dual_source_arbitration=dual_source_arbitration,
        selected_arbitration_evidence=selected_arbitration_evidence,
        replace_source_specs=replace_source_specs, composition=composition,
    )
    if source_exclusion_diag is not None:
        project.meta["approved_source_exclusion"] = source_exclusion_diag
    project.meta["koharu_text_cleanup"] = koharu_cleanup.diagnostics
    from .white_bubble_composite import compose_white_bubbles
    from .export import make_text_layer_rgba
    lcfg = config.lettering
    # Every page mode shares the same blank-white -> pixel/text foreground
    # composition. Keep original TARGET as geometry evidence; never infer paper
    # from a mode's already edited raster. Include completed/Direct balloons
    # which can be absent from the final matching-stage bubble collection.
    replacement_bubbles = list(target_bubbles or [])
    replacement_bubbles.extend(list(completion_display_target or []))
    if direct_container_plan is not None:
        replacement_bubbles.extend(list(getattr(direct_container_plan, "target_bubbles", []) or []))
    unique_bubbles = {}
    for bubble in replacement_bubbles:
        key = str(getattr(bubble, "id", "") or (bubble.get("id", "") if isinstance(bubble, dict) else ""))
        unique_bubbles.setdefault(key or str(id(bubble)), bubble)
    white_bubbles = compose_white_bubbles(
        target, rendered, white_bubble_foreground, list(unique_bubbles.values()),
        text_rgba=make_text_layer_rgba(target.shape[:2], lettering_masks, color=lcfg.fill),
    )
    project.meta["white_bubble_blank_first"] = white_bubbles.diagnostics
    if white_bubbles.diagnostics["applied"]:
        rendered = white_bubbles.image
        use = white_bubbles.clear_mask > 0
        inpaint_result.image[use] = 255
        mask_result.mask[use] = 255
        koharu_cleanup.clear_mask[use] = 255
        if white_bubbles.layer_rgba is not None:
            if transfer_rgba is None:
                transfer_rgba = white_bubbles.layer_rgba
            else:
                transfer_rgba[use] = white_bubbles.layer_rgba[use]
        if mask_transfer is not None:
            mask_transfer.image = rendered
            if white_bubbles.layer_rgba is not None:
                mask_transfer.layer_rgba[use] = white_bubbles.layer_rgba[use]
                mask_transfer.composite_mask[use] = 255
            if mask_transfer.clear_mask is not None:
                mask_transfer.clear_mask[use] = 255
        if trace is not None:
            trace.event("white_bubble_blank_first", diagnostics=white_bubbles.diagnostics)
    if target_first is not None:
        # Review the final ordered composition, not an intermediate result that
        # precedes verified white-bubble blank-first cleanup.
        target_first.resolve_verified_white_cleanup(
            white_bubbles.clear_mask, final_image=rendered,
            white_diagnostics=white_bubbles.diagnostics,
        )
        unresolved, residual = target_first.review_findings()
        if unresolved or residual:
            project.qa.append(QAItem(
                "target_first_colour_review", "error",
                "Some containers could not be independently cleaned or still have dark foreground in the clean TARGET base; manual review is required.",
                meta={"deferred": unresolved, "possible_residual": residual},
            ))
        project.meta["target_first_colour"] = target_first.diagnostics
        if trace is not None:
            trace.event("target_first_colour", diagnostics=target_first.diagnostics)
        if target_first.diagnostics.get("applied", 0):
            from .io_utils import write_image
            sparse_png = workspace_png_params(config.export.sparse_png_compression)
            write_image(page_root / "target_removal_mask.png", target_first.clear_mask, params=sparse_png)
            write_image(page_root / "source_ink_layer.png", target_first.source_layer, params=sparse_png)
            for name in ("target_clean_base", "target_removal_mask", "source_ink_layer"):
                project.artifacts[name] = str(page_root / (name + ".png"))

    if mode == "mask_replace" and config.mask_replace.bilateral_white_completion_enabled:
        from .white_bubble_composite import compose_registered_white_pairs
        rendered, white_pair_mask, white_pair_diag = compose_registered_white_pairs(
            source, target, rendered, registration, koharu_source_evidence, koharu_target_evidence)
        project.meta["bilateral_white_completion"] = white_pair_diag
        if white_pair_diag['applied']:
            use = white_pair_mask > 0
            if transfer_rgba is None:
                transfer_rgba = np.zeros((*target.shape[:2],4),np.uint8)
            transfer_rgba[use,:3] = cv2.cvtColor(rendered,cv2.COLOR_BGR2RGB)[use]
            transfer_rgba[use,3] = 255
            inpaint_result.image[use] = 255
            mask_result.mask[use] = 255
            koharu_cleanup.clear_mask[use] = 255
            if mask_transfer is not None:
                mask_transfer.image = rendered
                mask_transfer.layer_rgba = transfer_rgba
                mask_transfer.composite_mask[use] = 255
                if mask_transfer.clear_mask is not None:
                    mask_transfer.clear_mask[use] = 255

    if mode == "direct_patch" and config.direct_patch.paired_nonwhite_raster_enabled:
        from .modes.direct_patch.paired_raster import complete_paired_raster
        rendered, paired_mask, paired_diag = complete_paired_raster(
            source, target, rendered, registration, koharu_source_evidence, koharu_target_evidence)
        project.meta["direct_paired_raster"] = paired_diag
        project.meta.setdefault("direct_patch", {}).setdefault("diagnostics", {})["paired_nonwhite_raster"] = paired_diag
        if paired_diag['applied']:
            use = paired_mask > 0
            if transfer_rgba is None:
                transfer_rgba = np.zeros((*target.shape[:2], 4), np.uint8)
            transfer_rgba[use, :3] = cv2.cvtColor(rendered, cv2.COLOR_BGR2RGB)[use]
            transfer_rgba[use, 3] = 255
            if mask_transfer is not None:
                mask_transfer.image = rendered
                mask_transfer.layer_rgba = transfer_rgba
                mask_transfer.composite_mask[use] = 255
            mask_result.mask[use] = 255
        if paired_diag['applied'] and target_first is not None and mask_transfer is not None:
            from .modes.direct_patch.paired_raster import reconcile_completed_free_text, reconcile_late_rejected_telea
            resolved = reconcile_completed_free_text(project, mask_transfer.records, aligned_raster,
                target, rendered, paired_mask, paired_diag)
            rejected_resolved = reconcile_late_rejected_telea(project, mask_transfer.records, aligned_raster, target, rendered, paired_mask, paired_diag)
            project.meta["direct_final_raster_qa_resolution"] = resolved + rejected_resolved
            for proof in resolved:
                for row in target_first.diagnostics.get("rows", []):
                    if row.get("id") == proof["id"] and row.get("status") == "deferred_target_container_unproven":
                        row["status"] = proof["status"]
                        row["final_raster_proof"] = proof
        if trace is not None:
            trace.event("direct_paired_raster", diagnostics=paired_diag)

    if mode == "direct_patch" and config.direct_patch.paired_nonwhite_raster_enabled and mask_transfer is not None:
        from .modes.direct_patch.local_glyph_recovery import recover_missed_glyphs
        rendered, glyph_mask, glyph_diag = recover_missed_glyphs(
            source, target, rendered, registration, koharu_source_evidence, koharu_target_evidence)
        project.meta["direct_local_glyph_recovery"] = glyph_diag
        from .modes.direct_patch.large_flat_text import recover_large_flat_text
        rendered, large_mask, large_diag = recover_large_flat_text(
            source, target, rendered, registration, koharu_source_evidence, koharu_target_evidence)
        project.meta["direct_large_flat_text_recovery"] = large_diag
        from .modes.direct_patch.partial_column import recover_partial_columns
        rendered, column_mask, column_regions = recover_partial_columns(
            source, target, rendered, registration, koharu_source_evidence,
            koharu_target_evidence, mask_transfer.records)
        project.meta["direct_partial_column_recovery"] = {"applied": len(column_regions), "regions": column_regions}
        if glyph_diag['applied'] or large_diag['applied'] or column_regions:
            use = (glyph_mask > 0) | (large_mask > 0) | (column_mask > 0)
            if transfer_rgba is None:
                transfer_rgba = np.zeros((*target.shape[:2], 4), np.uint8)
            transfer_rgba[use, :3] = cv2.cvtColor(rendered, cv2.COLOR_BGR2RGB)[use]
            transfer_rgba[use, 3] = 255
            mask_transfer.image = rendered
            mask_transfer.layer_rgba = transfer_rgba
            mask_transfer.composite_mask[use] = 255
            mask_result.mask[use] = 255
        if trace is not None:
            trace.event("direct_local_glyph_recovery", diagnostics=glyph_diag)
            trace.event("direct_large_flat_text_recovery", diagnostics=large_diag)
            trace.event("direct_partial_column_recovery", diagnostics=project.meta["direct_partial_column_recovery"])

    if mode == "direct_patch" and config.direct_patch.text_priority_recovery_enabled and mask_transfer is not None:
        from .modes.direct_patch.page_text_priority import recover_page
        rendered, review_mask, review_report = recover_page(source, target, rendered, registration,
            koharu_source_evidence, koharu_target_evidence, mask_transfer.records)
        project.meta["direct_text_priority_recovery"] = review_report
        if review_report['applied']:
            use = review_mask > 0
            if transfer_rgba is None:
                transfer_rgba = np.zeros((*target.shape[:2], 4), np.uint8)
            transfer_rgba[use, :3] = cv2.cvtColor(rendered, cv2.COLOR_BGR2RGB)[use]
            transfer_rgba[use, 3] = 255
            mask_transfer.image = rendered
            mask_transfer.layer_rgba = transfer_rgba
            mask_transfer.composite_mask[use] = 255
            mask_result.mask[use] = 255
            project.qa.append(QAItem(code="direct_text_priority_review_required", severity="error",
                message="文字优先局部复核已写入预览，原 QA 保留；未经人工审核不允许发布。", meta={"applied":review_report['applied']}))
        if trace is not None:
            trace.event("direct_text_priority_recovery", diagnostics=review_report)

    if mode == "direct_patch" and config.direct_patch.paired_nonwhite_raster_enabled and mask_transfer is not None:
        from .modes.direct_patch.verified_low_confidence import recover_verified_low_confidence
        rendered, verified_mask, verified_diag = recover_verified_low_confidence(
            source, target, rendered, registration, koharu_source_evidence, koharu_target_evidence)
        project.meta["direct_verified_low_confidence_recovery"] = verified_diag
        if verified_diag['applied']:
            use = verified_mask > 0
            if transfer_rgba is None:
                transfer_rgba = np.zeros((*target.shape[:2], 4), np.uint8)
            transfer_rgba[use, :3] = cv2.cvtColor(rendered, cv2.COLOR_BGR2RGB)[use]
            transfer_rgba[use, 3] = 255
            mask_transfer.image = rendered
            mask_transfer.layer_rgba = transfer_rgba
            mask_transfer.composite_mask[use] = 255
            mask_result.mask[use] = 255
            project.qa.append(QAItem(code="direct_verified_low_confidence_review", severity="warning",
                message="Registered bilateral glyph recovery applied; low-confidence SOURCE detection requires review before publication.", meta=verified_diag))
        if trace is not None:
            trace.event("direct_verified_low_confidence_recovery", diagnostics=verified_diag)

    if mode == "direct_patch" and config.direct_patch.paired_nonwhite_raster_enabled and mask_transfer is not None:
        from .modes.direct_patch.cross_scale_reverse import recover_cross_scale_reverse
        rendered, cross_scale_mask, cross_scale_diag = recover_cross_scale_reverse(
            source, target, rendered, registration, koharu_source_evidence, koharu_target_evidence)
        project.meta["direct_cross_scale_reverse_recovery"] = cross_scale_diag
        if cross_scale_diag['applied']:
            use = cross_scale_mask > 0
            if transfer_rgba is None:
                transfer_rgba = np.zeros((*target.shape[:2], 4), np.uint8)
            transfer_rgba[use, :3] = cv2.cvtColor(rendered, cv2.COLOR_BGR2RGB)[use]
            transfer_rgba[use, 3] = 255
            mask_transfer.image = rendered
            mask_transfer.layer_rgba = transfer_rgba
            mask_transfer.composite_mask[use] = 255
            mask_result.mask[use] = 255
            project.qa.append(QAItem(code="direct_cross_scale_reverse_review", severity="warning",
                message="Cross-scale reverse lettering recovered with bilateral structural proof; review before publication.", meta=cross_scale_diag))
        if trace is not None:
            trace.event("direct_cross_scale_reverse_recovery", diagnostics=cross_scale_diag)

    if mode == "direct_patch" and config.direct_patch.paired_nonwhite_raster_enabled and mask_transfer is not None:
        from .modes.direct_patch.bubble_ink_completion import complete_bubble_ink
        rendered, bubble_ink_mask, bubble_ink_diag = complete_bubble_ink(
            source, target, rendered, registration, koharu_source_evidence, koharu_target_evidence)
        project.meta["direct_bubble_ink_completion"] = bubble_ink_diag
        if bubble_ink_diag['applied']:
            use = bubble_ink_mask > 0
            if transfer_rgba is None:
                transfer_rgba = np.zeros((*target.shape[:2], 4), np.uint8)
            transfer_rgba[use, :3] = cv2.cvtColor(rendered, cv2.COLOR_BGR2RGB)[use]
            transfer_rgba[use, 3] = 255
            mask_transfer.image = rendered
            mask_transfer.layer_rgba = transfer_rgba
            mask_transfer.composite_mask[use] = 255
            mask_result.mask[use] = 255
            project.qa.append(QAItem(code="direct_bubble_ink_completion_review", severity="warning",
                message="Partial glyph recovery in verified paired white bubble; review before publication.", meta=bubble_ink_diag))
        if trace is not None:
            trace.event("direct_bubble_ink_completion", diagnostics=bubble_ink_diag)

    # Independent neutral-paper glyph recovery and master-colour preservation.
    # The latter restores original TARGET RGB only outside bilateral text boxes.
    if mode == "direct_patch" and mask_transfer is not None:
        from .modes.direct_patch.neutral_corridor import recover_neutral_corridors
        rendered, neutral_mask, neutral_diag = recover_neutral_corridors(
            source, target, rendered, registration, koharu_source_evidence, koharu_target_evidence)
        project.meta["direct_neutral_corridor_recovery"] = neutral_diag
        if neutral_diag['applied']:
            use = neutral_mask > 0
            if transfer_rgba is None:
                transfer_rgba = np.zeros((*target.shape[:2], 4), np.uint8)
            transfer_rgba[use, :3] = cv2.cvtColor(rendered, cv2.COLOR_BGR2RGB)[use]
            transfer_rgba[use, 3] = 255
            mask_transfer.image = rendered
            mask_transfer.layer_rgba = transfer_rgba
            mask_transfer.composite_mask[use] = 255
            mask_result.mask[use] = 255
            project.qa.append(QAItem(code="direct_neutral_corridor_review", severity="warning",
                message="Verified neutral-paper glyph recovery; manual review remains required.", meta=neutral_diag))
        from .colour_master_guard import protect_master_colour
        rendered, colour_restore_mask, colour_diag = protect_master_colour(
            source, target, rendered, registration, koharu_source_evidence, koharu_target_evidence)
        project.meta["direct_master_colour_guard"] = colour_diag
        if colour_diag['restored_pixels']:
            use = colour_restore_mask > 0
            inpaint_result.image[use] = target[use]
            mask_result.mask[use] = 0
            koharu_cleanup.clear_mask[use] = 0
            mask_transfer.image = rendered
            mask_transfer.composite_mask[use] = 0
            if mask_transfer.clear_mask is not None:
                mask_transfer.clear_mask[use] = 0
            if transfer_rgba is not None:
                transfer_rgba[use] = 0
                mask_transfer.layer_rgba = transfer_rgba
            project.qa.append(QAItem(code="direct_master_colour_guard_review", severity="warning",
                message="Original chromatic artwork restored outside detected lettering; review boundaries.", meta=colour_diag))
        if trace is not None:
            trace.event("direct_neutral_corridor_recovery", diagnostics=neutral_diag)
            trace.event("direct_master_colour_guard", diagnostics=colour_diag)

    # Audit after ALL late pixel passes, not the earlier intermediate raster.
    if mode == "direct_patch" and config.direct_patch.paired_nonwhite_raster_enabled and target_first is not None and mask_transfer is not None and paired_diag.get('applied'):
        from .modes.direct_patch.paired_raster import reconcile_uncovered_standalone
        resolved_standalone = reconcile_uncovered_standalone(project, aligned_raster, target, rendered, paired_mask, paired_diag)
        project.meta.setdefault("direct_final_raster_qa_resolution", []).extend(resolved_standalone)

    # R40: original Direct remains the authority for white balloons/textboxes.
    # Late complex lettering is repaired only under bilateral model evidence;
    # replacing the affected legacy raster cannot leak into untouched regions.
    # Previous Smart Direct sidecars are not authority for new geometry.
    for name in ("smart_direct_scope","smart_direct_original_clean_mask","smart_direct_complex_layer_authority","smart_direct_clean","smart_direct_ink"):
        (page_root/(name+".png")).unlink(missing_ok=True)
    if mode == "direct_patch" and bool(getattr(config.direct_patch,"smart_direct_enabled",True)):
        from .modes.direct_patch.smart_direct import complete as smart_complete
        emit_progress(94, "smart_direct", "智能 Direct · 白底原样 / 复杂文字独立清底")
        smart_result,smart_diag=smart_complete(
            source,target,rendered,registration,pair_check,config,
            protected=(white_bubbles.clear_mask>0),stopped=(lambda: bool(cancel_cb and cancel_cb())))
        project.meta["direct_smart_r40"]=smart_diag
        project.meta.setdefault("direct_patch",{}).setdefault("diagnostics",{})["smart_direct_r40"]=smart_diag
        if smart_result is not None:
            scope=smart_result["scope"];model=smart_result["mask"];write=smart_result["authorized"]
            from .io_utils import write_image
            from .export import write_rgba
            sparse=workspace_png_params(config.export.sparse_png_compression)
            # Distinct artifact names retain the exact per-region authority and
            # actual independent layer, including when no legacy mask transfer
            # object was created. They are not opaque donor patches.
            for name,image in (("smart_direct_scope",scope.astype(np.uint8)*255),
                               ("smart_direct_original_clean_mask",model.astype(np.uint8)*255),
                               ("smart_direct_complex_layer_authority",write.astype(np.uint8)*255),
                               ("smart_direct_clean",smart_result["base"])):
                write_image(page_root/(name+".png"),image,params=sparse)
                project.artifacts[name]=str(page_root/(name+".png"))
            write_rgba(page_root/"smart_direct_ink.png",smart_result["layer"],params=sparse)
            project.artifacts["smart_direct_ink"]=str(page_root/"smart_direct_ink.png")
            rendered=smart_result["image"]
            # Reset legacy layers only inside verified scopes; export keeps
            # the newly cleaned base and actual RGBA rather than a donor tile.
            inpaint_result.image[scope]=target[scope]
            inpaint_result.image[model]=smart_result["base"][model]
            mask_result.mask[scope]=0;mask_result.mask[model]=255
            koharu_cleanup.clear_mask[scope]=0;koharu_cleanup.clear_mask[model]=255
            if transfer_rgba is None:transfer_rgba=np.zeros((*target.shape[:2],4),np.uint8)
            transfer_rgba[scope]=0;transfer_rgba[scope]=smart_result["layer"][scope]
            if mask_transfer is not None:
                mask_transfer.image=rendered;mask_transfer.layer_rgba=transfer_rgba
                mask_transfer.composite_mask[scope]=0;mask_transfer.composite_mask[write]=255
                if mask_transfer.clear_mask is not None:
                    mask_transfer.clear_mask[scope]=0;mask_transfer.clear_mask[model]=255
        if smart_diag.get("pending") or smart_diag.get("model_error") or any(q in smart_diag.get("reason","") for q in ("未配置","未完成","证据不足")):
            project.qa.append(QAItem("direct_smart_regions_review","warning",
                "Smart Direct 留有待复核框；请检查独立字层及原文保留区域。",meta=smart_diag))
        if trace is not None:trace.event("direct_smart_r40",diagnostics=smart_diag)

    _stage_done("composition_assembly", stage_started)
    check_cancel(cancel_cb, "before_export")
    stage_started = time.perf_counter()
    emit_progress(96, "export", "正在写入页面结果与 QA")
    if source_exclusion_diag is not None:
        from .approved_source_exclusion import approval_identity
        if approval_identity(exclusion_dir, pair.source_path, pair.target_path) != source_exclusion_diag['approval_sha256']:
            raise RuntimeError('SOURCE 排除清单运行中已变化，拒绝发布；请重新运行')
    export_page_artifacts(
        config=config, project=project, pair=pair, page_root=page_root,
        final_path=final_path, source=source, authority_source=authority_source,
        target=target, rendered=rendered, inpaint_result=inpaint_result,
        koharu_text_clear_mask=koharu_cleanup.clear_mask,
        koharu_text_cleanup_diagnostics=koharu_cleanup.diagnostics,
        mask_result=mask_result, lettering_masks=lettering_masks,
        mask_transfer=mask_transfer, direct_container_fast=direct_container_fast,
        transfer_rgba=transfer_rgba, transfer_audit=composition.transfer_audit,
        target_bubbles=target_bubbles, source_units=source_units, target_units=target_units,
        matches=matches, source_blocks=source_blocks, target_blocks=target_blocks,
        registration=registration, paired_diff=paired_diff, decision=decision,
        pair_check=pair_check, direct_container_plan=direct_container_plan,
        authority_source_path=authority_source_path, source_path_local=source_path_local,
        selected_source_kind=selected_source_kind,
        secondary_source_available=secondary_source_available,
        selected_secondary_source=selected_secondary_source,
        dual_source_arbitration=dual_source_arbitration,
        selected_arbitration_evidence=selected_arbitration_evidence,
        target_path_local=target_path_local, match_result=match_result,
    )
    _stage_done("export", stage_started)
    _attach_timings(project)
    stage_started = time.perf_counter()
    finalized = finalize_page_project(
        config=config, project=project, page_root=page_root, mode=mode,
        decision=decision, direct_container_fast=direct_container_fast,
        mask_transfer=mask_transfer, lettering=lettering,
    )
    _stage_done("finalize", stage_started)
    _attach_timings(finalized)
    emit_progress(100, "done", "页面处理完成")
    return finalized
