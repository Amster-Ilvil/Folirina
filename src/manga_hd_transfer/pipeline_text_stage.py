from __future__ import annotations

"""Visual text geometry + bubble orchestration for one page.

This is the application-stage boundary between page geometry and downstream
matching/rendering.  It intentionally does not import ``pipeline.py`` or any
transfer renderer.  The caller supplies lazy backend/executor factories so Direct
and legacy visual routes remain side-effect free.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .bubbles import assign_blocks_to_bubbles
from .cache import PageStageCache
from .detector_policy import (
    koharu_is_primary, primary_detector, detector_strategy,
    STRATEGY_PRIMARY_ONLY,
)
from .layout_evidence import collect_koharu_layout_evidence_cached
from .models import BubbleInstance, TextBlock
from .ocr import OCRBackend
from .pipeline_bubble_service import bubbles_cached, primary_bubbles_cached



def _detector_only_blocks_and_bubbles(
    role: str,
    image: np.ndarray,
    image_path: str | Path,
    *,
    config: Any,
    cache: PageStageCache,
    stats: dict[str, str],
) -> tuple[list[TextBlock], list[BubbleInstance]]:
    """Return geometry from the selected Detector Policy without hidden Koharu.

    Koharu primary can provide text/SFX and bubble instances. MangaLens/RT-DETR
    primaries provide bubble geometry only. MTU owns its separate recognition
    pipeline. Auxiliaries are only consulted
    through ``bubbles_cached`` according to the configured strategy.
    """
    if koharu_is_primary(config.bubbles):
        evidence = collect_koharu_layout_evidence_cached(
            image, config.bubbles, role=f'text_stage_{role}', image_path=image_path,
            cache=cache, cache_enabled=bool(config.cache.bubbles) and bool(getattr(config.bubbles, 'koharu_layout_cache_enabled', True)),
            stats=stats, allow_missing=True,
        )
        if not evidence.available:
            if detector_strategy(config.bubbles) != STRATEGY_PRIMARY_ONLY:
                # Primary failure is UNKNOWN, not a semantic veto.  Conditional
                # auxiliaries are allowed to recover geometry on this side only;
                # this is especially important for large photographed SOURCE
                # pages where the primary runtime can fail while TARGET succeeds.
                stats[f"{role}_primary_detector_unavailable"] = str(
                    (evidence.diagnostics or {}).get("reason") or "unavailable"
                )
                bubbles = bubbles_cached(
                    role, image, [], image_path, bubble_config=config.bubbles,
                    cache=cache, cache_enabled=bool(config.cache.bubbles), stats=stats,
                )
                return [], bubbles
            return [], []
        blocks = evidence.text_blocks(
            include_sfx=True, backend_name='koharu_layout',
            source_only=(role == 'source'), target_only=(role == 'target'),
        )
        bubbles = evidence.bubble_instances(
            backend_name='koharu_layout', source_only=(role == 'source'), target_only=(role == 'target'),
        )
        assign_blocks_to_bubbles(blocks, bubbles)
        return blocks, bubbles

    # The selected non-Koharu primary was globally prefetched before mode logic.
    # Reuse it and let the policy adapter invoke auxiliaries only if this route
    # actually needs them. With zero OCR blocks, a non-empty primary is already
    # sufficient; a completely empty primary can trigger conditional fallback.
    primary_bubbles_cached(
        role, image, image_path, bubble_config=config.bubbles, cache=cache,
        cache_enabled=bool(config.cache.bubbles), stats=stats,
    )
    bubbles = bubbles_cached(
        role, image, [], image_path, bubble_config=config.bubbles, cache=cache,
        cache_enabled=bool(config.cache.bubbles), stats=stats,
    )
    return [], bubbles


def _layout_only_blocks_and_bubbles(*args, **kwargs):
    """Compatibility alias; now dispatches through the selected Detector Policy."""
    return _detector_only_blocks_and_bubbles(*args, **kwargs)


@dataclass
class TextStageResult:
    source_backend: OCRBackend | None
    source_blocks: list[TextBlock]
    target_blocks: list[TextBlock]
    source_bubbles: list[BubbleInstance]
    target_bubbles: list[BubbleInstance]


def run_text_stage(
    *,
    config: Any,
    mode: str,
    direct_container_fast: bool,
    direct_container_plan: Any | None,
    use_paired_diff: bool,
    paired_diff: Any | None,
    source: np.ndarray,
    target: np.ndarray,
    source_path: str | Path,
    target_path: str | Path,
    registration: Any,
    cache: PageStageCache,
    stats: dict[str, str],
    get_source_backend: Callable[[], OCRBackend],
    get_target_backend: Callable[[], OCRBackend],
) -> TextStageResult:
    if mode not in {"direct_patch", "mask_replace", "auto"}:
        raise RuntimeError(f"Mode {mode!r} must use its isolated route, not the legacy text stage")

    if direct_container_fast and direct_container_plan is not None:
        stats["ocr_source"] = "skipped_source_direct_container"
        stats["ocr_target"] = "skipped_source_direct_container"
        stats["bubbles_source"] = "source_direct_container"
        stats["bubbles_target"] = "source_direct_container"
        return TextStageResult(
            None,
            [],
            [],
            direct_container_plan.source_bubbles,
            direct_container_plan.target_bubbles,
        )

    # Explicit Direct never owns an OCR fallback. Historically this branch was
    # hidden by an earlier passthrough return when the whole-container plan was
    # rejected. Once Direct is allowed to continue into bounded Koharu semantic
    # completion, keep the mode contract intact by using detector-only geometry
    # and never instantiating SOURCE/TARGET OCR backends.
    if mode == "direct_patch":
        stats["ocr_source"] = "skipped_explicit_direct_semantic_only"
        stats["ocr_target"] = "skipped_explicit_direct_semantic_only"
        source_layout_blocks, source_layout_bubbles = _layout_only_blocks_and_bubbles(
            "source", source, source_path, config=config, cache=cache, stats=stats
        )
        target_layout_blocks, target_layout_bubbles = _layout_only_blocks_and_bubbles(
            "target", target, target_path, config=config, cache=cache, stats=stats
        )
        stats["bubbles_source"] = f"{primary_detector(config.bubbles)}_direct_semantic_only"
        stats["bubbles_target"] = f"{primary_detector(config.bubbles)}_direct_semantic_only"
        return TextStageResult(
            None, source_layout_blocks, target_layout_blocks,
            source_layout_bubbles, target_layout_bubbles,
        )

    # v2.0.83 mode hard-isolation: explicit Precise Mask is a visual/pixel
    # transfer route.  It must never instantiate an OCR backend, even when
    # paired-diff is uncertain.  Use whatever OCR-free geometry is available;
    # the transfer stage can still run unseeded white-container completion and
    # other visual fallbacks.  Missing regions remain reviewable rather than
    # silently crossing into OCR.
    if mode in {"mask_replace", "auto"}:
        stats["ocr_source"] = stats["ocr_target"] = ("skipped_explicit_mask_contract" if mode == "mask_replace" else "skipped_legacy_auto_visual_only")
        source_layout_blocks, source_layout_bubbles = _layout_only_blocks_and_bubbles(
            "source", source, source_path, config=config, cache=cache, stats=stats
        )
        target_layout_blocks, target_layout_bubbles = _layout_only_blocks_and_bubbles(
            "target", target, target_path, config=config, cache=cache, stats=stats
        )
        layout_present = bool(source_layout_blocks or source_layout_bubbles or target_layout_blocks or target_layout_bubbles)
        if use_paired_diff and paired_diff is not None:
            stats["bubbles_source"] = f"paired_diff_with_{primary_detector(config.bubbles)}" if layout_present else "paired_diff_visual_only"
            stats["bubbles_target"] = f"paired_diff_with_{primary_detector(config.bubbles)}" if layout_present else "paired_diff_visual_only"
            return TextStageResult(
                None,
                source_layout_blocks,
                target_layout_blocks,
                paired_diff.source_bubbles,
                paired_diff.target_bubbles,
            )
        stats["bubbles_source"] = f"{primary_detector(config.bubbles)}_visual_only" if layout_present else "visual_completion_only"
        stats["bubbles_target"] = f"{primary_detector(config.bubbles)}_visual_only" if layout_present else "visual_completion_only"
        return TextStageResult(
            None, source_layout_blocks, target_layout_blocks,
            source_layout_bubbles, target_layout_bubbles,
        )

    raise RuntimeError(f"Mode {mode!r} must use its isolated route, not the legacy text stage")


__all__ = ["TextStageResult", "run_text_stage"]
