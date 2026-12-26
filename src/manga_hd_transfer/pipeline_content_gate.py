from __future__ import annotations

from .config import PipelineConfig


def source_has_no_transferable_text(
    *,
    config: PipelineConfig,
    source_backend,
    source_blocks,
    source_bubbles,
    paired_diff,
    cache_stats: dict,
) -> bool:
    """Pixel routes never recognize text, so they never skip a page from empty OCR."""
    return False
