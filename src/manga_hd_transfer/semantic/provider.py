from __future__ import annotations

import numpy as np

from .schema import SemanticLayoutResult
from .heuristic_layout import analyze_heuristic


def analyze_semantic_layout(image: np.ndarray, cfg, *, role: str = "target") -> SemanticLayoutResult:
    if cfg is None or not bool(getattr(cfg, "enabled", False)):
        return SemanticLayoutResult(False, "disabled", diagnostics={"status": "disabled", "role": role})
    backend = str(getattr(cfg, "backend", "auto") or "auto").strip().lower()
    strategy = str(getattr(cfg, "strategy", "auto") or "auto").strip().lower()
    result = analyze_heuristic(image, cfg, strategy=strategy)
    result.diagnostics["role"] = role
    return result
