"""Optional local RoMa V2 alignment for MR replacement.

Runs only when both a local roma.pt and a local RoMa runtime are already on
this machine. Nothing is downloaded. Missing pieces skip refine and leave the
aligned donor unchanged.
"""
from __future__ import annotations

import os
from pathlib import Path


from .model_downloads import model_home

ROMA_SHA = "1557dec0d21b62366465f7ff4d5fdf228cc695d0582e196ad2b80e05230828b7"
ROMA_SIZE = 1095883548


def _candidate_weights():
    env_keys = ("FOLIRINA_ROMA_WEIGHTS", "MANGA_ROMA_WEIGHTS")
    for key in env_keys:
        value = os.environ.get(key, "").strip()
        if value:
            yield Path(value).expanduser()
    models_dir = os.environ.get("MANGA_MODELS_DIR", "").strip()
    if models_dir:
        yield Path(models_dir).expanduser() / "roma.pt"
    yield model_home() / "roma.pt"
    home = Path.home()
    yield home / ".config" / "manga-remake-ui" / "models" / "roma.pt"
    yield home / "manga-remake-ui" / "models" / "roma.pt"


def find_local_roma_weights():
    seen = set()
    for path in _candidate_weights():
        resolved = path.resolve() if path.exists() else path
        if resolved in seen:
            continue
        seen.add(resolved)
        if path.is_file() and path.stat().st_size == ROMA_SIZE:
            return path
    return None


def find_local_roma_root():
    env = os.environ.get("FOLIRINA_ROMA_ROOT", "").strip() or os.environ.get("MANGA_ROMA_ROOT", "").strip()
    candidates = []
    if env:
        candidates.append(Path(env).expanduser())
    home = Path.home()
    candidates.extend([
        model_home() / "mr_vision",
        home / "manga-remake-ui",
        Path("/tmp/manga-ui/manga-remake-ui-master"),
    ])
    for root in candidates:
        vision = root / "scripts" / "vision" if (root / "scripts" / "vision").is_dir() else root
        if (vision / "roma" / "src").is_dir() and (vision / "dino").is_dir():
            return vision
    return None


def local_roma_available():
    return find_local_roma_weights() is not None and find_local_roma_root() is not None


def maybe_refine(base_rgb, top_rgb, raw_groups, *, options=None, top_prior=None):
    """Align ``top_rgb`` onto ``base_rgb``.

    Returns ``(aligned, in_bounds, warped_prior, audit)``. When RoMa cannot run,
    ``in_bounds`` is None and the caller keeps its own registration.
    """
    from .mr_compat_align import _DEFAULT_ALIGN_OPTS, _apply_roma_warp_with_bounds
    opts = dict(_DEFAULT_ALIGN_OPTS, **(options or {}))
    weights = find_local_roma_weights()
    root = find_local_roma_root()
    if weights is None or root is None:
        return top_rgb, None, None, {"roma_used": False, "roma_reason": "local_roma_missing"}
    try:
        from .vision_runtime import run_mr_roma
        warp, confidence, device = run_mr_roma(base_rgb, top_rgb, weights=str(weights), root=str(root), sha256=ROMA_SHA)
    except Exception as exc:
        reason = "local_roma_hash_mismatch" if "local_roma_hash_mismatch" in str(exc) else f"local_roma_failed:{type(exc).__name__}"
        return top_rgb, None, None, {"roma_used": False, "roma_reason": reason, "roma_error": str(exc)[:300]}
    if warp.ndim != 3 or warp.shape[-1] != 2 or confidence.shape != warp.shape[:2]:
        return top_rgb, None, None, {"roma_used": False, "roma_reason": "unexpected_roma_shape"}
    result = _apply_roma_warp_with_bounds(
        base_rgb, top_rgb, raw_groups, warp, confidence,
        warp_mode=opts["warp_mode"], nonrigid_strength=opts["nonrigid_strength"],
        resample_filter=opts["resample_filter"], top_prior=top_prior,
    )
    aligned, in_bounds, metrics = result[:3]
    warped_prior = result[3] if top_prior is not None else None
    if metrics["mode"] == "fallback_few_pts":
        return top_rgb, None, None, {"roma_used": False, "roma_reason": "fallback_few_pts", "roma_metrics": metrics}
    audit = {
        "roma_used": True, "roma_device": device, "roma_panels_refined": metrics["panel_hits"],
        "roma_weights": str(weights), "roma_metrics": metrics,
    }
    return aligned, in_bounds, warped_prior, audit
