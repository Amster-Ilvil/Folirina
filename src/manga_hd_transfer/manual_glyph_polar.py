"""Independent glyph transfer + polarity-adaptive target cleanup for QuickReview.

Never modifies automatic modes. Produces a standard `manual_raster` action
compatible with `ReviewBook.edit(action)` and `apply_action`.
"""
from __future__ import annotations

import warnings

import cv2
import numpy as np
from .manual_raster import selection_mask, bitmap_selection, apply_action
from .manual_reletter import patch_action
from .manual_ink_transfer import exclusion_mask
from .manual_ink_protection import protected_ink_support


def _validate_color(name: str, value) -> tuple[int, int, int]:
    """A colour is exactly three integer channels in [0, 255].

    Anything else (300 wrapping modulo 256, -5 raising OverflowError deep in
    uint32 arithmetic, a 2-tuple broadcasting against the patch) is rejected
    up front with the offending value named.
    """
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if (not isinstance(value, (tuple, list)) or len(value) != 3
            or any(isinstance(c, bool) or not isinstance(c, (int, np.integer))
                   or not 0 <= int(c) <= 255 for c in value)):
        raise ValueError(
            f"{name} 必须是 0–255 的三通道整数颜色，收到 {value!r}")
    return tuple(int(c) for c in value)


def _validate_polarity_thresholds(polarity, low, high) -> None:
    if polarity not in ("auto", "dark", "light"):
        raise ValueError(
            f"polarity 必须是 auto/dark/light，收到 {polarity!r}")
    try:
        low_f, high_f = float(low), float(high)
    except (TypeError, ValueError):
        raise ValueError(f"字芯阈值无效：low={low!r} high={high!r}") from None
    if not (np.isfinite(low_f) and np.isfinite(high_f)
            and 0 <= low_f < high_f <= 255 and high_f - low_f >= 24):
        raise ValueError(
            f"字芯阈值无效：需要 0<=low<high<=255 且 high-low>=24，"
            f"收到 low={low!r} high={high!r}")


def detect_target_panel_lines(
    gray: np.ndarray, *, min_len: int = 64, max_width: int = 5
) -> np.ndarray:
    """Detect straight dark panel borders on TARGET only (never run on SOURCE)."""
    dark = (gray < 75).astype(np.uint8) * 255
    h_len = max(int(min_len), int(gray.shape[1] * .32))
    v_len = max(int(min_len), int(gray.shape[0] * .32))
    h_ker = cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1))
    v_ker = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len))
    raw = cv2.bitwise_or(
        cv2.morphologyEx(dark, cv2.MORPH_OPEN, h_ker),
        cv2.morphologyEx(dark, cv2.MORPH_OPEN, v_ker),
    )
    n, labels, stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
    lines = np.zeros(gray.shape, bool)
    for i in range(1, n):
        w, h = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
        if min(w, h) <= int(max_width) and max(w, h) >= int(min_len):
            lines |= labels == i
    if lines.any():
        lines = cv2.dilate(lines.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return lines


def build_target_erase_mask(
    target_bgr: np.ndarray,
    target_seed: np.ndarray,
    scope: np.ndarray,
    *,
    max_rim_px: int = 10,
    protect_panel_lines: bool = True,
    protect_background: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Flood thick white outlines around TARGET seed, isolate hair, protect borders."""
    if isinstance(max_rim_px, bool) or not isinstance(max_rim_px, (int, float, np.integer, np.floating)) \
            or not np.isfinite(float(max_rim_px)) or not 0 <= float(max_rim_px) <= 20:
        raise ValueError(f"max_rim_px 必须在 0–20 之间，收到 {max_rim_px!r}")
    gray = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2GRAY)
    sc = scope.astype(bool)
    seed = target_seed.astype(bool) & sc
    if not seed.any():
        return np.zeros(gray.shape, bool), np.zeros(gray.shape, bool)

    if protect_background:
        # Treat the user rectangle as a search area, not a LaMa mask. Japanese
        # outlined glyphs are recovered from the master, never the composite.
        seed, _ = protected_ink_support(target_bgr, target_bgr, seed,
            polarity='dark', low=35, high=195, preserve_existing=False,
            reject_isolated_specks=True)
    dist = cv2.distanceTransform((~seed).astype(np.uint8), cv2.DIST_L2, 3)
    in_reach = (dist <= float(max_rim_px)) & sc

    # Block dense high-gradient hair hatching beyond immediate seed edge
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)
    bright_rim = (gray >= 195) & in_reach & ((dist <= 3.5) | (grad < 95.0))

    cand = (seed | bright_rim).astype(np.uint8)
    _, labels = cv2.connectedComponents(cand, connectivity=8)
    seed_labels = np.unique(labels[seed])
    seed_labels = seed_labels[seed_labels > 0]
    erase = np.isin(labels, seed_labels)

    # Expand 2px for AA fringe, then strictly re-clamp to scope
    erase = cv2.dilate(
        erase.astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    ) > 0
    erase &= sc

    panel_lines = detect_target_panel_lines(gray) if protect_panel_lines else np.zeros(gray.shape, bool)
    if protect_panel_lines:
        erase &= ~panel_lines
    return erase, panel_lines


def extract_source_glyph_planes(
    source_bgr: np.ndarray,
    target_bgr: np.ndarray,
    source_seed: np.ndarray,
    scope: np.ndarray,
    *,
    valid: np.ndarray,
    excluded: np.ndarray,
    polarity: str = "auto",
    low: int = 35,
    high: int = 195,
    halo_radius: int = -1,
    feather_sigma: float = 0.6,
    source_anchors: np.ndarray | None = None,
    halo_mode: str = "procedural",
    white_paper_ink: bool = False,
    protect_background: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Extract clean Chinese glyph + procedural halo alpha planes.

    SOURCE exclusion is enforced at every stage (core, halo dilation, feathering).
    Panel lines are NEVER subtracted here so cross-frame lettering stays intact.
    """
    _validate_polarity_thresholds(polarity, low, high)
    s_gray = cv2.cvtColor(source_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    t_gray = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2GRAY)
    sc = scope.astype(bool)
    allowed = sc & valid.astype(bool) & (~excluded)
    raw_seed = source_seed.astype(bool)
    seed = raw_seed & allowed
    # Clipping to the authorization/valid/exclusion boundary is a safety
    # invariant, but it must never be silent: report how much was cut.
    seed_clipped_pixels = int(np.count_nonzero(raw_seed & ~allowed))
    if not seed.any():
        raise ValueError("中文有效选区为空（或全部被 SOURCE 排除）")

    # Detect background polarity conflict (dark JP vs painted-white CN)
    ring = (cv2.dilate(sc.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) & (~sc)
    t_bg = float(np.median(t_gray[ring])) if ring.any() else float(np.median(t_gray[sc]))
    s_bg = float(np.median(s_gray[sc]))
    polarity_conflict = (t_bg < 115.0) and (s_bg > 180.0)

    resolved_polarity = polarity
    if polarity == "auto":
        resolved_polarity = "dark" if s_bg >= 128.0 else "light"

    # Extract ink alpha strictly inside seed & allowed
    a = np.clip(
        (high - s_gray) / max(1.0, float(high - low))
        if resolved_polarity == "dark"
        else (s_gray - low) / max(1.0, float(high - low)),
        0.0,
        1.0,
    )
    ink = np.rint(a * 255.0).astype(np.uint8)
    ink[~seed] = 0
    ink[ink < 24] = 0
    ink[excluded] = 0
    # Weak anti-aliased pixels may survive only near an actual strong ink core.
    # A gray scan texture or isolated watermarked edge cannot seed a halo.
    if white_paper_ink:
        # Explicitly selected white-paper glyphs: verify the surrounding SOURCE
        # paper, then preserve thin antialiased strokes instead of requiring
        # a nearly black core. This is not a textured-background fallback.
        src_ring = (cv2.dilate(seed.astype(np.uint8), np.ones((9,9),np.uint8)) > 0) & ~seed & allowed
        neutral = np.ptp(source_bgr.astype(np.int16), axis=2) <= 12
        if (resolved_polarity != "dark" or halo_radius != 0 or int(src_ring.sum()) < 32
                or float(np.mean((s_gray[src_ring] >= 225) & neutral[src_ring])) < .95):
            raise ValueError("细字白底模式需要深色字芯、无描边及可靠中性白底环带")
        ink = np.rint(np.clip((255. - s_gray) / 240., 0., 1.) * 255.).astype(np.uint8)
        ink[~seed | ~neutral | excluded] = 0
        ink[ink < 18] = 0
        strong = (ink >= 40)
    else:
        strong = (ink >= 200)
    protection_meta = {}
    if protect_background and source_anchors is None and not white_paper_ink:
        core, protection_meta = protected_ink_support(source_bgr, target_bgr, seed,
            polarity=resolved_polarity, low=low, high=high, preserve_existing=False,
            core_only=True, reject_isolated_specks=True)
        # Only accepted components can seed a new outline. Limit AA growth to
        # two pixels; the broader search rectangle cannot seed hair strokes.
        strong = core
        ink[~(cv2.dilate(core.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))>0)] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(strong.astype(np.uint8), 8)
    keep = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= (3 if white_paper_ink else 6))
    keep = keep[keep != 0]
    candidates = np.isin(labels, keep)
    total_components = int(len(keep))
    if source_anchors is not None:
        if source_anchors.shape != seed.shape:
            raise ValueError("字芯点选尺寸不匹配")
        hits = np.unique(labels[source_anchors.astype(bool) & seed & candidates])
        keep = np.intersect1d(keep, hits)
        if not len(keep):
            raise ValueError("未点中有效黑芯，请点击正文笔画内部")
    strong = np.isin(labels, keep)
    ink[candidates & ~strong] = 0
    near = cv2.dilate(strong.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    ink[~near] = 0
    if not white_paper_ink: ink[strong] = 255
    if not np.any(ink):
        raise ValueError("当前中文选区内没有符合对比度阈值的字形")

    if halo_mode not in ("procedural", "source"):
        raise ValueError("未知描边模式")
    if halo_mode == "source" and (resolved_polarity != "dark" or polarity_conflict):
        raise ValueError("中文白底极性冲突或浅色字芯：请使用程序描边，原白边不可可靠分离")

    # Procedural halo: auto-enabled on dark target or polarity conflict
    eff_halo = (3 if (t_bg < 145.0 or polarity_conflict) else 0) if halo_radius < 0 else int(halo_radius)
    halo = np.zeros_like(ink)
    if eff_halo > 0:
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * eff_halo + 1, 2 * eff_halo + 1))
        halo = cv2.dilate(ink, ker)
        halo[~allowed] = 0
        halo[excluded] = 0
    # Source-evidenced outline: use only bright, near, neutral SOURCE pixels
    # linked to selected ink. Never copy SOURCE RGB or its background.
    if halo_mode == "source":
        eff_halo = 8 if halo_radius < 0 else int(halo_radius)
        if eff_halo < 1:
            raise ValueError("原描边模式需要非零最大半径")
        dist = cv2.distanceTransform((~strong).astype(np.uint8), cv2.DIST_L2, 5)
        neutral = np.ptp(source_bgr.astype(np.int16), axis=2) <= 24
        reach = (dist <= eff_halo) & allowed & neutral
        # Do not reinterpret unselected black art as a halo seed.
        rim = reach & (s_gray >= 190) & ~strong
        support = ((reach & (s_gray >= 145)) | (ink > 0)) & allowed
        _, rim_labels = cv2.connectedComponents(support.astype(np.uint8), connectivity=8)
        ids = np.unique(rim_labels[strong]); ids = ids[ids > 0]
        rim &= np.isin(rim_labels, ids)
        white_alpha = np.clip((s_gray - 165.) / 65., 0., 1.)
        halo = np.rint(white_alpha * 255.).astype(np.uint8)
        halo[~(reach & (s_gray >= 175) & np.isin(rim_labels, ids))] = 0
        if not halo.any():
            raise ValueError("未找到与选中字芯相连的亮色描边，请缩小选区或改用程序描边")
        # Reconnect a one-pixel antialias gap at the core/rim boundary.
        # The bridge is bounded and cannot seed new outlines in unselected art.
        bridge = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        halo = np.maximum(halo, bridge)
        halo[~allowed] = 0
        observed_support = reach & (cv2.dilate((halo > 0).astype(np.uint8), np.ones((3,3),np.uint8)) > 0)
        observed_support |= (ink > 0) & allowed

    # Optional soft edge, re-clamping to allowed & excluded AFTER blur
    if feather_sigma > 0.0 and not white_paper_ink:
        ink = cv2.GaussianBlur(ink, (3, 3), float(feather_sigma))
        ink[strong] = 255
        ink[~allowed] = 0
        ink[excluded] = 0
        ink[ink < 8] = 0
        if eff_halo > 0:
            halo = cv2.GaussianBlur(halo, (3, 3), float(feather_sigma))
            halo[~allowed] = 0
            halo[excluded] = 0
            halo[halo < 8] = 0
    if halo_mode == "source":
        halo[~observed_support] = 0

    meta = {
        **protection_meta,
        "source_background_protected": bool(protect_background),
        "target_bg_median": round(t_bg, 1),
        "source_bg_median": round(s_bg, 1),
        "polarity_conflict": bool(polarity_conflict),
        "resolved_polarity": resolved_polarity,
        "effective_halo_radius": int(eff_halo),
        "halo_mode": halo_mode,
        "anchor_mode": source_anchors is not None,
        "white_paper_ink": bool(white_paper_ink),
        "selected_components": int(len(keep)),
        "candidate_components": total_components,
        "seed_clipped_pixels": seed_clipped_pixels,
    }
    return ink, halo, meta


def _default_lama_inpaint(base_bgr: np.ndarray, erase_mask: np.ndarray) -> np.ndarray:
    """Delegate background cleanup to the project's existing LaMa raster path."""
    from .manual_raster import make_action
    sel = bitmap_selection(erase_mask)
    act = make_action(base_bgr, sel, "lama")
    return apply_action(base_bgr, act)


def make_glyph_polar_action(
    before: np.ndarray,
    source: np.ndarray,
    target: np.ndarray,
    authorization: dict,
    source_selection: dict,
    target_selection: dict | None,
    *,
    valid: np.ndarray,
    source_exclusion: dict | None = None,
    polarity: str = "auto",
    low: int = 35,
    high: int = 195,
    halo_radius: int = -1,
    ink_color: tuple[int, int, int] = (15, 15, 15),
    halo_color: tuple[int, int, int] = (252, 252, 252),
    max_rim_px: int = 10,
    protect_panel_lines: bool = True,
    feather_sigma: float = 0.6,
    inpaint_fn=None,
    source_anchor_selection: dict | None = None,
    halo_mode: str = "procedural",
    flat_selection: dict | None = None,
    white_paper_ink: bool = False,
    preview_layers: dict | None = None,
    protect_source_background: bool = False,
    protect_target_background: bool = False,
    restore_master: bool = False,
    flat_value: int = 255,
) -> dict:
    """Build a lossless `manual_raster` action for QuickReview."""
    if before.shape != source.shape or before.shape != target.shape or before.dtype != np.uint8 or source.dtype != np.uint8 or target.dtype != np.uint8 or before.ndim != 3 or before.shape[2] != 3:
        raise ValueError("图像尺寸不匹配")
    if valid is None or valid.shape != before.shape[:2]:
        raise ValueError("需要有效配准范围")
    _validate_polarity_thresholds(polarity, low, high)
    ink_color = _validate_color("ink_color", ink_color)
    halo_color = _validate_color("halo_color", halo_color)
    if not -1 <= halo_radius <= 12 or not 0 <= max_rim_px <= 20 or not 0 <= feather_sigma <= 2:
        raise ValueError("描边参数无效")
    scope = selection_mask(before.shape, authorization)
    excluded = exclusion_mask(before.shape, authorization, source_exclusion)
    # Selections extending past the authorization are clipped, not rejected:
    # the GUI paints inside the authorization bbox while the scope itself may
    # be a non-rectangular bitmap, and old recipes must keep replaying.  The
    # authorization stays a hard write boundary, but the clipping is recorded
    # in diagnostics and warned about instead of happening silently.
    clipped: dict[str, int] = {}

    def _clip_to_scope(name: str, selection) -> np.ndarray:
        raw = selection_mask(before.shape, selection)
        clipped[name] = int(np.count_nonzero(raw & ~scope))
        return raw & scope

    src_seed = _clip_to_scope("source", source_selection)
    tgt_seed = (
        _clip_to_scope("target", target_selection)
        if target_selection is not None
        else np.zeros(scope.shape, bool)
    )
    if source_anchor_selection is not None:
        _clip_to_scope("source_anchor", source_anchor_selection)

    erase_mask, panel_lines = build_target_erase_mask(
        target, tgt_seed, scope, max_rim_px=max_rim_px, protect_panel_lines=protect_panel_lines, protect_background=protect_target_background
    )
    ink_a, halo_a, polar_meta = extract_source_glyph_planes(
        source,
        target,
        src_seed,
        scope,
        valid=valid,
        excluded=excluded,
        polarity=polarity,
        low=low,
        high=high,
        halo_radius=halo_radius,
        feather_sigma=feather_sigma,
        source_anchors=selection_mask(before.shape, source_anchor_selection) if source_anchor_selection is not None else None,
        halo_mode=halo_mode,
        white_paper_ink=white_paper_ink,
        protect_background=protect_source_background,
    )

    # White paper is an explicitly drawn, independent authority, not a
    # brightness heuristic or an expanded text box. AI never rewrites it.
    if flat_selection is not None and protect_panel_lines and not tgt_seed.any():
        panel_lines = detect_target_panel_lines(cv2.cvtColor(target, cv2.COLOR_BGR2GRAY))
    flat = (_clip_to_scope("flat", flat_selection) & ~panel_lines
            if flat_selection is not None else np.zeros(scope.shape, bool))
    if any(clipped.values()):
        warnings.warn(
            "字形迁移选区超出授权范围，已裁剪到授权区内："
            + "，".join(f"{name} {count}px" for name, count in clipped.items() if count),
            UserWarning, stacklevel=2)
    # A manually drawn white-paper selection must obey the same colour
    # barrier as the click suggestion. Never whiten coloured artwork.
    if flat_value not in (0, 255):
        raise ValueError("纯色清底仅支持黑或白")
    if flat.any():
        chromatic = np.ptp(target.astype(np.int16), axis=2) > 12
        if np.any(flat & chromatic):
            raise ValueError("手绘白底范围含彩色像素，请缩小范围或改用纹理修复")
    erase_mask |= flat
    ai = erase_mask & ~flat
    cleaned = before.copy()
    # Explicit rebuild mode: restores only the independently authorized scope.
    # Off by default, because the scope may contain earlier manual edits.
    restore = scope & ~panel_lines if restore_master else np.zeros_like(scope)
    cleaned[restore] = target[restore]
    working = target.copy()
    # Scanned black paper is often RGB 4–12 rather than literal zero. Sample
    # dark neutral pixels in the manually authorized flat region; avoid
    # creating a visible black rectangle in otherwise uniform artwork.
    fill_value = int(flat_value)
    if flat.any() and flat_value == 0:
        local_gray = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
        samples = local_gray[flat & (local_gray <= 24)]
        if samples.size >= 32:
            fill_value = int(np.rint(np.median(samples)))
    working[flat] = fill_value
    cleaned[flat] = fill_value
    if ai.any():
        runner = inpaint_fn if inpaint_fn is not None else _default_lama_inpaint
        inpainted = runner(working, ai)
        if not isinstance(inpainted, np.ndarray) or inpainted.shape != target.shape or inpainted.dtype != np.uint8:
            raise ValueError("清底输出无效")
        cleaned[ai] = inpainted[ai]
    if preview_layers is not None:
        preview_layers['cleaned'] = cleaned.copy()
        preview_layers['ink'] = ink_a.copy()
        preview_layers['halo'] = halo_a.copy()
        preview_layers['flat'] = flat.copy()
        preview_layers['ai'] = ai.copy()

    # 2. Exact write mask MUST match all actually modified pixels after feathering
    write_mask = (restore | erase_mask | (ink_a > 0) | (halo_a > 0)) & scope
    if not write_mask.any():
        raise ValueError("没有需要写入的像素")

    # 3. Composite Chinese halo + ink (cross-frame allowed, excluded strictly blocked)
    sel = bitmap_selection(write_mask)
    x, y, u, v = sel["box"]
    patch = cleaned[y:v, x:u].copy()
    a_loc = ink_a[y:v, x:u].astype(np.uint32)[:, :, None]
    h_loc = halo_a[y:v, x:u].astype(np.uint32)[:, :, None]
    ex_loc = excluded[y:v, x:u]
    a_loc[ex_loc] = 0
    h_loc[ex_loc] = 0

    bg = (patch.astype(np.uint32) * (255 - h_loc) + np.asarray(halo_color, np.uint32) * h_loc + 127) // 255
    comp = ((bg * (255 - a_loc) + np.asarray(ink_color, np.uint32) * a_loc + 127) // 255).astype(np.uint8)

    # Guarantee byte-exact preservation outside write_mask
    wm_loc = write_mask[y:v, x:u]
    comp[~wm_loc] = before[y:v, x:u][~wm_loc]

    actual = np.zeros(scope.shape, bool)
    actual[y:v, x:u] = np.any(comp != before[y:v, x:u], axis=2)
    if not actual.any():
        raise ValueError("没有实际像素变化")
    sel = bitmap_selection(actual)
    xx, yy, uu, vv = sel['box']
    act = patch_action(before, [xx, yy, uu, vv], comp[yy-y:vv-y, xx-x:uu-x].copy(), "")
    act.update(
        kind="manual_raster",
        operation="glyph_polar",
        selection=sel,
        opacity=100,
        glyph_polar_recipe={
            "authorization": authorization,
            "source_selection": source_selection,
            "source_anchor_selection": source_anchor_selection,
            "target_selection": target_selection,
            "flat_selection": flat_selection,
            "source_exclusion": source_exclusion,
            "polarity": polarity,
            "low": int(low),
            "high": int(high),
            "halo_radius": int(halo_radius),
            "halo_mode": halo_mode,
            "white_paper_ink": bool(white_paper_ink),
            "protect_source_background": bool(protect_source_background),
            "protect_target_background": bool(protect_target_background),
            "restore_master": bool(restore_master),
            "flat_value": int(flat_value),
            "ink_color": list(ink_color),
            "halo_color": list(halo_color),
            "max_rim_px": int(max_rim_px),
            "protect_panel_lines": bool(protect_panel_lines),
            "feather_sigma": float(feather_sigma),
        },
        glyph_polar_diagnostics={
            **polar_meta,
            "erase_pixels": int(erase_mask.sum()),
            "restore_pixels": int(restore.sum()),
            "flat_fill_pixels": int(flat.sum()),
            "flat_fill_value": fill_value,
            "ai_pixels": int(ai.sum()),
            "panel_protected_pixels": int((panel_lines & scope).sum()),
            "ink_pixels": int((ink_a > 0).sum()),
            "halo_pixels": int((halo_a > 0).sum()),
            "write_pixels": int(actual.sum()),
            "authorized_support_pixels": int(write_mask.sum()),
            "excluded_pixels": int((excluded & scope).sum()),
            "selection_clipped_pixels": dict(clipped),
        },
    )
    return act



def subtract_preview_glyph(before, action, result, layers, selection):
    """Remove explicitly selected glyph/halo pixels using the same clean layer.
    No source RGB, master restoration, or second inpaint. Keep other pixels exact.
    """
    scope=selection_mask(before.shape,action['glyph_polar_recipe']['authorization'])
    m=selection_mask(before.shape,selection)&scope
    cleaned,ink,halo=(layers[k] for k in ('cleaned','ink','halo'))
    if cleaned.shape!=before.shape or result.shape!=before.shape or ink.shape!=scope.shape or halo.shape!=scope.shape:
        raise ValueError('预览图层尺寸不符，请重新生成')
    hit=m&((ink>0)|(halo>0))
    if not hit.any():raise ValueError('未选中已迁移字形或描边')
    out=result.copy();out[hit]=cleaned[hit]
    new_ink=ink.copy();new_halo=halo.copy();new_ink[hit]=0;new_halo[hit]=0
    if not new_ink.any():raise ValueError('减笔会删除全部字形，请缩小选区')
    changed=np.any(out!=before,axis=2)
    if np.any(changed&~scope) or not changed.any():raise ValueError('减笔结果无效')
    sel=bitmap_selection(changed);x,y,u,v=sel['box']
    a={**action,**patch_action(before,sel['box'],out[y:v,x:u],'')}
    a.update(kind='manual_raster',operation='glyph_polar',selection=sel,opacity=100)
    a['glyph_polar_diagnostics']={**action['glyph_polar_diagnostics'],'write_pixels':int(changed.sum()),'ink_pixels':int((new_ink>0).sum()),'halo_pixels':int((new_halo>0).sum()),'preview_subtract_pixels':int(action['glyph_polar_diagnostics'].get('preview_subtract_pixels',0))+int(hit.sum())}
    return a,out,{**layers,'ink':new_ink,'halo':new_halo}
