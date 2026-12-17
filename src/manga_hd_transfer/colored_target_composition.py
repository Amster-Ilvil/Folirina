"""Compose pixel-mode translations over an independently cleaned colour master."""
from dataclasses import dataclass, field

import cv2
import numpy as np

from .target_text_removal import coloured_container_removal, inpaint_target
from .text_ink_equivalence import equivalent_registered_ink


@dataclass
class TargetFirstComposition:
    image: np.ndarray
    clean_base: np.ndarray
    clear_mask: np.ndarray
    authority: np.ndarray
    source_layer: np.ndarray
    diagnostics: dict
    deferred_white_regions: list = field(default_factory=list, repr=False)
    deferred_white_source_proofs: list = field(default_factory=list, repr=False)

    def resolve_verified_white_cleanup(self, white_clear_mask: np.ndarray, *, final_image=None, white_diagnostics=None) -> None:
        """Settle optional-layout warnings only after proven white blank-first.

        A missing Koharu SOURCE mask is not proof that the final white bubble
        failed: its mode-owned raster/text foreground may have been rendered by
        the later white-bubble stage. Require every original dark TARGET pixel
        in the proven white interior to have actual blank-first erase authority.
        Coloured/gradient regions and incomplete cleanups remain blocking.
        """
        if white_clear_mask.shape != self.clear_mask.shape:
            raise ValueError("white cleanup authority dimensions differ")
        rows = self.diagnostics.get("rows", [])
        for index, box, required in self.deferred_white_regions:
            x0, y0, x1, y1 = box
            active = required > 0
            if np.any(active) and np.all(white_clear_mask[y0:y1, x0:x1][active] > 0):
                rows[index].update(
                    status="resolved_verified_white_blank_first",
                    verified_white_cleared_pixels=int(np.count_nonzero(active)),
                )

        # A global page-warp SOURCE paper test can fail for a bubble that
        # Direct fitted locally.  Resolve that *intermediate* finding only
        # after the same verified TARGET interior was blanked and the locally
        # audited SOURCE ink survived the final ordered composition.  Do not
        # grant a write or accept another bubble's mask.
        if final_image is None or final_image.shape != self.image.shape or not white_diagnostics:
            return
        final_gray = cv2.cvtColor(final_image, cv2.COLOR_BGR2GRAY)
        by_id = {str(row.get("target_bubble_id")): row for row in white_diagnostics.get("rows", [])}
        for index, box, required, expected_dark in self.deferred_white_source_proofs:
            x0, y0, x1, y1 = box
            row = rows[index]
            proof = by_id.get(str(row.get("id")), {})
            area = int(np.count_nonzero(required))
            ink = int(np.count_nonzero(expected_dark))
            if (area <= 0 or ink < 18 or not proof.get("trusted_direct_geometry")
                    or proof.get("target_pixels_reused_in_interior") is not False
                    or int(proof.get("cleared_interior_pixels", 0)) != area
                    or int(proof.get("translated_ink_pixels", 0)) < 18
                    or not np.all(white_clear_mask[y0:y1, x0:x1][required > 0] > 0)
                    or not np.all(final_gray[y0:y1, x0:x1][expected_dark > 0] <= 220)):
                continue
            row.update(status="resolved_local_direct_verified_white_blank_first",
                       original_status="deferred_source_is_not_monochrome_paper",
                       verified_white_cleared_pixels=area,
                       verified_mode_dark_pixels=ink)

    def review_findings(self) -> tuple[list, list]:
        rows = self.diagnostics.get("rows", [])
        # Text-only regions without a semantic bubble are intentionally skipped
        # by this whole-container cleaner. They remain visible in diagnostics,
        # while the owning text-transfer audit reports any untranslated residue.
        unresolved = [
            row for row in rows
            if str(row.get("status", "")).startswith("deferred_")
            and row.get("status") != "deferred_white_geometry_missing"
        ]
        residual = [row for row in rows if row.get("status") == "applied_target_first_lama"
                    and (int(row.get("unchanged_target_dark_pixels_outside_source_ink", 0)) > 16
                         or int(row.get("clean_base_dark_pixels", 0)) > 16)]
        return unresolved, residual


def _paper_is_spatially_flat(target, sample_mask):
    """Separate JPEG noise from a coherent gradient before exact colour fill."""
    x, y, w, h = cv2.boundingRect(sample_mask.astype(np.uint8))
    medians = []
    for iy in range(3):
        for ix in range(3):
            x0, x1 = x + w * ix // 3, x + w * (ix + 1) // 3
            y0, y1 = y + h * iy // 3, y + h * (iy + 1) // 3
            pixels = target[y0:y1, x0:x1][sample_mask[y0:y1, x0:x1]]
            if len(pixels) >= 32:
                medians.append(np.median(pixels, axis=0))
    return len(medians) >= 3 and np.max(np.ptp(np.asarray(medians), axis=0)) <= 3


def compose_coloured_containers(
    target, proposed, aligned_source, source_ink, records, callback, *, target_bubbles=None,
    preserve_neutral_dark_ink=False,
):
    if proposed.shape != target.shape or aligned_source.shape != target.shape or source_ink.shape != target.shape[:2]:
        raise ValueError("TARGET-first composition dimensions differ")
    shape = target.shape[:2]
    clear = np.zeros(shape, np.uint8)
    owned = np.zeros(shape, np.uint8)
    restore = np.zeros(shape, np.uint8)
    source_support = np.zeros(shape, np.uint8)
    white_clear = np.zeros(shape, np.uint8)
    source_gray = cv2.cvtColor(aligned_source, cv2.COLOR_BGR2GRAY)
    source_sat = cv2.cvtColor(aligned_source, cv2.COLOR_BGR2HSV)[..., 1]
    rows, plans, deferred_white_regions, deferred_white_source_proofs = [], [], [], []
    semantic_bubbles = {}
    for bubble in target_bubbles or ():
        bubble_id = str(getattr(bubble, "id", "") or (bubble.get("id", "") if isinstance(bubble, dict) else ""))
        if bubble_id:
            semantic_bubbles[bubble_id] = bubble
    flat_fills = []
    for record in records or ():
        if not bool(getattr(record, "applied", False)):
            continue
        box = getattr(record, "target_bbox", None)
        if not box or len(box) != 4:
            continue
        x0, y0, x1, y1 = map(int, box)
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(shape[1], x1), min(shape[0], y1)
        if x1 <= x0 or y1 <= y0:
            continue
        seed = np.zeros(shape, np.uint8)
        seed[y0:y1, x0:x1] = 255
        plan = coloured_container_removal(target, seed)
        if not np.any(plan.domain):
            if plan.diagnostics.get("reason") not in {"not_coloured_container", "empty_seed"}:
                rows.append({"id": str(getattr(record, "target_bubble_id", "")),
                             "status": "deferred_target_container_unproven", **plan.diagnostics})
            continue
        white_plan = plan.diagnostics.get("reason") == "target_white_container_holes"
        if white_plan:
            from .white_bubble_composite import replacement_white_bubble_interior
            # Use the matched TARGET bubble geometry as the erase authority.
            # Deriving a new polygon from the flood itself is circular: a flood
            # that has escaped a burst balloon can look like a large, closed
            # white panel and pass a paper test.  The semantic polygon is
            # independent evidence and keeps rays, screentone and nearby art
            # outside the bubble untouched.
            bubble_id = str(getattr(record, "target_bubble_id", "") or "")
            bubble = semantic_bubbles.get(bubble_id)
            if bubble is None:
                if target_bubbles is not None:
                    rows.append({
                        "id": bubble_id,
                        "status": "deferred_white_geometry_missing",
                        "white_domain_pixels": int(cv2.countNonZero(plan.domain)),
                        "white_domain_bbox": list(cv2.boundingRect(plan.domain)),
                    })
                    continue
                # Backward-compatible utility use without a semantic bubble
                # collection. The production pipeline always supplies matched
                # TARGET geometry; isolated callers retain the prior proof path.
                contours, _ = cv2.findContours(plan.domain, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                polygon = max(contours, key=cv2.contourArea).reshape(-1, 2).tolist() if contours else []
                bubble = {"polygon": polygon, "kind": "speech", "confidence": 1.0}
            inner, guard_diag = replacement_white_bubble_interior(target, bubble)
            if inner is None:
                rows.append({
                    "id": bubble_id,
                    "status": "deferred_white_geometry_unproven",
                    "white_geometry_guard": guard_diag,
                    "white_domain_pixels": int(cv2.countNonZero(plan.domain)),
                    "white_domain_bbox": list(cv2.boundingRect(plan.domain)),
                })
                continue
            plan.diagnostics["white_geometry_guard"] = guard_diag
            plan.diagnostics["white_domain_pixels_before_geometry_clip"] = int(cv2.countNonZero(plan.domain))
            plan.diagnostics["white_domain_bbox_before_geometry_clip"] = list(cv2.boundingRect(plan.domain))
            plan.domain = inner.copy()
            plan.mask = inner
            plan.diagnostics["domain_pixels"] = int(cv2.countNonZero(inner))
            plan.diagnostics["domain_bbox"] = list(cv2.boundingRect(inner))
            plan.diagnostics["clear_pixels"] = int(cv2.countNonZero(inner))
        domain = plan.domain > 0
        if np.count_nonzero(domain & (owned > 0)) / max(1, np.count_nonzero(domain)) > 0.5:
            continue
        row = {"id": str(getattr(record, "target_bubble_id", "")), **plan.diagnostics}
        paper = (source_gray[domain] >= 215) & (source_sat[domain] <= 35)
        if float(np.mean(paper)) < 0.65:
            rows.append({**row, "status": "deferred_source_is_not_monochrome_paper"})
            # Only the Direct local raster route can provide independent
            # completeness proof when the global warp is not white paper.
            if (preserve_neutral_dark_ink and white_plan
                    and bool(getattr(record, "content_complete", False))
                    and getattr(record, "geometry_mode", "") == "source_direct_container"
                    and plan.diagnostics.get("white_geometry_guard", {}).get("trusted_direct_geometry")):
                clarity = (getattr(record, "meta", {}) or {}).get("text_only_transfer", {}).get("white_source_clarity", {})
                if clarity.get("applied") and clarity.get("source_raster_fidelity_lock"):
                    rx, ry, rw, rh = cv2.boundingRect(plan.domain)
                    required = plan.domain[ry:ry+rh, rx:rx+rw].copy()
                    pg = cv2.cvtColor(proposed[ry:ry+rh, rx:rx+rw], cv2.COLOR_BGR2GRAY)
                    expected_dark = ((required > 0) & (pg <= 220)).astype(np.uint8)
                    deferred_white_source_proofs.append((len(rows)-1, (rx,ry,rx+rw,ry+rh), required, expected_dark))
            continue
        # The target mask has already been built without reading SOURCE. SOURCE
        # is consulted only now to admit and render translated lettering.
        interior = cv2.erode(plan.domain, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
        ink = (source_ink > 0) & interior & (source_gray < 235)
        # Detector support can contain isolated holes inside solid SOURCE
        # strokes. Recover only enclosed, tiny gaps whose original raster is
        # dark; actual white counters in characters remain untouched.
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            (~ink).astype(np.uint8), connectivity=8
        )
        for component in range(1, count):
            x, y, w, h, area = stats[component]
            if area > 16 or x == 0 or y == 0 or x+w == shape[1] or y+h == shape[0]:
                continue
            gap = labels[y:y+h, x:x+w] == component
            eligible = interior[y:y+h, x:x+w] & (source_gray[y:y+h, x:x+w] < 180)
            if np.all(eligible[gap]):
                ink[y:y+h, x:x+w][gap] = True
        if white_plan and np.count_nonzero(ink) >= 16:
            # The independently proven white balloon interior owns the erase
            # scope. SOURCE ink masks are detector hints, not glyph stencils:
            # intersecting them here erased real CJK strokes already published
            # by Direct's source-raster renderer (JP006). Keep every neutral
            # source stroke and its antialiasing inside that proven interior.
            # Coloured/gradient containers retain their conservative ink gate.
            ink = domain & (source_gray < 248) & (source_sat <= 35)
            if preserve_neutral_dark_ink:
                # HSV saturation is unstable near black: [5, 4, 5] is nearly
                # neutral but has saturation 51. Recover only real, dark SOURCE
                # pixels inside both the verified balloon and its ink evidence.
                near_black = domain & (source_ink > 0) & (source_gray <= 90) & ~ink
                repair = near_black.copy()
                repair[near_black] = np.ptp(aligned_source[near_black], axis=1) <= 6
                ink |= repair
                row["near_neutral_source_core_pixels"] = int(np.count_nonzero(repair))
            row["source_lettering_policy"] = "complete_raster_in_verified_white_interior"
            row["source_strokes_recovered_pixels"] = int(np.count_nonzero(
                ink & ~((source_ink > 0) & interior & (source_gray < 235))
            ))
        if np.count_nonzero(ink) < 16:
            rows.append({**row, "status": "deferred_missing_source_lettering"})
            if white_plan:
                required = ((plan.mask > 0) & (target.min(axis=2) < 235)).astype(np.uint8)
                if np.any(required):
                    rx, ry, rw, rh = cv2.boundingRect(required)
                    deferred_white_regions.append((
                        len(rows) - 1, (rx, ry, rx + rw, ry + rh),
                        required[ry:ry+rh, rx:rx+rw].copy(),
                    ))
            continue
        compare_scope = np.maximum(plan.mask, ink.astype(np.uint8)*255)
        if equivalent_registered_ink(aligned_source, target, compare_scope):
            rows.append({**row, "status": "preserved_shared_lettering"})
            continue
        # Prove flat TARGET colour independently of SOURCE. Model inpainting of
        # neon paper can leave pale outlines of the old glyphs, invisible to a
        # dark-pixel residual audit. Exact paper reconstruction avoids that.
        colour_inner = cv2.erode(plan.domain, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        sample_mask = (colour_inner > 0) & (plan.mask == 0)
        samples = target[sample_mask]
        flat_colour = None
        if not white_plan and len(samples) >= max(64, int(np.count_nonzero(colour_inner) * .5)):
            paper_colour = np.median(samples, axis=0)
            deviations = np.max(np.abs(samples.astype(np.float32) - paper_colour), axis=1)
            paper_hsv = cv2.cvtColor(np.uint8([[paper_colour]]), cv2.COLOR_BGR2HSV)[0, 0]
            # Compression noise can exceed a few levels, but a coherent spatial
            # colour change is a gradient and must never become a median fill.
            if (paper_hsv[1] >= 18 and paper_hsv[2] >= 64
                    and np.percentile(deviations, 95) <= 10
                    and _paper_is_spatially_flat(target, sample_mask)):
                flat_colour = np.rint(paper_colour).astype(np.uint8)
        if callback is None and not white_plan and flat_colour is None:
            rows.append({**row, "status": "deferred_inpainting_unavailable"})
            continue
        owned[domain] = 255
        clear = np.maximum(clear, plan.mask)
        if white_plan:
            white_clear = np.maximum(white_clear, plan.mask)
        if flat_colour is not None:
            plan.mask = colour_inner
            clear = np.maximum(clear, colour_inner)
            flat_fills.append((colour_inner, flat_colour))
        source_support[ink] = 255
        # The proven contour belongs to this container, but its external fringe
        # can contain accepted lettering from a neighbouring region. Never
        # restore original TARGET over edits outside this container's authority.
        restore = np.maximum(restore, plan.domain)
        row["status"] = "applied_white_blank_first" if white_plan else "applied_target_first_lama"
        if flat_colour is not None:
            row.update(status="applied_flat_colour_blank_first", paper_bgr=flat_colour.tolist())
        rows.append(row)
        plans.append((plan, row))
    if not plans:
        return TargetFirstComposition(proposed, target.copy(), clear, restore,
                                      np.zeros((*shape, 4), np.uint8),
                                      {"applied": 0, "rows": rows}, deferred_white_regions, deferred_white_source_proofs)
    model_mask = clear.copy(); model_mask[white_clear > 0] = 0
    for flat_mask, _ in flat_fills:
        model_mask[flat_mask > 0] = 0
    def defer_model_failure(exc, stage):
        # This optional colour-composition stage is atomic: never publish its
        # partially cleaned base or grant write authority after a runner error.
        # Keep the preceding Direct candidate available for manual review and
        # let review_findings() produce the existing blocking QA item.
        detail = f"{type(exc).__name__}: {exc}"
        for _plan, row in plans:
            row.update(status="deferred_inpainting_failed", inpainting_stage=stage,
                       inpainting_error=detail)
        empty = np.zeros(shape, np.uint8)
        return TargetFirstComposition(proposed.copy(), target.copy(), empty.copy(),
                                      empty.copy(), np.zeros((*shape, 4), np.uint8),
                                      {"applied": 0, "rows": rows, "model": {
                                          "status": "deferred", "stage": stage,
                                          "error": detail, "rolled_back": True}},
                                      deferred_white_regions, deferred_white_source_proofs)
    if np.any(model_mask):
        try:
            clean, model_diagnostics = inpaint_target(target.copy(), model_mask.copy(), callback)
        except (RuntimeError, OSError) as exc:
            return defer_model_failure(exc, "initial")
    else:
        clean, model_diagnostics = target.copy(), {"clear_pixels": 0, "model_invoked": False}
    clean[white_clear > 0] = 255
    for flat_mask, paper_colour in flat_fills:
        clean[flat_mask > 0] = paper_colour
    # Inpainting can itself leave or hallucinate a small fragment. Inspect the
    # clean base before adding Chinese, and retry once within the same container.
    retry = np.zeros(shape, np.uint8)
    audit_scopes = []
    target_gray = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
    clean_gray = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)
    for plan, row in plans:
        interior = cv2.erode(plan.domain, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
        if not np.any(interior):
            interior = plan.mask > 0
        dark_limit = min(100, float(np.percentile(target_gray[interior], 75))-45)
        residual = interior & (plan.mask > 0) & (clean_gray < dark_limit)
        audit_scopes.append((interior, dark_limit))
        if np.count_nonzero(residual) > 16:
            expanded = cv2.dilate(residual.astype(np.uint8)*255,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
            expanded[~interior] = 0
            retry = np.maximum(retry, expanded)
    if np.any(retry):
        try:
            clean, retry_diagnostics = inpaint_target(clean.copy(), retry.copy(), callback)
        except (RuntimeError, OSError) as exc:
            return defer_model_failure(exc, "residual_retry")
        clear = np.maximum(clear, retry)
        model_diagnostics["residual_retry"] = retry_diagnostics
    # Koharu-style deterministic cleanup is safe for an actually uniform white
    # balloon. LaMa can leave faint phantom glyphs even after its second pass.
    # Colour or gradient balloons never enter this exact-paper branch.
    for plan, row in plans:
        if row.get("reason") != "target_white_container_holes":
            continue
        interior = cv2.erode(plan.domain, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
        clean[plan.mask > 0] = 255
        row["flat_white_cleanup"] = True
    alpha = np.where(source_support > 0, (255.0-source_gray.astype(np.float32))/255.0, 0.0)
    source_layer = np.zeros((*shape, 4), np.uint8)
    source_layer[..., 3] = np.rint(alpha*255).astype(np.uint8)
    out = proposed.copy()
    use = restore > 0
    out[use] = clean[use]
    translated = np.clip(clean.astype(np.float32)*(1.0-alpha[..., None]), 0, 255).astype(np.uint8)
    out[source_support > 0] = translated[source_support > 0]
    for (plan, row), (interior, dark_limit) in zip(plans, audit_scopes):
        # Audit the whole interior, not just the mask that we generated: a
        # mask-based audit cannot discover lettering that the mask missed.
        original_dark = interior & (target_gray < dark_limit)
        retained = original_dark & np.all(out == target, axis=2) & (alpha < 0.05)
        row["unchanged_target_dark_pixels_outside_source_ink"] = int(np.count_nonzero(retained))
        row["clean_base_dark_pixels"] = int(np.count_nonzero(interior &
            (cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY) < dark_limit)))
        row["source_ink_pixels"] = int(np.count_nonzero((source_support > 0) & (plan.domain > 0)))
    return TargetFirstComposition(out, clean, clear, restore, source_layer, {
        "schema": "folirina.target_first_colour.v1", "applied": len(plans),
        "policy": "target_only_mask_then_lama_then_source_alpha",
        "source_background_composited": False, "model": model_diagnostics, "rows": rows,
    }, deferred_white_regions, deferred_white_source_proofs)
