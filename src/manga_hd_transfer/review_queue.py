"""Collect book QA and render aligned crops for a batch of review pages."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .io_utils import load_json, natural_key, read_image, write_image
from .manual_effect import align_source_to_target


VERDICTS = ("unreviewed", "accepted", "fixed", "rejected")

# Fault -> tool mapping (koharu-style): name the existing review tool that
# fixes each issue class so the queue is actionable without tribal knowledge.
_RECOMMENDED_TOOL_RULES = (
    # residual Japanese / spill / deferred cleanup -> spot repair
    (("spill", "residual", "cleanup_deferred", "text_cleanup"),
     "残笔点修/窄孔+LaMa（仅擦 TARGET 日文层）"),
    # seam / border / layer-order / shift -> polarity base clean / region composite
    (("seam", "border", "layer_order", "rotation", "text_shift", "colour_review"),
     "极性清底（区域复合工具）"),
    # missing transfer / uncovered / no candidate -> manual fill-in
    (("uncovered", "no_candidates", "no_transfer", "content_incomplete",
      "low_coverage", "lettering_missing", "lettering_failed", "unmatched",
      "low_confidence", "content_unverified", "rejected"),
     "人工补漏（手动框选遗漏区域/人工强制迁移蒙版）"),
    # over-erased / restorable candidate -> bring TARGET back
    (("over_erase", "overerase", "mis_erase", "restorable"),
     "TARGET恢复（恢复 TARGET 日文层 / 擦蒙版）"),
    (("workspace_integrity", "output_missing"),
     "重新处理当前页"),
)


def recommended_tool(issue: dict) -> str:
    """Existing review tool recommended for one QA issue (by code/meta)."""
    code = str(issue.get("code") or "").lower()
    meta = issue.get("meta") if isinstance(issue.get("meta"), dict) else {}
    if code == "target_first_colour_review" and meta.get("possible_residual"):
        return "残笔点修/窄孔+LaMa（仅擦 TARGET 日文层）"
    if meta.get("restorable") and "low_confidence" not in code:
        return "TARGET恢复（恢复 TARGET 日文层 / 擦蒙版）"
    for needles, tool in _RECOMMENDED_TOOL_RULES:
        if any(needle in code for needle in needles):
            return tool
    return "区域复合工具（人工复核）"


def _page_verdict(page: Path) -> str:
    """Three-state adjudication stored in review_overrides.json, if any."""
    review = page / "review_overrides.json"
    if not review.is_file():
        return "unreviewed"
    try:
        overrides = load_json(review)
    except (OSError, ValueError, TypeError):
        return "unreviewed"
    verdict = overrides.get("verdict") if isinstance(overrides, dict) else None
    return verdict if verdict in VERDICTS else "unreviewed"


_PIXEL_PRIORITY = {
    "koharu_semantic_uncovered_text": 0,
    "koharu_semantic_uncovered_bubble": 0,
    "direct_patch_rejected": 0,
    "direct_patch_content_incomplete": 1,
    "direct_patch_spill": 1,
    "direct_patch_low_coverage": 1,
    "direct_patch_no_candidates": 2,
    "direct_patch_no_transfer_content": 2,
    "koharu_text_cleanup_deferred": 2,
}


def _priority(issue: dict) -> int:
    code = issue.get("code")
    meta = issue.get("meta") if isinstance(issue.get("meta"), dict) else {}
    if code == "target_first_colour_review" and meta.get("possible_residual"):
        return 0
    if code == "workspace_integrity_failed":
        return 3
    return _PIXEL_PRIORITY.get(code, 4)


def collect_review_queue(output: Path) -> dict:
    pages = output / "pages"
    entries = []
    scanned = complete = 0
    for page in sorted(pages.iterdir(), key=natural_key):
        if not page.is_dir() or page.name.startswith("."):
            continue
        scanned += 1
        qa = page / "qa.json"
        if not (page / "project.json").is_file() or not (page / "final.png").is_file():
            entries.append({"page_id": page.name, "state": "output_missing", "priority": -1,
                            "issues": [], "verdict": _page_verdict(page)})
            continue
        complete += 1
        try:
            issues = load_json(qa)["issues"]
            if not isinstance(issues, list) or not all(isinstance(item, dict) for item in issues):
                raise ValueError("issues must be a list of objects")
        except (OSError, ValueError, TypeError, KeyError) as exc:
            entries.append({"page_id": page.name, "state": "qa_unavailable", "priority": 4,
                            "issues": [], "error": str(exc), "verdict": _page_verdict(page)})
            continue
        issues = [item for item in issues if item.get("severity") in ("error", "warning")]
        if issues:
            issues.sort(key=_priority)
            for issue in issues:
                issue["recommended_tool"] = recommended_tool(issue)
            row = {"page_id": page.name, "state": "needs_inspection", "priority": _priority(issues[0]),
                   "issues": issues, "verdict": _page_verdict(page)}
            review = page / "review_overrides.json"
            if review.is_file():
                try:
                    overrides = load_json(review)
                    if not isinstance(overrides, dict):
                        raise ValueError("review_overrides.json must be an object")
                    regions = overrides.get("manual_effect_regions") or []
                    row["existing_review_regions"] = [
                        region.get("target_bbox") for region in regions
                        if isinstance(region, dict) and region.get("enabled", True) and region.get("target_bbox")
                    ]
                except (OSError, ValueError, AttributeError, TypeError) as exc:
                    row["review_state_error"] = str(exc)
            entries.append(row)
    entries.sort(key=lambda item: (item["priority"], natural_key(Path(item["page_id"]))))
    return {"pages_scanned": scanned, "outputs_found": complete, "queue": entries}


def _valid_box(raw, width: int, height: int):
    if not isinstance(raw, (tuple, list)) or len(raw) != 4:
        return None
    try:
        x0, y0, x1, y1 = map(int, raw)
    except (TypeError, ValueError, OverflowError):
        return None
    if x1 <= x0 or y1 <= y0:
        # A reversed/degenerate box must not be padded into a valid crop.
        return None
    box = max(0, x0 - 18), max(0, y0 - 18), min(width, x1 + 18), min(height, y1 + 18)
    return box if box[0] < box[2] and box[1] < box[3] else None


def _preview(page: Path, row: dict, destination: Path) -> str | None:
    try:
        project = load_json(page / "project.json")
        target = read_image(page / "target_original.png")
        reviewed = page / "final_reviewed.png"
        final = read_image(reviewed if reviewed.is_file() else page / "final.png")
        if final.shape != target.shape:
            raise ValueError("review result and target sizes differ")
        authority = page / "source_authority_original.png"
        source = read_image(authority if authority.is_file() else page / "source_original.png")
        aligned, _ = align_source_to_target(source, target.shape[:2], project)
        height, width = target.shape[:2]
        direct = page / "direct_patch.json"
        records = load_json(direct).get("records", []) if direct.is_file() else []
        by_id = {
            item["target_bubble_id"]: item.get("target_bbox")
            for item in records
            if isinstance(item, dict) and item.get("target_bubble_id")
        }
        boxes = {}
        for issue in row["issues"]:
            meta = issue.get("meta") if isinstance(issue.get("meta"), dict) else {}
            raw = meta.get("bbox") or by_id.get(meta.get("target"))
            box = _valid_box(raw, width, height)
            if box:
                boxes.setdefault(box, issue.get("code", "qa"))
        strips = []
        for (x0, y0, x1, y1), code in (boxes or {(0, 0, width, height): "Full page"}).items():
            scale = min(1.0, 340 / (x1 - x0), 520 / (y1 - y0))
            size = max(1, round((x1 - x0) * scale)), max(1, round((y1 - y0) * scale))
            strip = np.full((size[1] + 44, 3 * (size[0] + 8), 3), 255, np.uint8)
            cv2.putText(strip, f"{x0},{y0},{x1},{y1} {code}", (4, 13), cv2.FONT_HERSHEY_SIMPLEX, .39, (0, 0, 0), 1)
            for i, (label, image) in enumerate(zip(("JP", "CN registered", "Result"), (target, aligned, final))):
                offset = i * (size[0] + 8)
                cv2.putText(strip, label, (offset + 3, 32), cv2.FONT_HERSHEY_SIMPLEX, .39, (0, 0, 0), 1)
                strip[40:40 + size[1], offset:offset + size[0]] = cv2.resize(image[y0:y1, x0:x1], size, interpolation=cv2.INTER_AREA)
            strips.append(strip)
        max_width = max(strip.shape[1] for strip in strips)
        board = np.vstack([cv2.copyMakeBorder(strip, 0, 0, 0, max_width - strip.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for strip in strips])
        write_image(destination, board, [cv2.IMWRITE_JPEG_QUALITY, 92])
    except (OSError, ValueError, TypeError, AttributeError, KeyError, cv2.error) as exc:
        return str(exc)
    return None


def write_review_previews(output: Path, queue: dict, directory: Path, *, limit: int, jobs: int) -> None:
    directory.mkdir(parents=True, exist_ok=False)
    rows = [row for row in queue["queue"] if row["state"] == "needs_inspection"]
    if limit:
        rows = rows[:limit]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        work = []
        for row in rows:
            path = directory / f"{row['page_id']}.jpg"
            work.append((row, path, pool.submit(_preview, output / "pages" / row["page_id"], row, path)))
        for row, path, future in work:
            error = future.result()
            if error is None:
                row["preview"] = str(path)
            else:
                row["preview_error"] = error
