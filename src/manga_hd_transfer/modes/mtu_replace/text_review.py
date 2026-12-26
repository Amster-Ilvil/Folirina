from __future__ import annotations

import os
import hashlib
import math
from dataclasses import asdict, dataclass
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from ...io_utils import load_json, save_json
from ...manual_review_service import run_manual_review_transaction
from ...result_state import atomic_copy_file, commit_reviewed_result
from ...workspace_guard import PageRunGuard
from .installation import require_installation
from .layout_safety import analyze_layout


EDITS_FILE = "mtu_text_edits.json"


@dataclass(frozen=True)
class TextBoxEdit:
    text: str
    font_size: int
    center: tuple[float, float]
    stroke_width: float | None = None
    angle: float | None = None
    fg_color: tuple[int, int, int] | None = None
    font_family: str | None = None
    line_spacing: float | None = None
    letter_spacing: float | None = None
    direction: str | None = None
    alignment: str | None = None


def _final_digest(page: Path) -> str:
    """Detect changes by other review tools, even on filesystems with coarse mtimes."""
    digest = hashlib.sha256()
    with (page / "final.png").open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_edit(index: int, edit: TextBoxEdit, rows: list[dict]) -> None:
    if not isinstance(index, int) or not 0 <= index < len(rows):
        raise ValueError(f"无效的 MTU 文本框编号：{index}")
    if not edit.text.strip() or len(edit.text) > 20000:
        raise ValueError(f"第 {index + 1} 个文字框内容为空或过长。")
    if not isinstance(edit.font_size, int) or not 1 <= edit.font_size <= 2048:
        raise ValueError("文字大小必须在 1–2048 px 范围内。")
    if len(edit.center) != 2 or not all(math.isfinite(float(v)) for v in edit.center):
        raise ValueError("文本框中心位置无效。")
    if edit.stroke_width is not None and not 0 <= edit.stroke_width <= 2.0:
        raise ValueError("描边宽度必须在 0–2 范围内。")
    if edit.angle is not None and (not math.isfinite(edit.angle) or not -180 <= edit.angle <= 180):
        raise ValueError("旋转角度必须在 -180–180 度范围内。")
    if edit.fg_color is not None and (len(edit.fg_color) != 3 or any(not 0 <= c <= 255 for c in edit.fg_color)):
        raise ValueError("文字颜色 RGB 值无效。")
    if edit.font_family is not None and len(edit.font_family) > 1024:
        raise ValueError("字体名称或路径过长。")
    for key, value in (("行距", edit.line_spacing), ("字距", edit.letter_spacing)):
        if value is not None and (not isinstance(value, (int, float)) or not math.isfinite(value) or not 0.5 <= value <= 3.0):
            raise ValueError(f"{key}倍率必须在 0.5–3.0 之间。")
    if edit.direction is not None and edit.direction not in ("h", "v", "auto"):
        raise ValueError("仅支持横排、竖排或自动方向。")
    if edit.alignment is not None and edit.alignment not in ("left", "center", "right", "auto"):
        raise ValueError("仅支持左、中、右或自动对齐。")


def load_text_boxes(page: Path) -> tuple[list[dict], dict, str, str]:
    project = load_json(page / "project.json")
    if project.get("meta", {}).get("transfer_mode") != "mtu_replace":
        raise ValueError("当前页没有 MTU 替换结果。")
    result = load_json(page / "mtu_replace.json")
    rows = result["regions"]
    if not isinstance(rows, list):
        raise ValueError("MTU 排版区域格式无效。")
    generation = result.get("text_box_generation", "")
    if not isinstance(generation, str) or not generation:
        raise ValueError("此 MTU 页面缺少排版版本标识，请重新处理页面。")
    state = page / EDITS_FILE
    saved = load_json(state) if state.is_file() else {}
    edits = saved.get("edits", {}) if saved.get("generation", "") == generation else {}
    if not isinstance(edits, dict):
        raise ValueError("已保存 MTU 文本框数据已损坏。")
    return rows, edits, generation, _final_digest(page)


def box_text(index: int, row: dict, saved: dict) -> str:
    entry = saved.get(str(index))
    if entry is not None:
        return entry["text"]
    return str(row.get("translation") or row.get("text") or "").replace("[BR]", "\n")


def validate_render_receipt(edit: TextBoxEdit, result_entry: dict) -> None:
    """Detect renderer/meta divergence instead of calling a mismatched edit PASS."""
    row = result_entry.get("region") or {}
    def close(key: str, expected: float):
        value = row.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or abs(float(value)-expected) > 0.005:
            raise RuntimeError(f"MTU 返回的 {key} 与编辑器设置不一致，拒绝发布。")
    if result_entry.get("text") != edit.text:
        raise RuntimeError("MTU 回传文字与编辑器文字不同，拒绝发布。")
    close("font_size", edit.font_size)
    if not isinstance(row.get("center"), (list,tuple)) or len(row["center"])!=2:
        raise RuntimeError("MTU 回传的中心位置无效，拒绝发布。")
    for got,want in zip(row["center"], edit.center):
        if not isinstance(got,(int,float)) or abs(float(got)-float(want))>0.01:
            raise RuntimeError("MTU 回传中心坐标与编辑器不一致，拒绝发布。")
    for key, val in (("stroke_width",edit.stroke_width),("angle",edit.angle),
                     ("line_spacing",edit.line_spacing),("letter_spacing",edit.letter_spacing)):
        if val is not None:close(key,float(val))
    if edit.fg_color is not None and tuple(row.get("fg_colors") or ()) != tuple(edit.fg_color):
        raise RuntimeError("MTU 回传文字颜色与编辑器不一致，拒绝发布。")
    for key, val in (("font_family",edit.font_family), ("alignment",edit.alignment)):
        if val is not None and row.get(key)!=val:
            raise RuntimeError(f"MTU 回传的 {key} 与编辑器不一致，拒绝发布。")
    if edit.direction is not None:
        actual=row.get("direction")
        expected={"horizontal":"h", "vertical":"v"}.get(edit.direction,edit.direction)
        actual={"horizontal":"h", "vertical":"v"}.get(actual,actual)
        if actual != expected:
            raise RuntimeError("MTU 回传排版方向与编辑器不一致，拒绝发布。")


def save_text_boxes(config, page: Path, expected, changes: dict[int, TextBoxEdit]) -> Path:
    if not changes:
        raise ValueError("没有可保存的文本修改。")
    with PageRunGuard(page, "mtu_text_review"):
        rows, saved, generation, digest = load_text_boxes(page)
        if (rows, saved, generation, digest) != expected:
            raise RuntimeError("本页文字框或最终图像已被其他操作修改，请重新打开编辑器。")
        for index, edit in changes.items():
            _validate_edit(index, edit, rows)
        from PIL import Image
        with Image.open(page / "final.png") as page_img:
            preflight = analyze_layout(rows, saved, changes, page_img.size)
        if preflight["blocking"]:
            raise ValueError("MTU 排版存在安全风险：" + "；".join(preflight["blocking"]))
        edits = [
            {"index": index, **asdict(change),
             "region": saved.get(str(index), {}).get("region", rows[index]),
             "allowed_polygon": preflight["polygons"][index]}
            for index, change in changes.items()
        ]
        root, python, profile = require_installation(config.mtu_replace.model_dump(mode="json"))
        with TemporaryDirectory(prefix="folirina-mtu-text-") as folder:
            work = Path(folder)
            atomic_copy_file(page / "mtu_inpainted.png", work / "clean.png")
            atomic_copy_file(page / "final.png", work / "current.png")
            save_json(work / "edits.json", edits)
            env = dict(os.environ)
            for key in ("PYTHONHOME", "PYTHONPATH", "QT_PLUGIN_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH"):
                env.pop(key, None)
            env.update(QT_QPA_PLATFORM="offscreen", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
            proc = subprocess.run(
                [str(python), str(Path(__file__).with_name("worker.py")), str(work), str(root),
                 str(profile), "--render-text-edits"],
                cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, timeout=config.mtu_replace.timeout_seconds,
            )
            if proc.returncode:
                raise RuntimeError(proc.stdout[-4000:].decode("utf-8", errors="replace"))
            result_entries = load_json(work / "result.json")
            if not isinstance(result_entries, list):
                raise RuntimeError("MTU 排版回执格式无效，未保存。")
            received = set()
            for entry in result_entries:
                index = entry.get("index") if isinstance(entry, dict) else None
                if index not in changes or index in received or not isinstance(entry.get("region"), dict):
                    raise RuntimeError("MTU 排版回执的文字框编号或区域数据不匹配，未保存。")
                validate_render_receipt(changes[index], entry)
                received.add(index)
                saved[str(index)] = entry
            if received != set(changes):
                raise RuntimeError("MTU 未返回全部编辑文字框的排版结果，未保存。")
            if _final_digest(work) == digest:
                raise RuntimeError("MTU 没有生成任何修改后的图像，未保存。")

            def publish() -> Path:
                if _final_digest(page) != digest:
                    raise RuntimeError("保存过程中最终图像被外部修改，已拒绝覆盖。")
                reviewed = atomic_copy_file(work / "final.png", page / "final_reviewed.png")
                save_json(page / EDITS_FILE, {
                    "generation": generation, "edits": saved,
                    "layout_preflight": {"warnings": preflight["warnings"], "blocking": []},
                    "renderer_receipt_checked": True,
                })
                commit_reviewed_result(page, reviewed)
                project = load_json(page / "project.json")
                if not project.get("meta", {}).get("delivery_export"):
                    book_final = project.get("artifacts", {}).get("book_final")
                    if book_final:
                        atomic_copy_file(reviewed, book_final)
                return reviewed

            return run_manual_review_transaction(page, publish, extra_names=(EDITS_FILE,))
