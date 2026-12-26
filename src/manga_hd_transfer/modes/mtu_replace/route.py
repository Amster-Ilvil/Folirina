from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

import numpy as np

from ...cache import page_job_fingerprint
from ...io_utils import read_image, save_json, stem_id, write_image
from ...mode_contracts import mode_artifact_violations
from ...models import PageProject, QAItem
from ...pipeline_passthrough import emit_passthrough_page
from ...registration import warp_source_to_target
from ...storage_clone import publish_independent_file, publish_independent_png, workspace_png_params, write_workspace_png
from . import SPEC
from .installation import require_installation


def _run_worker(config, source, target, check_cancel, cancel_cb):
    root, python, profile = require_installation(config.mtu_replace.model_dump(mode="json"))

    worker = Path(__file__).with_name("worker.py")
    with TemporaryDirectory(prefix="folirina-mtu-") as temporary:
        work = Path(temporary)
        write_image(work / "page.png", target)
        write_image(work / "manga_translator_work" / "translated_images" / "page.png", source)
        env = dict(os.environ)
        for key in ("PYTHONHOME", "PYTHONPATH", "QT_PLUGIN_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH"):
            env.pop(key, None)
        env.update(QT_QPA_PLATFORM="offscreen", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        env.setdefault("MPLCONFIGDIR", str(work / "matplotlib"))
        env.setdefault("YOLO_CONFIG_DIR", str(work / "ultralytics"))
        if sys.platform == "darwin":
            env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1" if config.runtime.mps_fallback else "0"
        logfile = work / "mtu.log"
        deadline = time.monotonic() + config.mtu_replace.timeout_seconds
        with logfile.open("wb") as log, subprocess.Popen(
            [str(python), str(worker), str(work), str(root), str(profile), config.runtime.device,
             str(config.mtu_replace.mask_dilation_cap_px), str(config.mtu_replace.font_path or ""),
             config.mtu_replace.render_direction],
            cwd=root, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=env,
        ) as process:
            try:
                while process.poll() is None:
                    check_cancel(cancel_cb, "mtu_replace")
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"MTU 替换超过 {config.mtu_replace.timeout_seconds} 秒。")
                    try:
                        process.wait(timeout=0.25)
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
        check_cancel(cancel_cb, "mtu_replace")
        if process.returncode != 0:
            with logfile.open("rb") as log:
                log.seek(max(0, logfile.stat().st_size - 6500))
                details = log.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"MTU 替换失败（退出码 {process.returncode}）\n{details}")

        payload = json.loads((work / "result.json").read_text(encoding="utf-8"))
        if not payload["applied_count"]:
            return target, None, None, payload
        result = read_image(work / "final.png")
        inpainted = read_image(work / "inpainted.png")
        mask = read_image(work / "mask.png")[:, :, 0]
        if result.shape != target.shape or inpainted.shape != target.shape:
            raise RuntimeError("MTU 返回的图像尺寸与日文原图不同。")
        if mask.shape != target.shape[:2]:
            raise RuntimeError("MTU 返回的去字蒙版尺寸与日文原图不同。")
        return result, inpainted, mask, payload


def run_page(
    config, pair, page_root, final_path, mark, *, source, target, registration,
    pair_check, cache_stats, cancel_cb, check_cancel, emit_progress,
) -> PageProject:
    base_meta = {"page_pairing_check": pair_check.to_dict(), "cache": dict(cache_stats)}
    qa = []
    if pair_check.same_page:
        emit_progress(32, "mtu_replace", "MTU 正在识别、修补背景并重新排版")
        aligned = warp_source_to_target(source, registration)
        result, inpainted, mask, payload = _run_worker(config, aligned, target, check_cancel, cancel_cb)
        if payload.get("requested_device") == "auto" and payload.get("device") == "cpu":
            qa.append(QAItem("mtu_cpu_fallback", "info", "MTU 未检测到可用的 GPU，本页使用 CPU。"))
        unmatched = payload.get("matching", {}).get("unmatched", [])
        if unmatched:
            qa.append(QAItem(
                "mtu_unmatched_translation", "warning",
                f"MTU 有 {len(unmatched)} 处中文未能匹配到日文，请复核。",
                value=len(unmatched), meta={"regions": unmatched},
            ))
        if payload["applied_count"] > 0 and not np.array_equal(result, target):
            return _persist(config, pair, Path(page_root), final_path, mark, source, target,
                            registration, base_meta, result, inpainted, mask, payload, qa)
        reason = "mtu_no_matched_rendered_regions"
        message = "MTU 没有找到可替换的中日文字区域。"
    else:
        payload = {"applied_count": 0, "regions": []}
        reason = "mtu_rejected_page_pair"
        message = "中日页面未通过配准校验。"
    payload["reason"] = reason
    return emit_passthrough_page(
        config, pair, page_root, final_path, mark, source=source, target=target,
        registration=registration, passthrough_reason=reason,
        extra_meta={**base_meta, SPEC.key: payload}, qa=[*qa, QAItem(reason, "warning", message)],
    )


def _persist(config, pair, root, final_path, mark, source, target, registration,
             base_meta, result, inpainted, mask, payload, qa):
    # Each new automatic result owns a new set of text-box positions.
    payload["text_box_generation"] = uuid4().hex
    final = root / "final.png"
    book_final = Path(final_path) if final_path is not None else final
    level = config.export.persistent_png_compression
    write_workspace_png(final, result, level=level)
    if book_final != final:
        publish_independent_file(final, book_final)

    artifacts = {"final": str(final), "book_final": str(book_final)}
    for role, original, image in (
        ("source_original", pair.source_path, source), ("target_original", pair.target_path, target),
    ):
        destination = root / f"{role}.png"
        cloned = config.export.prefer_input_reflink and publish_independent_png(original, destination)
        if not cloned:
            write_workspace_png(destination, image, level=level)
        artifacts[role] = str(destination)
    for key, filename, image in (
        ("inpainted", "mtu_inpainted.png", inpainted),
        ("clear_mask", "mtu_erase_mask.png", mask),
    ):
        if image is not None:
            destination = root / filename
            if key == "clear_mask":
                write_image(destination, image, params=workspace_png_params(config.export.sparse_png_compression))
            else:
                write_workspace_png(destination, image, level=level)
            artifacts[key] = str(destination)
    save_json(root / "mtu_replace.json", payload)
    artifacts["mtu_replace_json"] = str(root / "mtu_replace.json")
    save_json(root / "page_management.json", mark.to_dict())

    violations = mode_artifact_violations(SPEC.key, root)
    return PageProject(
        page_id=stem_id(pair.target_path), pair=pair, registration=registration,
        source_blocks=[], target_blocks=[], source_bubbles=[], target_bubbles=[],
        source_units=[], target_units=[], matches=[], artifacts=artifacts, qa=qa,
        meta={
            **base_meta,
            SPEC.key: payload,
            "page_management": mark.to_dict(),
            "transfer_mode": SPEC.key,
            "mode_contract": SPEC.contract.to_dict(),
            "mode_execution": {"pass": True, "ocr_used": True, "violations": []},
            "mode_isolation": {
                "pass": not violations, "violations": violations,
                "requested_mode": SPEC.key, "selected_strategy": SPEC.key,
            },
            "job_fingerprint": page_job_fingerprint(pair, config),
            "auto_applied_count": payload["applied_count"],
            "registration_route": registration.diagnostics.get("route", registration.method),
        },
    )
