from __future__ import annotations

"""Side-effect-free planning for task-time optional model/runtime preparation.

The GUI and CLI should decide *what a selected configuration explicitly needs*
before launching the expensive pipeline.  This module only plans/validates; it
never imports heavy model packages, starts workers or downloads anything.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .config import PipelineConfig
from .detector_policy import (
    STRATEGY_ALWAYS,
    auxiliary_detectors,
    detector_strategy,
    primary_detector,
    sam2_refine_enabled,
)
from .model_downloads import (
    DIRECTORY_MODEL_REQUIREMENTS,
    discovered_model_path,
    model_candidate_paths,
    model_local_paths,
)


@dataclass(frozen=True, slots=True)
class RuntimeRequirement:
    key: str
    label: str
    profile: str | None = None
    reason: str = ""
    runtime_key: str | None = None


@dataclass(frozen=True, slots=True)
class RuntimePreflightPlan:
    requirements: tuple[RuntimeRequirement, ...]
    errors: tuple[str, ...] = ()

    @property
    def empty(self) -> bool:
        return not self.requirements


def plan_runtime_requirements(config: PipelineConfig) -> RuntimePreflightPlan:
    """Plan model/runtime preparation for the selected mode."""
    rows: list[RuntimeRequirement] = []

    def add(key: str, label: str, *, profile: str | None = None, reason: str = "", runtime_key: str | None = None):
        token = (key, profile or "")
        if any((r.key, r.profile or "") == token for r in rows):
            return
        rows.append(RuntimeRequirement(key, label, profile, reason, runtime_key))

    detector_labels = {
        "koharu_layout": "Koharu Layout RF-DETR Seg 2XL",
        "mangalens": "MangaLens",
        "ysg_obb": "YSG YOLO OBB",
        "rtdetr_v2": "RT-DETR-v2",
        "sam2": "SAM 2.1",
    }
    primary_key = primary_detector(config.bubbles)
    strategy = detector_strategy(config.bubbles)
    add(primary_key, detector_labels[primary_key], reason=f"主检测器 · {strategy}", runtime_key=primary_key)

    reg = str(config.registration.backend or "auto").lower()
    if reg == "lightglue":
        add("lightglue", "LightGlue", reason="页面配准明确选择 LightGlue")
    elif reg == "loftr":
        add("loftr", "LoFTR", reason="页面配准明确选择 LoFTR")

    # Conditional auxiliaries are installed only if that detector actually
    # runs.  Preparing them before the page would download models this job
    # may never use.
    if strategy == STRATEGY_ALWAYS:
        for key in auxiliary_detectors(config.bubbles):
            if key == primary_key or key not in detector_labels:
                continue
            add(key, detector_labels[key], reason=f"辅助检测器 · {strategy}", runtime_key=key)
    if sam2_refine_enabled(config.bubbles) and strategy != "primary_only":
        add("sam2", detector_labels["sam2"], reason=f"边界精修 · {strategy}", runtime_key="sam2")

    return RuntimePreflightPlan(tuple(rows))


def _configured_model_path(config: PipelineConfig, key: str):
    bubbles = config.bubbles
    if key == "mangalens":
        return getattr(bubbles, "mangalens_model_path", None)
    if key == "ysg_obb":
        return getattr(bubbles, "ysg_obb_model_path", None)
    if key == "rtdetr_v2":
        return getattr(bubbles, "rtdetr_model_path", None)
    if key == "sam2":
        return getattr(bubbles, "sam2_checkpoint", None)
    if key == "koharu_layout":
        return getattr(bubbles, "koharu_layout_model_path", None) or getattr(
            config.ocr, "koharu_layout_model_path", None
        )
    return None


def model_artifact_ready(config: PipelineConfig, requirement: RuntimeRequirement) -> bool:
    """Check cached/local artifact presence without importing heavy runtimes.

    Uses the same discovery as the runtime itself: a complete install at the
    configured path, a Koharu HighRes/1152 variant directory, or the
    preferred/legacy model root all count as ready.  A stale configured path
    no longer masks an existing install.
    """
    key = requirement.key
    if key in {"lightglue", "loftr"}:
        return bool(model_local_paths()[key].is_file())
    if key in {"mangalens", "ysg_obb", "rtdetr_v2", "sam2", "koharu_layout"}:
        return discovered_model_path(key, _configured_model_path(config, key)) is not None
    return True


def model_artifact_diagnostic(config: PipelineConfig, requirement: RuntimeRequirement) -> str:
    """Human-readable explanation of where readiness looked and what is missing."""
    key = requirement.key
    configured = _configured_model_path(config, key)
    if key in {"lightglue", "loftr"}:
        candidates = [model_local_paths()[key]]
    else:
        candidates = model_candidate_paths(key, configured)
    required = DIRECTORY_MODEL_REQUIREMENTS.get(key)
    lines = [f"{requirement.label} 本地就绪检查未通过，已检查以下位置："]
    for path in candidates:
        if required:
            if not path.is_dir():
                lines.append(f"  - {path}（目录不存在）")
            else:
                missing = [name for name in required if not (path / name).is_file()]
                lines.append(f"  - {path}（缺少：{'、'.join(missing) if missing else '无'}）")
        else:
            lines.append(f"  - {path}（{'存在' if path.is_file() else '文件不存在'}）")
    if required:
        lines.append(
            "期望目录需同时包含：" + "、".join(required)
            + "。可将完整模型目录放到上述任一位置，或在设置中把模型路径指向现有完整目录。"
        )
    else:
        lines.append("可将模型文件放到上述任一位置，或在设置中把模型路径指向现有文件。")
    return "\n".join(lines)


def pending_model_requirements(config: PipelineConfig, plan: RuntimePreflightPlan | None = None) -> tuple[RuntimeRequirement, ...]:
    p = plan or plan_runtime_requirements(config)
    return tuple(row for row in p.requirements if not model_artifact_ready(config, row))


__all__ = [
    "RuntimeRequirement", "RuntimePreflightPlan",
    "plan_runtime_requirements", "model_artifact_ready", "model_artifact_diagnostic",
    "pending_model_requirements",
]
