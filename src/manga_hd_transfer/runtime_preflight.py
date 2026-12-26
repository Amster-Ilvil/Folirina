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
from .detector_policy import configured_runtime_detectors, primary_detector, detector_strategy
from .model_downloads import model_local_paths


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


def required_paddle_profiles(config: PipelineConfig) -> tuple[str, ...]:
    return ()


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
    scheduled_detectors = configured_runtime_detectors(config.bubbles)
    add(primary_key, detector_labels[primary_key], reason=f"主检测器 · {detector_strategy(config.bubbles)}", runtime_key=primary_key)

    reg = str(config.registration.backend or "auto").lower()
    if reg == "lightglue":
        add("lightglue", "LightGlue", reason="页面配准明确选择 LightGlue")
    elif reg == "loftr":
        add("loftr", "LoFTR", reason="页面配准明确选择 LoFTR")

    for key in scheduled_detectors:
        if key == primary_key:
            continue
        role = "边界精修" if key == "sam2" else "辅助检测器"
        add(key, detector_labels[key], reason=f"{role} · {detector_strategy(config.bubbles)}", runtime_key=key)

    return RuntimePreflightPlan(tuple(rows))


def model_artifact_ready(config: PipelineConfig, requirement: RuntimeRequirement) -> bool:
    """Check cached/local artifact presence without importing heavy runtimes."""
    key = requirement.key
    local = model_local_paths()
    if key == "lightglue":
        return bool(local["lightglue"].is_file())
    if key == "loftr":
        return bool(local["loftr"].is_file())
    if key == "mangalens":
        configured = getattr(config.bubbles, "mangalens_model_path", None)
        path = Path(str(configured)).expanduser() if configured else local["mangalens"]
        return path.is_file()
    if key == "ysg_obb":
        from .model_downloads import discovered_model_path
        return discovered_model_path("ysg_obb", getattr(config.bubbles, "ysg_obb_model_path", None)) is not None
    if key == "rtdetr_v2":
        configured = getattr(config.bubbles, "rtdetr_model_path", None)
        path = Path(str(configured)).expanduser() if configured else local["rtdetr_v2"]
        return path.is_dir() and all((path / name).is_file() for name in ("config.json", "preprocessor_config.json", "model.safetensors"))
    if key == "sam2":
        configured = getattr(config.bubbles, "sam2_checkpoint", None)
        path = Path(str(configured)).expanduser() if configured else local["sam2"]
        return path.is_file()
    if key == "koharu_layout":
        configured = getattr(config.bubbles, "koharu_layout_model_path", None) or getattr(config.ocr, "koharu_layout_model_path", None)
        path = Path(str(configured)).expanduser() if configured else local["koharu_layout"]
        return path.is_dir() and all((path / name).is_file() for name in ("inference_config.json", "load_model.py", "model.safetensors"))
    return True


def pending_model_requirements(config: PipelineConfig, plan: RuntimePreflightPlan | None = None) -> tuple[RuntimeRequirement, ...]:
    p = plan or plan_runtime_requirements(config)
    return tuple(row for row in p.requirements if not model_artifact_ready(config, row))


__all__ = [
    "RuntimeRequirement", "RuntimePreflightPlan", "required_paddle_profiles",
    "plan_runtime_requirements", "model_artifact_ready", "pending_model_requirements",
]
