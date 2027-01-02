from __future__ import annotations

"""Lazy local runner wiring for the optional LaMa Manga checkpoint."""

from dataclasses import dataclass
from pathlib import Path
import shlex
import os
import sys
import tempfile

import numpy as np

from .external_command import run_external_command
from .io_utils import read_image, write_image
from .storage_paths import model_home
from .inpaint_preservation import binary_text_mask, commit_mask_only, preclear_flat_components


@dataclass(frozen=True, slots=True)
class LamaMangaRunnerStatus:
    ready: bool
    model_path: Path
    python_path: Path
    runner_path: Path
    detail: str


def runner_path() -> Path:
    frozen_root = getattr(sys, "_MEIPASS", None)
    if frozen_root:
        root = Path(frozen_root)
        candidates = (
            root / "runners" / "lama_manga_runner.py",
            root.parent / "Resources" / "runners" / "lama_manga_runner.py",
            root / ".." / "Resources" / "runners" / "lama_manga_runner.py",
        )
        for bundled in candidates:
            if bundled.is_file():
                return bundled.resolve()
    legacy = Path(__file__).resolve().parents[2] / "scripts" / "lama_manga_runner.py"
    if legacy.is_file():
        return legacy
    return Path(__file__).resolve().with_name("lama_manga_runner.py")


def _ancestor_candidates(*relative):
    # Installed/dev layouts keep models and venvs beside the source tree
    # (e.g. <project>/models/inpainting, <project>/.venv) rather than in
    # the per-user model home.  Walk a few ancestors of this file and of
    # the working directory so those installs work without env vars.
    seen=set()
    for root in (Path(__file__).resolve(), Path.cwd()):
        for parent in list(root.parents)[:6]:
            for rel in relative:
                candidate=parent/rel
                if candidate not in seen:
                    seen.add(candidate)
                    yield candidate


def runtime_python_path() -> Path:
    # Use the shared isolated Torch environment; never import Torch in the GUI
    # interpreter (which may be Python 3.14 or a deliberately light venv).
    from .deep_registration_runtime import venv_python
    override = os.environ.get("FOLIRINA_LAMA_PYTHON", "").strip()
    if override:
        return Path(override).expanduser()
    shared=venv_python()
    if shared.is_file():
        return shared
    for candidate in _ancestor_candidates(Path(".venv/bin/python"),Path(".venv/Scripts/python.exe")):
        if candidate.is_file():
            return candidate
    import importlib.util
    if importlib.util.find_spec("torch") is not None:
        return Path(sys.executable)
    return shared


def status(model_path: str | Path | None = None) -> LamaMangaRunnerStatus:
    home = model_home() / "inpainting"
    explicit = model_path or os.environ.get("FOLIRINA_LAMA_WEIGHTS", "").strip()
    if explicit:
        weights = Path(explicit).expanduser()
    else:
        candidates=[home / "anime-manga-big-lama.pt", home / "lama-manga.safetensors"]
        candidates+=list(_ancestor_candidates(
            Path("models/inpainting/anime-manga-big-lama.pt"),
            Path("models/inpainting/lama-manga.safetensors")))
        weights=next((c for c in candidates if c.is_file()), home / "lama-manga.safetensors")
    python = runtime_python_path()
    runner = runner_path()
    missing = []
    if not weights.is_file():
        missing.append(f"weight missing: {weights}")
    if not python.is_file():
        missing.append(f"isolated Torch Python missing: {python}")
    if not runner.is_file():
        missing.append(f"runner missing: {runner}")
    return LamaMangaRunnerStatus(
        ready=not missing,
        model_path=weights,
        python_path=python,
        runner_path=runner,
        detail="; ".join(missing) if missing else "LaMa Manga weight and isolated runner are ready.",
    )


def command_template(model_path: str | Path | None = None) -> str | None:
    current = status(model_path)
    if not current.ready:
        return None
    return " ".join((
        shlex.quote(str(current.python_path)),
        shlex.quote(str(current.runner_path)),
        "--input {input} --mask {mask} --output {output} --weights {model} --device auto",
    ))


def inpaint_koharu_text(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    model_path: str | Path | None = None,
    force_model: bool = False,
    crop_margin: int | None = None,
) -> tuple[np.ndarray, dict]:
    """Run the configured LaMa Manga sidecar for one protected text mask."""
    mask = binary_text_mask(image, mask)
    if not np.any(mask):
        return image.copy(), {'clear_pixels':0, 'outside_mask_changed_pixels':0}
    original = image
    if force_model:
        pending, flat = mask, {"flat_components": 0, "flat_pixels": 0, "remaining_inpaint_pixels": int(np.count_nonzero(mask))}
    else:
        image, pending, flat = preclear_flat_components(image, mask)
    if not np.any(pending):
        return image, {**flat, 'backend':'verified-local-flat', 'outside_mask_changed_pixels':0}
    current = status(model_path)
    if not current.ready:
        from .model_use import ensure_lama_for_use
        ensure_lama_for_use(model_path)
        current = status(model_path)
    if not current.ready:
        hint = "请先在模型管理中下载 LaMa Manga。" if not current.model_path.is_file() else "请先安装本机隔离的 Torch 运行环境。"
        raise RuntimeError(f"LaMa Manga 尚未就绪，{hint}（{current.detail}）")
    command = command_template() if model_path is None else " ".join((
        shlex.quote(str(current.python_path)),
        shlex.quote(str(current.runner_path)),
        "--input {input} --mask {mask} --output {output} --weights {model} --device auto",
    ))
    if not command:
        raise RuntimeError("LaMa Manga runner is unavailable")

    if crop_margin is not None:
        if type(crop_margin) is not int or not 0<=crop_margin<=256:
            raise ValueError("Invalid LaMa context margin")
        command+=f" --crop-margin {crop_margin}"
    with tempfile.TemporaryDirectory(prefix="folirina-lama-manga-") as temp_dir:
        root = Path(temp_dir)
        input_path = root / "input.png"
        mask_path = root / "mask.png"
        output_path = root / "output.png"
        write_image(input_path, image)
        write_image(mask_path, pending)
        # Share the small Linux CPU memory lease with Koharu. Two isolated
        # workers can otherwise exceed the cloud container even if each fits.
        from .vision_runtime import _koharu_memory_lease
        with _koharu_memory_lease("auto"):
            proc = run_external_command(
                command,
                {"input": input_path, "mask": mask_path, "output": output_path, "model": current.model_path},
                timeout=600,
                allow_shell=False,
            )
        if proc.returncode != 0 or not output_path.is_file():
            raise RuntimeError(f"LaMa Manga runner failed ({proc.returncode}): {proc.stderr[-1600:]}")
        result = read_image(output_path)
        if result.shape != image.shape:
            raise RuntimeError(f"LaMa Manga output shape mismatch: {result.shape} vs {image.shape}")
        result = commit_mask_only(image, result, pending)
        result = commit_mask_only(original, result, mask)
        return result, {
            **flat,
            'outside_mask_changed_pixels':0,
            "stdout": proc.stdout[-1000:],
            "command_exit": proc.returncode,
            "shell": proc.shell,
            "model_path": str(current.model_path),
            "backend": "lama-manga",
            "real_inference": "real_inference=True" in proc.stdout,
        }


__all__ = ["LamaMangaRunnerStatus", "command_template", "inpaint_koharu_text", "runner_path", "runtime_python_path", "status"]
