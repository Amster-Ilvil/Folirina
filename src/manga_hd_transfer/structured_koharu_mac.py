"""macOS handoff to Koharu's documented project library."""
from pathlib import Path
import plistlib
import subprocess
import sys
import tomllib
from uuid import uuid4

from PySide6.QtCore import QFile

from .structured_koharu_bridge import KOHARU_VERSION

APP_BUNDLE = Path("/Applications/koharu.app")
PROJECT_LIBRARY = Path.home() / "Library/Application Support/Koharu/projects"
CONFIG_PATH = Path.home() / ".koharu/config.toml"
HOSTED_TRANSLATION_PROVIDERS = {
    "atlas-cloud", "caiyun", "claude", "deepl", "deepseek", "gemini",
    "google-cloud-translation", "grok", "minimax", "openai", "openrouter",
}


def require_hosted_translation(config_path: Path = CONFIG_PATH) -> None:
    """Refuse the handoff if Koharu would select a local translator by default."""
    try:
        with config_path.open("rb") as handle:
            config = tomllib.load(handle)
        reference = config["pipeline"]["translator"]["model"]
    except (FileNotFoundError, KeyError, TypeError, ValueError) as error:
        raise ValueError("请先在 Koharu → 设置 → 流水线中选择托管 API 翻译模型。") from error
    provider, _, model = reference.partition("/") if isinstance(reference, str) else ("", "", "")
    if provider not in HOSTED_TRANSLATION_PROVIDERS or not model.strip():
        raise ValueError("Koharu 交接要求使用托管 API 翻译模型，请先切换翻译器。")


def open_project_copy(project: Path) -> Path:
    """Make a uniquely named working copy, then launch the official app."""
    if sys.platform != "darwin":
        raise ValueError("此入口仅支持 macOS。")
    with (APP_BUNDLE / "Contents/Info.plist").open("rb") as handle:
        version = plistlib.load(handle).get("CFBundleShortVersionString")
    if version != KOHARU_VERSION:
        raise ValueError(f"需要 Koharu {KOHARU_VERSION}，本机应用版本为 {version}。")
    if not PROJECT_LIBRARY.is_dir():
        raise ValueError("未找到 Koharu 项目库，请先启动 Koharu 并创建一个空项目。")
    if project.name not in {"candidate.khr", "batch.khr"} or not project.is_file():
        raise ValueError("请先生成独立 Koharu 候选。")

    require_hosted_translation()
    destination = PROJECT_LIBRARY / f"Folirina-{project.stem}-{uuid4().hex[:10]}.khr"
    file = QFile(str(project))
    if not file.copy(str(destination)):
        raise OSError(f"无法复制到 Koharu 项目库：{file.errorString()}")
    try:
        launched = subprocess.run(
            ["/usr/bin/open", "-a", str(APP_BUNDLE)], capture_output=True, text=True, timeout=10,
        )
    except subprocess.TimeoutExpired as error:
        raise TimeoutError(f"副本已保存为 {destination.name}，等待 Koharu 启动超时。") from error
    if launched.returncode:
        raise OSError(f"副本已保存为 {destination.name}，Koharu 启动失败：{launched.stderr.strip()}")
    return destination
