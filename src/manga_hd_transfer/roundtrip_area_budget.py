"""Bound transient ROI memory while scaling with currently available RAM."""
from __future__ import annotations

from numbers import Integral
from pathlib import Path

BASE_ROI_PIXELS = 8_000_000
MAX_ROI_PIXELS = 32_000_000
ROI_TEMP_BYTES_PER_PIXEL = 128
ROI_MEMORY_FRACTION = 0.25
ROI_MEMORY_RESERVE_BYTES = 512 * 1024 * 1024


def _read_cgroup_memory_available():
    pairs = (
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
        ("/sys/fs/cgroup/memory/memory.limit_in_bytes",
         "/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    )
    available = []
    for limit_path, current_path in pairs:
        try:
            limit_text = Path(limit_path).read_text(encoding="ascii").strip()
            current_text = Path(current_path).read_text(encoding="ascii").strip()
            if limit_text == "max":
                continue
            limit, current = int(limit_text), int(current_text)
        except (OSError, ValueError):
            continue
        if 0 < limit < (1 << 60):
            available.append(max(0, limit - current))
    return min(available) if available else None


def _available_memory_bytes():
    try:
        import psutil
        available = int(psutil.virtual_memory().available)
    except Exception:
        return 0
    container_available = _read_cgroup_memory_available()
    if container_available is not None:
        available = min(available, container_available)
    return max(0, available)


def roi_pixel_budget(available_memory_bytes=None):
    """Return a conservative per-operation pixel cap for this machine.

    Keep the historical allowance on memory-constrained hosts and use at most
    one quarter of free memory for estimated ROI temporaries on larger hosts.
    A hard ceiling keeps unusually large host-RAM reports from unbounding work.
    """
    if available_memory_bytes is None:
        available_memory_bytes = _available_memory_bytes()
    try:
        available = max(0, int(available_memory_bytes))
    except (TypeError, ValueError, OverflowError):
        available = 0
    memory_pixels = int(max(0, available - ROI_MEMORY_RESERVE_BYTES)
                        * ROI_MEMORY_FRACTION // ROI_TEMP_BYTES_PER_PIXEL)
    return min(MAX_ROI_PIXELS, max(BASE_ROI_PIXELS, memory_pixels))


def within_roi_budget(width, height, *, available_memory_bytes=None):
    if (isinstance(width, bool) or isinstance(height, bool)
            or not isinstance(width, Integral) or not isinstance(height, Integral)
            or width <= 0 or height <= 0):
        return False
    pixels = int(width) * int(height)
    return pixels <= roi_pixel_budget(available_memory_bytes)


def budget_error_message(scope="选区"):
    return f"{scope}超过当前设备的安全内存预算，请缩小范围或分段处理。"
