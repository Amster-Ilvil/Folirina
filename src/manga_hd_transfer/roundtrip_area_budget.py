"""Bound transient ROI memory while scaling with currently available RAM."""
from __future__ import annotations

from numbers import Integral
import os
from pathlib import Path
from pathlib import PurePosixPath

BASE_ROI_PIXELS = 8_000_000
MAX_ROI_PIXELS = 32_000_000
ROI_TEMP_BYTES_PER_PIXEL = 128
ROI_MEMORY_FRACTION = 0.25
ROI_MEMORY_RESERVE_BYTES = 512 * 1024 * 1024
PROC_CGROUP_PATH = "/proc/self/cgroup"
PROC_MOUNTINFO_PATH = "/proc/self/mountinfo"


def _read_proc_text(path):
    try:
        return Path(path).read_text(encoding="utf-8", errors="surrogateescape")
    except OSError:
        return ""


def _unescape_mount_path(value):
    return (value.replace("\\040", " ").replace("\\011", "\t")
            .replace("\\012", "\n").replace("\\134", "\\"))


def _mountinfo_fields(value):
    return [field for field in value.split(" ") if field]


def _cgroup_memberships(content):
    result = []
    for line in content.splitlines():
        fields = line.split(":", 2)
        if len(fields) != 3:
            continue
        _, controllers, path = fields
        if not controllers:
            result.append(("v2", path))
        elif "memory" in controllers.split(","):
            result.append(("v1", path))
    return result


def _cgroup_mounts(content):
    result = []
    for line in content.splitlines():
        before, separator, after = line.partition(" - ")
        left, right = _mountinfo_fields(before), _mountinfo_fields(after)
        if not separator or len(left) < 6 or len(right) < 3:
            continue
        filesystem = right[0]
        options = set(",".join([left[5], *right[2:]]).split(","))
        if filesystem == "cgroup2":
            kind = "v2"
        elif filesystem == "cgroup" and "memory" in options:
            kind = "v1"
        else:
            continue
        result.append((kind, _unescape_mount_path(left[4]),
                       _unescape_mount_path(left[3])))
    return result


def _cgroup_directory(mountpoint, mount_root, membership):
    member = PurePosixPath(membership)
    root = PurePosixPath(mount_root)
    try:
        relative = member.relative_to(root)
    except ValueError:
        if member != PurePosixPath("/"):
            return None
        relative = PurePosixPath(".")
    if any(part in {".", ".."} for part in relative.parts):
        return None
    return Path(os.path.abspath(Path(mountpoint).joinpath(*relative.parts)))


def _memory_available_in_hierarchy(directory, mountpoint, kind):
    mount = Path(os.path.abspath(mountpoint))
    current = Path(os.path.abspath(directory))
    if not current.is_relative_to(mount):
        return None
    if kind == "v2":
        limit_name, usage_name = "memory.max", "memory.current"
    else:
        limit_name, usage_name = "memory.limit_in_bytes", "memory.usage_in_bytes"
    available = []
    while True:
        try:
            limit_text = (current / limit_name).read_text(encoding="ascii").strip()
            usage_text = (current / usage_name).read_text(encoding="ascii").strip()
            if limit_text != "max":
                limit, usage = int(limit_text), int(usage_text)
                if 0 < limit < (1 << 60):
                    available.append(max(0, limit - usage))
        except (OSError, ValueError):
            pass
        if current == mount:
            break
        parent = current.parent
        if parent == current or not parent.is_relative_to(mount):
            break
        current = parent
    return min(available) if available else None


def _read_cgroup_root_available():
    pairs = (
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
        ("/sys/fs/cgroup/memory/memory.limit_in_bytes",
         "/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    )
    available = []
    for limit_path, usage_path in pairs:
        try:
            limit_text = Path(limit_path).read_text(encoding="ascii").strip()
            usage_text = Path(usage_path).read_text(encoding="ascii").strip()
            if limit_text != "max":
                limit, usage = int(limit_text), int(usage_text)
                if 0 < limit < (1 << 60):
                    available.append(max(0, limit - usage))
        except (OSError, ValueError):
            continue
    return min(available) if available else None


def _read_cgroup_memory_available(cgroup_text=None, mountinfo_text=None):
    if cgroup_text is None:
        cgroup_text = _read_proc_text(PROC_CGROUP_PATH)
    if mountinfo_text is None:
        mountinfo_text = _read_proc_text(PROC_MOUNTINFO_PATH)
    available = []
    for membership_kind, membership in _cgroup_memberships(cgroup_text):
        for mount_kind, mountpoint, mount_root in _cgroup_mounts(mountinfo_text):
            if membership_kind != mount_kind:
                continue
            directory = _cgroup_directory(mountpoint, mount_root, membership)
            if directory is None:
                continue
            limit = _memory_available_in_hierarchy(directory, mountpoint, mount_kind)
            if limit is not None:
                available.append(limit)
    if available:
        return min(available)
    return _read_cgroup_root_available()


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
