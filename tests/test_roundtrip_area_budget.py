import numpy as np
import pytest
from pathlib import Path

from manga_hd_transfer import roundtrip_area_budget as budget
from manga_hd_transfer import roundtrip_detect_clean as clean
from manga_hd_transfer.roundtrip_detect_clean import free_selection


GIB = 1024 ** 3


def test_roi_budget_scales_with_available_memory_and_stays_bounded():
    assert budget.roi_pixel_budget(0) == budget.BASE_ROI_PIXELS
    assert budget.roi_pixel_budget(8 * GIB) > budget.BASE_ROI_PIXELS
    assert budget.roi_pixel_budget(8 * GIB) <= budget.MAX_ROI_PIXELS
    assert budget.roi_pixel_budget(16 * GIB) == budget.MAX_ROI_PIXELS
    assert budget.within_roi_budget(3000, 3000, available_memory_bytes=8 * GIB)
    assert not budget.within_roi_budget(5000, 5000, available_memory_bytes=8 * GIB)


def test_roi_budget_rejects_invalid_dimensions():
    assert not budget.within_roi_budget(0, 1, available_memory_bytes=16 * GIB)
    assert not budget.within_roi_budget(1, -1, available_memory_bytes=16 * GIB)
    assert not budget.within_roi_budget(True, 1, available_memory_bytes=16 * GIB)
    assert not budget.within_roi_budget(1.5, 2, available_memory_bytes=16 * GIB)


def test_large_manual_selection_is_bounded_to_its_page_region(monkeypatch):
    monkeypatch.setattr(budget, "_available_memory_bytes", lambda: 16 * GIB)
    shape, window, mask = free_selection([40, 40, 3040, 3040], 3200, 3200)

    assert shape == [40, 40, 3040, 3040]
    assert window == (slice(40, 3040), slice(40, 3040))
    assert mask.shape == (3000, 3000)
    assert mask.all()


def test_saved_large_free_repair_remains_loadable_after_memory_drop(monkeypatch):
    shape = [[40, 75], [3040, 1050], [880, 3040]]
    monkeypatch.setattr(budget, "_available_memory_bytes", lambda: 16 * GIB)
    _, window, mask = free_selection(shape, 3200, 3200)
    labels = np.zeros((3200, 3200), np.uint8)
    labels[window][mask] = clean.FREE_LABEL

    monkeypatch.setattr(budget, "_available_memory_bytes", lambda: 0)
    assert not budget.within_roi_budget(3001, 2966)
    with pytest.raises(ValueError):
        free_selection(shape, 3200, 3200)
    validated = np.zeros_like(labels)
    clean._validate_saved_free_selection(shape, labels, validated)

    assert np.array_equal(validated, labels)
    assert not validated[0].any()
    assert not validated[:, 0].any()


def test_cgroup_budget_uses_nested_process_limit_and_ancestors(tmp_path):
    root = tmp_path / "cgroup"
    parent = root / "slice"
    child = parent / "worker"
    child.mkdir(parents=True)
    for directory, limit, current in (
        (root, 16 * GIB, 8 * GIB),
        (parent, 2 * GIB, 7 * GIB // 4),
        (child, 4 * GIB, 3 * GIB),
    ):
        (directory / "memory.max").write_text(str(limit), encoding="ascii")
        (directory / "memory.current").write_text(str(current), encoding="ascii")

    cgroup = "0::/slice/worker\n"
    mountinfo = f"29 23 0:27 / {root} rw,nosuid - cgroup2 cgroup rw\n"
    available = budget._read_cgroup_memory_available(cgroup, mountinfo)

    assert available == GIB // 4
    assert budget.roi_pixel_budget(available) == budget.BASE_ROI_PIXELS
    assert not budget.within_roi_budget(3000, 3000, available_memory_bytes=available)


def test_cgroup_v1_memory_hierarchy_is_supported(tmp_path):
    root = tmp_path / "memory"
    child = root / "docker" / "container"
    child.mkdir(parents=True)
    for directory, limit, current in (
        (root, 8 * GIB, 2 * GIB),
        (root / "docker", 2 * GIB, GIB),
        (child, GIB, 3 * GIB // 4),
    ):
        (directory / "memory.limit_in_bytes").write_text(str(limit), encoding="ascii")
        (directory / "memory.usage_in_bytes").write_text(str(current), encoding="ascii")

    cgroup = "5:cpu,memory:/docker/container\n"
    mountinfo = f"29 23 0:27 / {root} rw,nosuid - cgroup cgroup rw,memory\n"

    assert budget._read_cgroup_memory_available(cgroup, mountinfo) == GIB // 4


def test_unicode_cgroup_mount_path_does_not_break_roi_budget(monkeypatch, tmp_path):
    root = tmp_path / "cgroup-用户"
    child = root / "slice" / "worker"
    child.mkdir(parents=True)
    (child / "memory.max").write_text(str(GIB), encoding="ascii")
    (child / "memory.current").write_text(str(GIB // 2), encoding="ascii")
    cgroup_file = tmp_path / "self.cgroup"
    cgroup_file.write_text("0::/slice/worker\n", encoding="utf-8")
    mountinfo_file = tmp_path / "self.mountinfo"
    mountinfo_file.write_text(
        f"29 23 0:27 / {root} rw,nosuid - cgroup2 cgroup rw\n", encoding="utf-8")
    monkeypatch.setattr(budget, "PROC_CGROUP_PATH", cgroup_file)
    monkeypatch.setattr(budget, "PROC_MOUNTINFO_PATH", mountinfo_file)

    assert budget._read_cgroup_memory_available() == GIB // 2


def test_ideographic_space_in_cgroup_mount_path_preserves_container_limit(monkeypatch, tmp_path):
    root = tmp_path / "cgroup-用户　目录"
    child = root / "slice" / "worker"
    child.mkdir(parents=True)
    (child / "memory.max").write_text(str(GIB), encoding="ascii")
    (child / "memory.current").write_text(str(GIB // 2), encoding="ascii")
    monkeypatch.setattr(budget, "_read_cgroup_root_available", lambda: None)

    available = budget._read_cgroup_memory_available(
        "0::/slice/worker\n",
        f"29 23 0:27 / {root} rw,nosuid - cgroup2 cgroup rw\n")

    assert available == GIB // 2
