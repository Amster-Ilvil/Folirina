from manga_hd_transfer import roundtrip_area_budget as budget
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
