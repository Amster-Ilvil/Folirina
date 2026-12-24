import json

import numpy as np

from manga_hd_transfer.roundtrip_free_layers import compose
from manga_hd_transfer.roundtrip_translation_brush import (
    add,
    capture_result_poses,
    empty,
    raise_result_layers,
    validate,
)


def test_saved_result_brush_stays_on_canvas_and_suppresses_moved_ink():
    registered = dict(aligned_sha256="a" * 64, return_sha256="b" * 64)
    plate = np.full((8, 10, 3), 40, np.uint8)
    alpha = np.ones((2, 2), np.float32)
    rgb = np.zeros((2, 2, 3), np.uint8)
    rgb[..., 0] = 200
    layers = {"glyph": ([2, 2, 4, 4], alpha, rgb, (3, 3))}
    original_entry = dict(id="glyph", paste_offset=[0, 0], paste_scale=100)

    brush = add(empty(registered, 10, 8), registered, 10, 8, "solid",
                [(2, 2)], 1, [255, 255, 255], white_is_erase=False)
    capture_result_poses(brush, layers, [original_entry])
    moved_entry = dict(id="glyph", paste_offset=[3, 0], paste_scale=100)
    raise_result_layers(brush, ["glyph"])
    saved_brush = validate(json.loads(json.dumps(brush)), registered, 10, 8)

    result, _ = compose(plate, layers, [moved_entry], result_brush=saved_brush)

    np.testing.assert_array_equal(result[2, 2], [255, 255, 255])
    np.testing.assert_array_equal(result[2, 5], [40, 40, 40])
    np.testing.assert_array_equal(result[2, 6], [200, 0, 0])
    np.testing.assert_array_equal(result[3, 5], [200, 0, 0])
