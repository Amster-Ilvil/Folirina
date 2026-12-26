"""Exactness checks for the non-allocating page-render scan paths."""
import unittest
import numpy as np
from manga_hd_transfer.roundtrip_full_sheet import _window_of, white_matte


class FullSheetFastPathTest(unittest.TestCase):
    def test_half_open_bounds_match_coordinate_scan(self):
        rng = np.random.default_rng(12)
        source = rng.random((127, 149)) > .93
        edge = np.zeros((24, 29), bool)
        edge[-1, -1] = True
        for mask in (np.zeros_like(source), source, source[::2, 1::3],
                     source[::-1, ::-1], np.ones_like(source), edge, edge[:, ::-1]):
            for pad in (0, 1, 12):
                with self.subTest(shape=mask.shape,pad=pad):
                    ys, xs = np.nonzero(mask)
                    expected = None if not len(xs) else (
                        max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad),
                        min(mask.shape[1], int(xs.max() + 1) + pad),
                        min(mask.shape[0], int(ys.max() + 1) + pad))
                    self.assertEqual(_window_of(mask,pad), expected)

    def test_rgb_white_unmatte_matches_reduction_math(self):
        rng = np.random.default_rng(13)
        donor = rng.integers(0, 256, (110, 113, 3), dtype=np.uint8)
        donor[10:20,10:20] = 255
        donor[30:40,30:40] = (0,127,255)
        for rgb in (donor, donor[:, ::-1], donor[::2, ::2]):
            floor = rgb.min(axis=2)
            ink = 255 - floor
            hit = ink > 0
            reference = np.zeros_like(rgb)
            reference[hit] = np.rint(
                (rgb[hit].astype(np.float32) - floor[hit, None]) * 255. /
                ink[hit, None]).astype(np.uint8)
            color, alpha = white_matte(rgb)
            self.assertTrue(np.array_equal(reference, color))
            self.assertTrue(np.array_equal(ink.astype(np.float32)/255., alpha))


if __name__ == '__main__':
    unittest.main()
