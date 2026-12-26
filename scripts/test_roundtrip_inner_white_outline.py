"""Round-trip aperture stroke regressions without proprietary image inputs."""
import unittest

import cv2 as cv
import numpy as np

from manga_hd_transfer.roundtrip_full_sheet import prepare
from manga_hd_transfer.roundtrip_lettering_defaults import automatic_white_outline


class InnerWhiteOutlineTest(unittest.TestCase):
    @staticmethod
    def _stroke(width, color=(0, 0, 0)):
        owned = np.zeros((width * 4 + 7, width * 6 + 7), dtype=bool)
        owned[3:3 + width, 3:-3] = True
        rgb = np.full((*owned.shape, 3), 255, dtype=np.uint8)
        rgb[owned] = color
        return rgb, owned.astype(np.float32), owned

    def test_automatic_rim_follows_ink_thickness_and_has_safe_limits(self):
        open_text = dict(export_kind='tight_sfx')
        actual = [automatic_white_outline(open_text, *self._stroke(w), {})
                  for w in (2, 4, 6, 10, 12, 16, 20, 32, 64)]
        self.assertEqual(actual, [1, 1, 2, 3, 4, 5, 7, 10, 10])

    def test_only_eligible_open_black_lettering_gets_automatic_white(self):
        stroke = self._stroke(12)
        tight = dict(export_kind='tight_text')
        for box_kind in ('koharu_bubble', 'caption', 'paper', None):
            self.assertEqual(automatic_white_outline(dict(export_kind=box_kind), *stroke, {}), 0)
        self.assertEqual(automatic_white_outline(dict(tight, export_outline=[[0, 0], [4, 0],
                                                                           [4, 4], [0, 4]]),
                                                 *stroke, {}), 0)
        self.assertEqual(automatic_white_outline(tight, *stroke, dict(sides='outer')), 0)
        self.assertEqual(automatic_white_outline(tight, *stroke, dict(outline='#CF4B69')), 0)
        self.assertEqual(automatic_white_outline(tight, *stroke, dict(face='#FFFF00')), 0)
        self.assertEqual(automatic_white_outline(tight, *self._stroke(12, (110, 0, 110)), {}), 0)
        self.assertEqual(automatic_white_outline(tight, *self._stroke(12, (110, 0, 110)),
                                                 dict(face='#000000')), 4)

    def test_explicit_radius_overrides_automatic_radius(self):
        page = np.full((150, 180, 3), 50, dtype=np.uint8)
        donor = np.full_like(page, 255)
        donor[44:60, 40:130] = 0
        region = dict(id='glyph', bbox_xyxy=[39, 43, 131, 61], export_kind='tight_text')
        widths = [None, 0, 2, 8]
        top_edges = []
        for width in widths:
            edit = dict(id='glyph')
            if width is not None:
                edit['white_outline_px'] = width
            output = prepare(page, donor, [region], [edit])
            top_edges.append(int(np.where(output['direct_alpha'][:, 65] >= .5)[0].min()))
        self.assertEqual(top_edges, [39, 44, 42, 36])

    def test_open_black_glyph_outlines_jpeg_matte_interior_without_capping_it(self):
        page = np.full((110, 140, 3), 50, dtype=np.uint8)
        # Model a heavy black glyph with two slim, enclosed counters. A faint
        # neutral JPEG matte covers the entire sheet, including the counters.
        donor = np.full_like(page, 250)
        cv.rectangle(donor, (30, 30), (70, 80), (0, 0, 0), -1)
        cv.rectangle(donor, (39, 40), (59, 49), (250, 250, 250), -1)
        cv.rectangle(donor, (39, 55), (59, 64), (250, 250, 250), -1)
        cv.rectangle(donor, (94, 30), (125, 80), (0, 0, 0), -1)
        regions = [
            dict(id='glyph', bbox_xyxy=[26, 26, 73, 83], export_kind='tight_sfx'),
            dict(id='neighbor', bbox_xyxy=[92, 28, 127, 82],
                 export_kind='koharu_bubble', export_outline=[[92, 28], [127, 28], [127, 82], [92, 82]]),
        ]
        normal = prepare(page, donor, regions, [dict(id='glyph', ink_fill='hollow')])
        disabled = prepare(page, donor, regions, [dict(id='glyph', ink_fill='hollow', white_outline_px=0)])
        outer_only = prepare(page, donor, regions, [dict(id='glyph', ink_fill='hollow', white_outline_px=3,
                                                          ink_palette=dict(sides='outer'))])
        self.assertEqual(normal['direct_alpha'][40, 46], 1)
        self.assertTrue(np.all(normal['direct_rgb'][40, 46] >= 250))
        self.assertLess(disabled['direct_alpha'][40, 46], .03)
        self.assertLess(outer_only['direct_alpha'][40, 46], .03)
        self.assertLess(normal['direct_alpha'][44, 47], .03)
        self.assertTrue(np.all(normal['direct_rgb'][52, 47] == 0))
        self.assertEqual(normal['direct_alpha'][52, 47], 1)
        self.assertEqual(normal['direct_alpha'][29, 47], 1)
        for key in ('alpha','rgb'):
            np.testing.assert_array_equal(normal['styled_ink_layers']['neighbor'][key],
                                          disabled['styled_ink_layers']['neighbor'][key])


if __name__ == '__main__':
    unittest.main()
