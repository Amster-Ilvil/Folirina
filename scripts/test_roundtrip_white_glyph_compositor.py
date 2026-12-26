"""Run with PYTHONPATH=src python scripts/test_roundtrip_white_glyph_compositor.py."""
from pathlib import Path
import unittest

import cv2 as cv
import numpy as np

from benchmark_white_glyphs import corpus, guided_panel_corpus, N
from manga_hd_transfer.roundtrip_full_sheet import prepare


class RasterGlyphCompositor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path('/usr/share/fonts/opentype/noto')
        if not (root / 'NotoSansCJK-Bold.ttc').exists():
            raise unittest.SkipTest('system Noto CJK required')
        cls.examples = {e.name: e for e in (*corpus(root), *guided_panel_corpus(root))}
        y, x = np.indices((N, N))
        cls.base = np.stack((40 + x%17, 84 + y%21, 92 + (x+y)%28), axis=2).astype(np.uint8)

    @staticmethod
    def placed_region(example):
        ys, xs = np.where(np.any(example.donor<200, axis=2))
        return {'id': 'glyph', 'bbox_xyxy': [int(xs.min())-2, int(ys.min())-2,
                                            int(xs.max())+3, int(ys.max())+3],
                'export_kind': 'tight_sfx'}

    def generated(self, name, review=None):
        ex = self.examples[name]
        regions = list(ex.regions) or [self.placed_region(ex)]
        result = prepare(self.base, ex.donor, regions, [] if review is None else [review],
                         source=self.base)
        rgb, alpha = result['direct_rgb'], result['direct_alpha']
        white = (alpha >= .98) & (rgb.min(axis=2) >= 245)
        black = (alpha >= .95) & (rgb.max(axis=2) <= 30)
        return ex, white, black, alpha

    def test_opaque_fill_and_hollow_override_preserve_black_lettering(self):
        for name in ('Sans/Bold/叮/64-px', 'Serif/Bold/咚/64-px',
                     'Sans/Bold/扭/64-px', 'Sans/Bold/叮咚/touching',
                     'Sans/Bold/!/38-px-JPEG'):
            with self.subTest(name=name):
                ex, auto_white, auto_black, auto_alpha = self.generated(name)
                self.assertGreater(np.mean(auto_white[ex.face]), .88)
                self.assertGreater(np.mean(auto_black[ex.ink]), .9)
                self.assertFalse(np.any(auto_alpha[:16]))
                self.assertFalse(np.any(auto_alpha[:, :16]))
                _, hollow_white, hollow_black, hollow_alpha = self.generated(
                    name, {'id': 'glyph', 'ink_fill': 'hollow', 'ink_hollow_lock': True,
                           'white_outline_px': 0})
                self.assertFalse(hollow_white.any())
                self.assertGreater(np.mean(hollow_alpha[ex.face]<.1), .95)
                self.assertGreater(np.mean(hollow_black[ex.ink]), .88)

    def test_known_paper_is_not_filled_and_does_not_block_positive_letter(self):
        for shape in ('ellipse', 'rectangle', 'small'):
            for text, stroke in (('中', 0), ('叮', 2)):
                with self.subTest(shape=shape, text=text):
                    ex, white, _, alpha = self.generated(f'guide/{shape}/{text}/{stroke}')
                    # Top interior, well inside the fixture paper, outside all
                    # independently drawn letter glyphs.
                    paper = np.s_[166:185, 154:157] if shape == 'small' else np.s_[125:129, 164:188]
                    self.assertFalse(np.any(alpha[paper] >= .10))
                    if stroke:
                        self.assertGreater(np.mean(white[ex.face]), .90)
                    else:
                        self.assertFalse(white.any())

    def test_open_black_ink_has_a_controllable_white_rim(self):
        name = 'negative/solid-bold/口'
        ex, outline, black, _ = self.generated(name)
        self.assertGreater(outline.sum(), 0)
        self.assertFalse(np.any(black & outline))
        self.assertGreater(np.mean(black[ex.ink]), .99)
        # Rim reaches inner as well as outer boundaries. It does not fill the
        # whole center counter of this solid glyph.
        contours, _ = cv.findContours(ex.ink.astype(np.uint8), cv.RETR_EXTERNAL,
                                     cv.CHAIN_APPROX_SIMPLE)
        body = cv.drawContours(np.zeros_like(ex.ink, np.uint8), contours, -1, 1, cv.FILLED) > 0
        self.assertTrue(np.any(outline & body & ~ex.ink))
        self.assertTrue(np.any(outline & ~body))
        self.assertFalse(outline[N//2, N//2])
        _, disabled, original_black, _ = self.generated(name, {'id': 'glyph', 'white_outline_px': 0})
        self.assertFalse(disabled.any())
        self.assertGreater(np.mean(original_black[ex.ink]), .99)


if __name__ == '__main__':
    unittest.main()
