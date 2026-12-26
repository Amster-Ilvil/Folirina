import unittest, tempfile
from pathlib import Path
import numpy as np
from unittest.mock import patch
from manga_hd_transfer.mr_compat_direct import render, model_session
from manga_hd_transfer.mr_compat_compose import compose
from manga_hd_transfer.config import PipelineConfig
from manga_hd_transfer.mode_contracts import clear_stale_mode_outputs


class MRTests(unittest.TestCase):
    def test_default_off(self):
        self.assertFalse(PipelineConfig().direct_patch.mr_compat_direct)

    def test_no_model_no_secret_fallback(self):
        with self.assertRaisesRegex(ValueError, '本机已安装的 Koharu'):
            model_session('missing.onnx')

    def test_binary_pixel_owner(self):
        a = np.full((96, 96, 3), 255, np.uint8)
        b = a.copy()
        a[30:42, 30:35] = 0
        b[30:42, 40:45] = 0
        ra = np.zeros(a.shape[:2], bool); ra[25:46, 27:38] = True
        rb = np.zeros_like(ra); rb[25:46, 38:48] = True
        with patch('manga_hd_transfer.mr_compat_direct.detect', side_effect=[[[ra], [], [], []], [[rb], [], [], []]]):
            out, mask, _, audit = render(a, b, 'not_used', session=object())
        self.assertTrue(mask.any())
        self.assertTrue(np.array_equal(out[mask == 0], a[mask == 0]))
        self.assertTrue(np.array_equal(out[mask > 0], b[mask > 0]))
        self.assertEqual(audit['outside_mask_changed'], 0)
        self.assertTrue(audit['full_replace'])
        self.assertFalse(audit['roma_used'])

    def test_plain_paper_room_covers_changed_bubble(self):
        base = np.full((120, 120, 3), 255, np.uint8)
        top = base.copy()
        room = np.zeros((120, 120), bool)
        room[20:100, 20:100] = True
        base[40:70, 40:48] = 0
        top[40:70, 62:70] = 0
        glyph_a = np.zeros((120, 120), bool); glyph_a[40:70, 40:48] = True
        glyph_b = np.zeros((120, 120), bool); glyph_b[40:70, 62:70] = True
        mask, text = compose(base, top, [[glyph_a], [], [room], []], [[glyph_b], [], [room], []], np.zeros((120, 120), np.uint8))
        self.assertTrue(mask[50, 50] == 255)
        self.assertTrue(text.any())
        self.assertTrue(np.all(mask[0:10, 0:10] == 0))

    def test_shared_lineart_outside_cover_stays_protected(self):
        base = np.full((80, 80, 3), 240, np.uint8)
        top = base.copy()
        base[10:70, 12] = 0
        top[10:70, 12] = 0
        base[30:40, 30:36] = 0
        top[30:40, 44:50] = 0
        ga = np.zeros((80, 80), bool); ga[30:40, 30:36] = True
        gb = np.zeros((80, 80), bool); gb[30:40, 44:50] = True
        mask, _ = compose(base, top, [[ga], [], [], []], [[gb], [], [], []], np.zeros((80, 80), np.uint8))
        self.assertEqual(int(mask[20, 12]), 0)

    def test_cleanup_artifacts(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            for x in ('mr_binary_mask.png', 'mr_compat_direct.json', 'smart_direct_scope.png'):
                (p / x).write_bytes(b'generated')
            (p / 'original.png').write_bytes(b'keep')
            clear_stale_mode_outputs(p, strict=True)
            self.assertEqual([x.name for x in p.iterdir()], ['original.png'])


if __name__ == '__main__':
    unittest.main()
