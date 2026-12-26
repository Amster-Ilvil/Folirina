import unittest, tempfile
from pathlib import Path
import numpy as np
from unittest.mock import patch
from manga_hd_transfer.mr_compat_direct import render, model_session, inference_providers
from manga_hd_transfer.mr_compat_compose import changed_lettering_prior, compose
from manga_hd_transfer.mr_compat_lettering import backgrounds_conflict, complete_matching_lettering, recover_open_plate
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

    def test_painted_white_plate_does_not_cover_dark_art(self):
        base = np.full((160, 160, 3), 18, np.uint8)
        donor = base.copy()
        base[36:78, 28:46] = 245
        donor[20:148, 8:110] = 250
        donor[58:104, 52:66] = 16
        raw = np.zeros((160, 160), bool); raw[32:82, 24:50] = True
        translated = np.zeros((160, 160), bool); translated[54:108, 48:70] = True
        with patch('manga_hd_transfer.mr_compat_direct.detect', side_effect=[[[raw], [], [], []], [[translated], [], [], []]]):
            out, mask, _, audit = render(base, donor, 'not_used', session=object())
        self.assertGreaterEqual(audit['background_conflict_repairs'], 1)
        self.assertLess(int(out[40:70, 30:44].mean()), 80)
        self.assertLess(int(out[70:110, 24:46].mean()), 90)
        self.assertLess(int(out[70:96, 54:64].mean()), 80)
        self.assertTrue(np.array_equal(out[mask == 0], base[mask == 0]))
        self.assertGreater(int(mask.sum()), 0)

    def test_partial_open_plate_replaces_the_whole_outlined_backing(self):
        base = np.full((180, 180, 3), 70, np.uint8)
        donor = base.copy()
        base[36:150, 48:132] = 18
        base[44:142, 56:124] = 250
        base[70:116, 78:96] = 12
        donor[36:150, 48:132] = 18
        donor[44:142, 56:124] = 250
        donor[62:124, 96:112] = 12
        # Detector seed covers only the middle of each glyph, not the plate or outline.
        raw = np.zeros((180, 180), bool); raw[78:104, 82:92] = True
        translated = np.zeros((180, 180), bool); translated[74:108, 100:110] = True
        with patch('manga_hd_transfer.mr_compat_direct.detect', side_effect=[[[raw], [], [], []], [[translated], [], [], []]]):
            out, mask, _, audit = render(base, donor, 'not_used', session=object())
        self.assertGreaterEqual(audit['open_plate_recoveries'], 1)
        self.assertTrue(np.array_equal(out[50:136, 62:118], donor[50:136, 62:118]))
        self.assertTrue(np.array_equal(out[mask == 0], base[mask == 0]))
        self.assertGreater(int(out[78:104, 82:92].mean()), 220)
        self.assertLess(int(out[70:110, 98:110].mean()), 40)
        self.assertGreater(int(out[70:90, 64:74].mean()), 220)

    def test_truncated_bubble_still_replaces_spike_tips_and_hat(self):
        base = np.full((220, 180, 3), 86, np.uint8)
        donor = base.copy()
        # Open plate with a hat above and spike tips below. The bubble mask covers
        # only the middle, the way a truncated Koharu bubble does.
        base[48:78, 58:122] = 12
        base[78:168, 52:128] = 248
        base[168:196, 70:86] = 248
        base[168:190, 100:114] = 248
        base[70:150, 78:92] = 10
        donor[46:80, 54:126] = 12
        donor[80:172, 50:130] = 248
        donor[172:204, 64:82] = 248
        donor[172:198, 104:120] = 248
        donor[96:158, 100:116] = 10
        bubble = np.zeros((220, 180), bool)
        # The mask follows the plate body and its outline, but stops before the
        # spike tips and the hat, matching the truncated Koharu bubble.
        bubble[78:168, 52:128] = True
        glyph_a = np.zeros((220, 180), bool)
        glyph_a[78:142, 80:90] = True
        glyph_b = np.zeros((220, 180), bool)
        glyph_b[100:150, 102:114] = True
        prior = changed_lettering_prior(base, donor, [[glyph_a], [], [bubble], []], [[glyph_b], [], [], []])
        mask, _ = compose(base, donor, [[glyph_a], [], [bubble], []], [[glyph_b], [], [], []], prior)
        self.assertEqual(int(mask[190, 76]), 255)
        self.assertEqual(int(mask[196, 110]), 255)
        self.assertEqual(int(mask[52, 90]), 255)
        self.assertEqual(int(mask[20, 20]), 0)
        pasted = base.copy()
        pasted[mask > 0] = donor[mask > 0]
        self.assertTrue(np.array_equal(pasted[186:200, 68:84], donor[186:200, 68:84]))

    def test_stroke_prior_recovers_a_tail_outside_the_detector_box(self):
        base = np.full((140, 140, 3), 235, np.uint8)
        top = base.copy()
        base[30:110, 40:52] = 10
        top[30:110, 78:90] = 10
        # Detector covers only the middle of each stroke. The tails sit outside the box.
        raw = np.zeros((140, 140), bool); raw[58:78, 40:52] = True
        translated = np.zeros((140, 140), bool); translated[58:78, 78:90] = True
        prior = changed_lettering_prior(base, top, [[raw], [], [], []], [[translated], [], [], []])
        self.assertTrue(prior[36, 46])
        self.assertTrue(prior[104, 84])
        mask, _ = compose(base, top, [[raw], [], [], []], [[translated], [], [], []], prior)
        self.assertEqual(int(mask[36, 46]), 255)
        self.assertEqual(int(mask[104, 84]), 255)
        self.assertEqual(int(mask[10, 10]), 0)

    def test_hatched_white_paint_still_conflicts_with_dark_art(self):
        base = np.full((96, 96), 70, np.uint8)
        donor = base.copy()
        donor[4:92, 4:92] = 230
        donor[4:92:3, 4:92] = 190
        base_mask = np.zeros((96, 96), bool); base_mask[30:66, 28:40] = True
        donor_mask = np.zeros((96, 96), bool); donor_mask[30:66, 52:64] = True
        self.assertTrue(backgrounds_conflict(base, donor, base_mask, donor_mask))

    def test_open_plate_recovery_stops_at_the_outline(self):
        gray = np.full((180, 180), 78, np.uint8)
        gray[40:140, 50:130] = 16
        gray[48:132, 58:122] = 248
        gray[132:158, 78:92] = 248
        seed = np.zeros((180, 180), bool); seed[80:110, 84:96] = True
        body = recover_open_plate(gray, seed)
        self.assertIsNotNone(body)
        self.assertTrue(body[150, 84])
        self.assertFalse(body[20, 20])
        self.assertLess(int(body.sum()), 12000)

    def test_matching_background_recovers_outlined_stroke_tails(self):
        base = np.full((160, 180, 3), 96, np.uint8)
        donor = base.copy()
        # Source effect is light with a dark outline. The translation is dark with a light outline.
        base[28:132, 36:58] = 18
        base[36:124, 42:52] = 236
        donor[28:132, 108:132] = 236
        donor[36:124, 114:126] = 16
        # Detector covers the middle of each stroke. The tails sit just outside the box.
        raw = np.zeros((160, 180), bool); raw[64:96, 42:52] = True
        translated = np.zeros((160, 180), bool); translated[64:96, 114:126] = True
        cover, audit = complete_matching_lettering(base, donor, [[raw], [], [], []], [[translated], [], [], []], np.zeros((160, 180), bool))
        self.assertGreaterEqual(audit['matching_lettering_recoveries'], 1)
        self.assertTrue(cover[48, 47])
        self.assertTrue(cover[48, 120])
        self.assertFalse(cover[10, 10])
        with patch('manga_hd_transfer.mr_compat_direct.detect', side_effect=[[[raw], [], [], []], [[translated], [], [], []]]):
            out, mask, _, render_audit = render(base, donor, 'not_used', session=object())
        self.assertEqual(render_audit['background_conflict_repairs'], 0)
        self.assertLess(int(out[46:56, 116:124].mean()), 40)
        self.assertLess(int(out[46:56, 44:50].mean()), 120)
        self.assertGreater(int(base[46:56, 44:50].mean()), 180)
        self.assertTrue(np.array_equal(out[mask == 0], base[mask == 0]))

    def test_apple_gpu_provider_is_preferred_when_coreml_exists(self):
        providers = inference_providers()
        self.assertEqual(providers[-1], 'CPUExecutionProvider')
        import platform
        try:
            import onnxruntime as ort
            coreml = 'CoreMLExecutionProvider' in ort.get_available_providers()
        except Exception:
            coreml = False
        if platform.system() == 'Darwin' and platform.machine().lower() in {'arm64', 'aarch64'} and coreml:
            self.assertEqual(providers[0], 'CoreMLExecutionProvider')

    def test_white_source_plate_pastes_the_translated_page(self):
        base = np.full((120, 120, 3), 90, np.uint8)
        donor = base.copy()
        base[24:96, 28:78] = 250
        base[40:80, 44:58] = 12
        donor[36:88, 50:70] = 16
        raw = np.zeros((120, 120), bool); raw[36:84, 40:62] = True
        translated = np.zeros((120, 120), bool); translated[36:88, 48:72] = True
        base_gray = base[:, :, 0]
        donor_gray = donor[:, :, 0]
        self.assertFalse(backgrounds_conflict(base_gray, donor_gray, raw, translated))
        with patch('manga_hd_transfer.mr_compat_direct.detect', side_effect=[[[raw], [], [], []], [[translated], [], [], []]]):
            out, mask, _, audit = render(base, donor, 'not_used', session=object())
        self.assertEqual(audit['background_conflict_repairs'], 0)
        self.assertTrue(np.array_equal(out[mask > 0], donor[mask > 0]))
        self.assertLess(int(out[50:70, 54:66].mean()), 40)
        self.assertTrue(np.array_equal(out[mask == 0], base[mask == 0]))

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
