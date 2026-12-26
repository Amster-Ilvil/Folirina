"""R43 optional exact donor RGB; default R42 is unchanged."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import cv2 as cv,numpy as np
from PIL import Image
from manga_hd_transfer.roundtrip_smart_direct import render,preview
from manga_hd_transfer.roundtrip_pixel_faithful import white_pixels
from manga_hd_transfer.config import PipelineConfig
from manga_hd_transfer import roundtrip_service as service
from test_roundtrip_smart_direct import SmartTests
class PixelFaithfulTests(unittest.TestCase):
    def test_default_off_and_confirmed_exact_complex(self):
        cfg=PipelineConfig();self.assertFalse(cfg.direct_patch.smart_direct_pixel_faithful)
        s,d,r,e,_=SmartTests().fixture()
        old=render(s,d,r,e,inpaint=SmartTests().fill)
        out=render(s,d,r,e,inpaint=SmartTests().fill,pixel_faithful=True)
        self.assertEqual(out['pending'],{})
        ink=out['layer'][...,3]>0
        self.assertTrue(np.array_equal(out['layer'][ink,:3],d[ink]))
        self.assertTrue(np.all(out['layer'][ink,3]==255))
        self.assertTrue(np.array_equal(out['output'][ink],d[ink]))
        self.assertTrue(np.array_equal(out['model_mask'],old['model_mask']))
        self.assertTrue(np.array_equal(out['output'][~out['authorized']],s[~out['authorized']]))
    def test_white_fallback_uses_exact_pixels_without_lama(self):
        s,d,r,e,_=SmartTests().fixture()
        fix,diag=white_pixels(s,d,s,r[0],e[0])
        self.assertIsNotNone(fix,diag)
        self.assertTrue(np.array_equal(fix['output'][fix['cover']],d[fix['cover']]))
        self.assertTrue(np.array_equal(fix['output'][~fix['scope']],s[~fix['scope']]))
        with patch('manga_hd_transfer.roundtrip_paired_lama_layer.run_lama') as m:
            out=render(s,d,r[:1],e[:1],complex_only=True,legacy_rgb=s,pixel_faithful=True)
        m.assert_not_called();self.assertTrue(out['white_fix_scope'].any());self.assertFalse(out['model_mask'].any())
    def test_manual_rim_individual_preserved(self):
        s,d,r,e,_=SmartTests().fixture()
        e[1]['white_outline_px']=6
        old=render(s,d,r,e,inpaint=SmartTests().fill)
        out=render(s,d,r,e,inpaint=SmartTests().fill,pixel_faithful=True)
        self.assertTrue(np.array_equal(out['output'][:,235:],old['output'][:,235:]))
        self.assertTrue(next(x for x in out['entries'] if x['id']=='open')['explicit_manual_rim'])
if __name__=='__main__':unittest.main()
