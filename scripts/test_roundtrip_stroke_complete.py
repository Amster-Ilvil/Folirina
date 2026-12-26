"""R42: restore only observed, instance-backed dark donor strokes."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np,cv2 as cv
from PIL import Image
from manga_hd_transfer.roundtrip_paired_lama_layer import _recover_missing_strokes,_antialiased_rim
from manga_hd_transfer import roundtrip_smart_direct as smart
from manga_hd_transfer import roundtrip_service as service
from test_roundtrip_smart_direct import SmartTests

class StrokeCompletionTests(unittest.TestCase):
    def test_dark_interior_and_short_horizontals_not_hole_fill(self):
        h,w=100,150;g=np.full((h,w),249,np.uint8);ink=np.zeros_like(g,bool);raw=ink.copy();scope=np.ones_like(ink)
        ring=np.zeros_like(g,np.uint8);cv.rectangle(ring,(17,20),(57,59),255,4)
        ink|=ring>0
        # Nearby independent short real line, plus a true white empty aperture.
        # The model supports the actual interior line (not the empty gap).
        expected=np.zeros_like(ink);expected[40:43,23:37]=True
        raw|=ink|expected;g[ink]=8;g[expected]=23
        # Unbacked artwork, pale background, and remote model evidence.
        g[21:24,64:70]=6
        g[53:55,24:34]=135;raw[53:55,24:34]=True
        g[80:82,90:100]=10;raw[80:82,90:100]=True
        prior=_antialiased_rim(ink,4)>0
        rec,info=_recover_missing_strokes(g,raw,scope,ink,prior,margin=4)
        self.assertTrue(np.array_equal(rec,expected),info)
        self.assertFalse(rec[30,38]);self.assertFalse(np.any(rec[g>=155]))
    def test_interpolated_nested_dark_pixel_with_gray_not_white_collar(self):
        g=np.full((80,110),180,np.uint8);ring=np.zeros_like(g)
        cv.rectangle(ring,(15,19),(56,54),255,2)
        ink=ring>0;raw=ink.copy();scope=np.ones_like(ink)
        g[ink]=13
        expected=np.zeros_like(ink);expected[23:25,23:35]=True
        raw|=expected;g[expected]=22
        prior=_antialiased_rim(ink,3.)>0
        recovered,info=_recover_missing_strokes(g,raw,scope,ink,prior,margin=4)
        self.assertTrue(np.array_equal(recovered,expected),info)
        self.assertTrue(info[0]['nested_dark_evidence'])
        self.assertEqual(info[0]['pixels'],int(expected.sum()))
        self.assertFalse(recovered[36,35]) # actual empty counter stays empty
    def test_style_can_switch_and_reuse_one_exact_clean(self):
        s,d,r,e,_=SmartTests().fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);j=root/'jp.png';c=root/'cn.png';a=root/'aligned.png'
            for f,i in [(j,s),(c,d),(a,d)]:Image.fromarray(i).save(f)
            meta=dict(source_sha256=service.sha(j),width=s.shape[1],height=s.shape[0],regions=r)
            reg=dict(path=a,return_sha256=service.sha(c),aligned_sha256=service.sha(a),metrics={'origin':'reverified_project_pair'})
            with patch('manga_hd_transfer.roundtrip_paired_lama_layer.run_lama',side_effect=lambda q,m,**_:SmartTests().fill(q,m)) as model:
                outputs=[smart.preview(j,c,reg,meta,e,root/'out',**options)[0] for options in ({},{'legacy_gray':True},{'strong_face':True})]
                receipts=[json.loads(p.with_suffix('.json').read_text()) for p in outputs]
                self.assertEqual(len(set(outputs)),3);self.assertEqual([x['glyph_face_style'] for x in receipts],['r42_stroke_complete','r41_donor_gray','r40_strong'])
                self.assertEqual(len({x['model_mask_sha256'] for x in receipts}),1)
                self.assertEqual(len({x['clean_sha256'] for x in receipts}),1);self.assertEqual(model.call_count,1)
if __name__=='__main__':unittest.main()
