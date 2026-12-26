"""R41: observed neutral donor anti-alias, unchanged physical matte authority."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import cv2 as cv
import numpy as np
from PIL import Image
from manga_hd_transfer import roundtrip_smart_direct as smart
from manga_hd_transfer import roundtrip_service as service
from manga_hd_transfer.roundtrip_paired_lama_layer import _local_plan
from manga_hd_transfer.config import PipelineConfig
from test_roundtrip_smart_direct import SmartTests

class DonorGrayTests(unittest.TestCase):
    def fixture(self):
        s,d,r,e,ink=SmartTests().fixture()
        # Known observed AA pixel values, including dark gray instead of all
        # black. This does not use any actual user image or learned inference.
        dist=cv.distanceTransform((ink>0).astype(np.uint8),cv.DIST_L2,5)
        edge=(dist>0)&(dist<=1.5)
        d[edge]=90
        return s,d,r,e,ink,edge

    def fill(self,s,m):return SmartTests().fill(s,m)

    def test_real_gray_inverse_matte_and_unchanged_authorization(self):
        s,d,r,e,_,edge=self.fixture()
        old=smart.render(s,d,r,e,inpaint=self.fill,strong_face=True)
        new=smart.render(s,d,r,e,inpaint=self.fill,legacy_gray=True)
        self.assertTrue(np.array_equal(new['model_mask'],old['model_mask']))
        self.assertTrue(np.array_equal(new['base'],old['base']))
        self.assertTrue(np.array_equal(new['output'][new['direct_authorized']],old['output'][old['direct_authorized']]))
        self.assertFalse(np.any((new['layer'][...,3]>0)&(old['layer'][...,3]==0)))
        eq=edge&(old['layer'][...,3]==255)&(new['layer'][...,3]==255)
        self.assertGreater(int(eq.sum()),20)
        olderr=np.mean(np.abs(old['output'][eq].astype(float)-d[eq]))
        newerr=np.mean(np.abs(new['output'][eq].astype(float)-d[eq]))
        self.assertLess(newerr,1.0)
        self.assertGreater(olderr,20.)
        self.assertTrue(np.array_equal(new['output'][~new['authorized']],s[~new['authorized']]))

    def test_manual_width_preserves_no_new_support(self):
        s,d,r,e,_,_=self.fixture()
        for width in [0,1,6,16,None]:
            e[1]['white_outline_px']=width
            old=_local_plan(s,d,r[1],e[1],smart_outline=True,faithful_face=False)
            new=_local_plan(s,d,r[1],e[1],smart_outline=True,faithful_face=True)
            self.assertEqual(old['width'],new['width'])
            self.assertTrue(np.array_equal(old['clean'],new['clean']))
            self.assertFalse(np.any((np.rint(new['opacity']*255)>0)&(np.rint(old['opacity']*255)==0)))
            old_core=(old['opacity']>=.999)&(old['premul']<31)
            self.assertEqual(int(np.count_nonzero(old_core&(new['premul']>210))),0)

    def test_variant_paths_cache_and_default(self):
        s,d,r,e,_,_=self.fixture()
        self.assertFalse(PipelineConfig().direct_patch.smart_direct_strong_core)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);j=root/'jp.png';c=root/'cn.png';a=root/'aligned.png'
            for f,i in [(j,s),(c,d),(a,d)]:Image.fromarray(i).save(f)
            meta=dict(source_sha256=service.sha(j),width=s.shape[1],height=s.shape[0],regions=r)
            reg=dict(path=a,return_sha256=service.sha(c),aligned_sha256=service.sha(a),metrics={'origin':'reverified_project_pair'})
            with patch('manga_hd_transfer.roundtrip_paired_lama_layer.run_lama',side_effect=lambda a,m,**_:self.fill(a,m)) as model:
                normal,_=smart.preview(j,c,reg,meta,e,root/'out',legacy_gray=True)
                strong,_=smart.preview(j,c,reg,meta,e,root/'out',strong_face=True)
                self.assertNotEqual(normal,strong)
                n=json.loads(normal.with_suffix('.json').read_text());st=json.loads(strong.with_suffix('.json').read_text())
                self.assertEqual(n['glyph_face_style'],'r41_donor_gray')
                self.assertEqual(st['glyph_face_style'],'r40_strong')
                self.assertEqual(n['model_mask_sha256'],st['model_mask_sha256'])
                self.assertEqual(n['clean_sha256'],st['clean_sha256'])
                self.assertTrue(st['reused_verified_clean'])
                self.assertEqual(model.call_count,1)
                self.assertNotEqual(service.sha(normal),service.sha(strong))
if __name__=='__main__':unittest.main()
