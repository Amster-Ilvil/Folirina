"""R40 deterministic routing/compositing regressions; injected fill is synthetic.
Actual CPU model acceptance is deliberately separate from these unit tests."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import cv2 as cv
import numpy as np
from PIL import Image
from manga_hd_transfer.koharu_mask_codec import encode_mask
from manga_hd_transfer import roundtrip_smart_direct as smart
from manga_hd_transfer.roundtrip_paired_mask import render_pair
from manga_hd_transfer import roundtrip_service as service
from manga_hd_transfer.modes.direct_patch.smart_direct import complete
from manga_hd_transfer.config import PipelineConfig

class SmartTests(unittest.TestCase):
    def fixture(self):
        h,w=280,470
        s=np.full((h,w,3),245,np.uint8);d=s.copy()
        s[:,235:]=70
        old=np.zeros((h,w),np.uint8);new=old.copy()
        cv.putText(old,'JP',(28,90),cv.FONT_HERSHEY_DUPLEX,1.8,255,4)
        cv.putText(new,'CN',(28,90),cv.FONT_HERSHEY_DUPLEX,1.8,255,4)
        s[old>0]=5;d[new>0]=5
        r1=dict(id='white',label='text',bbox_xyxy=[15,32,165,112],donor_shape=[15,32,165,112],
               cleanup_glyph_mask=encode_mask(old),donor_glyph_mask=encode_mask(new))
        old=np.zeros((h,w),np.uint8);new=old.copy()
        cv.putText(old,'OLD',(258,190),cv.FONT_HERSHEY_DUPLEX,1.55,255,4)
        o=cv.dilate(old,np.ones((7,7),np.uint8));s[o>0]=249;s[old>0]=4
        cv.putText(new,'ON',(267,190),cv.FONT_HERSHEY_DUPLEX,1.65,255,6)
        # A solid black block and intentional closed counter, no imported
        # paper/background pixel inside the independent layer.
        cv.rectangle(new,(387,147),(412,178),255,-1)
        d[new>0]=5
        r2=dict(id='open',label='text',bbox_xyxy=[245,130,438,210],donor_shape=[245,130,438,210],
                cleanup_glyph_mask=encode_mask(o),donor_glyph_mask=encode_mask(new))
        rr=[r1,r2];ee=[dict(id=r['id'],clear=r['bbox_xyxy'],donor=r['donor_shape'],approved=True) for r in rr]
        return s,d,rr,ee,new
    def fill(self,s,m):
        y=s.copy();y[m]=70
        return y,{'real_inference':True,'backend':'synthetic-test-injection'}
    def test_mixed_routes_exact_white_one_lama(self):
        s,d,rr,ee,_=self.fixture()
        baseline,bmask,*_=render_pair(s,d,rr,ee[:1])
        with patch('manga_hd_transfer.roundtrip_paired_lama_layer.run_lama',side_effect=lambda a,m,**_:self.fill(a,m)) as mock:
            result=smart.render(s,d,rr,ee)
        self.assertEqual(mock.call_count,1)
        self.assertEqual([p['route'] for p in result['decisions']],['direct','lama'])
        self.assertEqual(result['pending'],{})
        self.assertTrue(np.array_equal(result['output'][bmask],baseline[bmask]))
        self.assertTrue(np.array_equal(result['output'][~result['authorized']],s[~result['authorized']]))
        self.assertFalse(np.any(result['model_mask'][:,:235]))
    def test_white_only_never_lama_and_same_pixels(self):
        s,d,rr,ee,_=self.fixture()
        legacy,auth,*_=render_pair(s,d,rr[:1],ee[:1])
        with patch('manga_hd_transfer.roundtrip_paired_lama_layer.run_lama') as mock:
            result=smart.render(s,d,rr[:1],ee[:1])
        mock.assert_not_called()
        self.assertTrue(np.array_equal(result['output'],legacy))
        self.assertTrue(np.array_equal(result['authorized'],auth))
    def test_black_core_no_white_spots_and_counter_unchanged(self):
        s,d,rr,ee,ink=self.fixture()
        result=smart.render(s,d,rr,ee,inpaint=self.fill)
        layer=result['layer'];core=cv.erode(ink,np.ones((3,3),np.uint8))>0
        self.assertTrue(np.all(layer[core,3]==255));self.assertLess(int(layer[core,:3].max()),31)
        self.assertTrue(np.all(result['output'][core]<31))
        # Real closed O counters remain transparent at the centre (not white).
        contours,hierarchy=cv.findContours((ink>0).astype(np.uint8),cv.RETR_CCOMP,cv.CHAIN_APPROX_SIMPLE)
        centers=[]
        for i,c in enumerate(contours):
            if hierarchy[0,i,3]<0:continue
            hole=np.zeros(ink.shape,np.uint8);cv.drawContours(hole,[c],-1,1,cv.FILLED)
            hole=(hole>0)&(ink==0)
            dt=cv.distanceTransform(hole.astype(np.uint8),cv.DIST_L2,5);y,x=np.unravel_index(dt.argmax(),dt.shape)
            if dt[y,x]>=2:centers.append((y,x))
        self.assertTrue(centers)
        for y,x in centers:self.assertEqual(int(layer[y,x,3]),0)
    def test_lama_missing_only_white_safe_fallback(self):
        s,d,rr,ee,_=self.fixture()
        def fail(*a):raise RuntimeError('missing weight')
        result=smart.render(s,d,rr,ee,inpaint=fail)
        self.assertIn('open',result['pending']);self.assertEqual(len(result['entries']),1)
        self.assertTrue(np.array_equal(result['output'][:,235:],s[:,235:]))
    def test_no_complex_authority_on_white_original_mismatch(self):
        s,d,rr,ee,_=self.fixture();d[:,:235]=80
        with patch('manga_hd_transfer.roundtrip_paired_lama_layer.run_lama') as mock:
            result=smart.render(s,d,rr[:1],ee[:1])
        mock.assert_not_called();self.assertIsNone(result['output']);self.assertIn('white',result['pending'])
    def test_selected_only_no_confusing_approval(self):
        s,d,rr,ee,_=self.fixture();ee[1]['approved']=False
        with patch('manga_hd_transfer.roundtrip_paired_lama_layer.run_lama') as mock:
            result=smart.render(s,d,rr,ee,selected_only=True)
        mock.assert_not_called();self.assertEqual(len(result['entries']),1)
    def test_main_preserves_white_legacy_pixels_and_rollback(self):
        s,d,rr,ee,_=self.fixture();legacy,_,_,_=render_pair(s,d,rr,ee)
        cfg=PipelineConfig();reg=SimpleNamespace(matrix=np.eye(3),confidence=.97,reprojection_error=.18)
        check=SimpleNamespace(same_page=True,diagnostics={})
        meta=dict(regions=rr,paired_detection={'revision':2})
        with patch.object(service,'detect_paired_arrays',return_value=meta):
            result,diag=complete(d[...,::-1],s[...,::-1],legacy[...,::-1],reg,check,cfg,session=object(),inpaint=self.fill)
        self.assertEqual(diag['applied'],1);self.assertTrue(diag['real_inference'])
        self.assertTrue(np.array_equal(result['image'][:,:235],legacy[:,:235,::-1]))
        self.assertTrue(np.array_equal(result['image'][~result['scope']],legacy[...,::-1][~result['scope']]))
        with patch.object(service,'detect_paired_arrays',return_value=meta):
            result,diag=complete(d[...,::-1],s[...,::-1],legacy[...,::-1],reg,check,cfg,session=object(),
                               inpaint=lambda *a: (_ for _ in ()).throw(RuntimeError('missing weight')))
        self.assertIn('open',diag['pending']);self.assertFalse(diag['real_inference'])
        self.assertTrue(np.array_equal(result['image'][result['scope']],s[...,::-1][result['scope']]))
    def test_preview_hash_and_reuse(self):
        s,d,rr,ee,_=self.fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);j=root/'jp.png';c=root/'cn.png';a=root/'aligned.png'
            for f,i in [(j,s),(c,d),(a,d)]:Image.fromarray(i).save(f)
            meta=dict(source_sha256=service.sha(j),width=s.shape[1],height=s.shape[0],regions=rr)
            reg=dict(path=a,return_sha256=service.sha(c),aligned_sha256=service.sha(a),metrics={'origin':'reverified_project_pair'})
            with patch('manga_hd_transfer.roundtrip_paired_lama_layer.run_lama',side_effect=lambda a,m,**_:self.fill(a,m)) as mock:
                out,_=smart.preview(j,c,reg,meta,ee,root/'out')
                rec=json.loads(out.with_suffix('.json').read_text());self.assertTrue(rec['real_inference'])
                ee[1]['white_outline_px']=6
                out,_=smart.preview(j,c,reg,meta,ee,root/'out')
                rec=json.loads(out.with_suffix('.json').read_text());self.assertTrue(rec['reused_verified_clean'])
                self.assertEqual(mock.call_count,1)
                for n,hashk in [('base_name','base_sha256'),('clean_name','clean_sha256'),('ink_name','ink_sha256')]:
                    self.assertEqual(service.sha(out.parent/rec[n]),rec[hashk])
if __name__=='__main__':unittest.main()
