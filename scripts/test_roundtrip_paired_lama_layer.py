"""Synthetic regressions for the independent LaMa clean plate + glyph matte.
The mocked inpaint here tests composition, not model quality."""
import unittest,tempfile,json
from unittest.mock import patch
from pathlib import Path
import cv2 as cv
import numpy as np
from PIL import Image
from manga_hd_transfer.koharu_mask_codec import encode_mask
from manga_hd_transfer.roundtrip_paired_lama_layer import render,preview,_complete_glyph_components
from manga_hd_transfer.roundtrip_service import sha,workspace_sidecar
from manga_hd_transfer.roundtrip_composite import read as read_image

class LamaLayerTests(unittest.TestCase):
    def fixture(self):
        h,w=190,260
        src=np.full((h,w,3),242,np.uint8);donor=np.full_like(src,255)
        old=np.zeros((h,w),np.uint8);new=np.zeros_like(old)
        cv.putText(old,'JP',(46,100),cv.FONT_HERSHEY_SIMPLEX,1.6,255,4)
        cv.putText(new,'CN',(47,100),cv.FONT_HERSHEY_SIMPLEX,1.6,255,4)
        src[old>0]=8;donor[new>0]=8
        r=dict(id='a',label='text',bbox_xyxy=[25,38,153,125],donor_shape=[25,38,153,125],cleanup_glyph_mask=encode_mask(old),donor_glyph_mask=encode_mask(new))
        e=dict(id='a',clear=r['bbox_xyxy'],donor=r['donor_shape'],approved=True)
        return src,donor,r,e
    def inpaint(self,src,m):
        filled=src.copy();filled[m]=242
        return filled,{'real_inference':True,'backend':'synthetic-test-injection'}
    def test_png_alpha_layer_replays_and_no_paper_payload(self):
        s,d,r,e=self.fixture()
        a=render(s,d,[r],[e],inpaint=self.inpaint)
        self.assertEqual(a['pending'],{});self.assertEqual(len(a['entries']),1)
        self.assertTrue(np.array_equal(a['base'][~a['mask']],s[~a['mask']]))
        self.assertTrue(np.array_equal(a['output'][~a['authorized']],s[~a['authorized']]))
        png=a['layer'];alpha=png[...,3].astype(np.float32)/255.
        expected=np.rint(a['base'].astype(np.float32)*(1-alpha[...,None])+png[...,:3]*alpha[...,None]).astype(np.uint8)
        self.assertTrue(np.array_equal(expected,a['output']))
        self.assertFalse(png[png[...,3]==0,:3].any())
        # The restored original neutral paper is preserved away from glyphs.
        self.assertTrue(np.array_equal(a['output'][alpha==0],a['base'][alpha==0]))
    def test_no_mask_skip_without_model(self):
        s,d,r,e=self.fixture();r.pop('donor_glyph_mask')
        with patch('manga_hd_transfer.roundtrip_paired_lama_layer.run_lama') as spy:
            a=render(s,d,[r],[e]);spy.assert_not_called()
        self.assertIsNone(a['output']);self.assertIn('a',a['pending'])
    def test_selected_only_preserves_excluded(self):
        s,d,r,e=self.fixture()
        with patch('manga_hd_transfer.roundtrip_paired_lama_layer.run_lama') as spy:
            a=render(s,d,[r],[dict(e,approved=False)],selected_only=True);spy.assert_not_called()
        self.assertIsNone(a['output'])
    def test_same_glyph_preserved(self):
        s,d,r,e=self.fixture();r['donor_glyph_mask']=r['cleanup_glyph_mask']
        with patch('manga_hd_transfer.roundtrip_paired_lama_layer.run_lama') as spy:
            a=render(s,s,[r],[e]);spy.assert_not_called()
        self.assertIsNone(a['output'])
    def test_reject_nonmodel_and_outside_write(self):
        s,d,r,e=self.fixture()
        with self.assertRaises(RuntimeError):
            render(s,d,[r],[e],inpaint=lambda x,m:(x.copy(),{'real_inference':False}))
        def bad(x,m):
            y=x.copy();y[0,0]=0;return y,{'real_inference':True}
        with self.assertRaises(RuntimeError):render(s,d,[r],[e],inpaint=bad)
    def test_overlapping_physical_scopes_rejected_symmetrically(self):
        s,d,r,e=self.fixture()
        with patch('manga_hd_transfer.roundtrip_paired_lama_layer.run_lama') as spy:
            a=render(s,d,[r,dict(r,id='b')],[e,dict(e,id='b')]);spy.assert_not_called()
        self.assertEqual(set(a['pending']),{'a','b'})
    def test_recover_partial_connected_component_without_filling_real_hole(self):
        gray=np.full((100,140),255,np.uint8)
        cv.rectangle(gray,(20,20),(85,80),0,-1);cv.rectangle(gray,(40,40),(60,60),255,-1)
        gray[30:43,116:120]=0 # unrelated art
        raw=np.zeros_like(gray,bool);raw[20:81,20:75]=True
        seed=(gray<155)&raw
        complete,face=_complete_glyph_components(gray,raw,np.ones_like(raw),seed,margin=13)
        self.assertTrue(complete[30,82]);self.assertFalse(complete[50,50]);self.assertFalse(complete[35,117])
        self.assertEqual(face[50,50],0.)
    def test_white_border_reuses_real_verified_plate_and_leaves_other_rows(self):
        s,d,r,e=self.fixture()
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);j=p/'jp.png';c=p/'cn.png';a=p/'aligned.png'
            for x,img in [(j,s),(c,d),(a,d)]:Image.fromarray(img).save(x)
            reg=dict(path=a,return_sha256=sha(c),aligned_sha256=sha(a),metrics={'origin':'reverified_project_pair'})
            meta=dict(source_sha256=sha(j),width=260,height=190,regions=[r])
            with patch('manga_hd_transfer.roundtrip_paired_lama_layer.run_lama',side_effect=lambda x,m,**k:self.inpaint(x,m)) as mocked:
                out,_=preview(j,c,reg,meta,[e],p/'out')
                first=json.loads(workspace_sidecar(p/'out',out).read_text());self.assertFalse(first['reused_verified_clean'])
                initial=read_image(out)
                out,_=preview(j,c,reg,meta,[dict(e,white_outline_px=6)],p/'out')
                rec=json.loads(workspace_sidecar(p/'out',out).read_text())
                self.assertTrue(rec['reused_verified_clean']);self.assertEqual(mocked.call_count,1)
                self.assertEqual(rec['clean_sha256'],first['clean_sha256'])
                self.assertEqual(rec['model_mask_sha256'],first['model_mask_sha256'])
                self.assertEqual(rec['regions'][0]['white_outline_px'],6)
                changed=read_image(out);self.assertFalse(np.array_equal(initial,changed))
                out,_=preview(j,c,reg,meta,[dict(e,white_outline_px=0)],p/'out')
                rec=json.loads(workspace_sidecar(p/'out',out).read_text());self.assertEqual(rec['regions'][0]['outline_width'],0.)
                self.assertEqual(mocked.call_count,1)
                out,_=preview(j,c,reg,meta,[dict(e,white_outline_px=None)],p/'out')
                self.assertTrue(np.array_equal(read_image(out),initial))
                self.assertEqual(mocked.call_count,1)
                # Hash tampering is not a reason to use unverified cached pixels.
                rec=json.loads(workspace_sidecar(p/'out',out).read_text())
                Image.fromarray(np.zeros_like(s)).save(out.parent/rec['clean_name'])
                out,_=preview(j,c,reg,meta,[dict(e,white_outline_px=8)],p/'out')
                self.assertEqual(mocked.call_count,2)
                rec=json.loads(workspace_sidecar(p/'out',out).read_text());self.assertFalse(rec['reused_verified_clean'])

    def test_verified_preview_saves_three_artifacts_and_hashes(self):
        s,d,r,e=self.fixture()
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);j=p/'jp.png';c=p/'cn.png';a=p/'aligned.png'
            for x,img in [(j,s),(c,d),(a,d)]:Image.fromarray(img).save(x)
            reg=dict(path=a,return_sha256=sha(c),aligned_sha256=sha(a),metrics={'origin':'reverified_project_pair'})
            meta=dict(source_sha256=sha(j),width=260,height=190,regions=[r])
            with patch('manga_hd_transfer.roundtrip_paired_lama_layer.run_lama',side_effect=lambda x,m,**k:self.inpaint(x,m)):
                out,issues=preview(j,c,reg,meta,[e],p/'out')
                self.assertTrue(out.is_file());rec=json.loads(workspace_sidecar(p/'out',out).read_text())
                for key,hashkey in [('clean_name','clean_sha256'),('ink_name','ink_sha256')]:
                    self.assertEqual(sha(out.parent/rec[key]),rec[hashkey])
                self.assertEqual(sha(out),rec['output_sha256']);self.assertFalse(rec['approved_for_publication'])
                self.assertEqual(sha(j),meta['source_sha256'])
                with self.assertRaises(ValueError):
                    preview(j,c,dict(reg,metrics={'origin':'same_name_preview'}),meta,[e],p/'out')

if __name__=='__main__':unittest.main()
