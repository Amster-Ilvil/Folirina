"""Regression checks for the independent paired-image direct mask preview."""
import unittest
from pathlib import Path
import tempfile
import json
import cv2 as cv
import numpy as np
from PIL import Image
from manga_hd_transfer.koharu_mask_codec import encode_mask,decode_mask
from manga_hd_transfer.roundtrip_candidate_fusion import fuse_candidates
from manga_hd_transfer.roundtrip_paired_mask import render_pair, preview, _flat_field
from manga_hd_transfer.roundtrip_service import sha,workspace_sidecar

class PairedMaskTests(unittest.TestCase):
    def test_duplicate_and_weak_extension_do_not_create_false_region(self):
        a=np.zeros((200,200),np.uint8);a[20:75,20:35]=255;a[50:75,35:52]=255
        b=a.copy();b[13:20,20:35]=255
        c=np.zeros_like(a);c[21:70,67:77]=255
        weak=np.zeros_like(a);weak[120:150,120:145]=255
        def row(id,p,score,box):
            return dict(id=id,label='sfx',score=score,bbox_xyxy=box,cleanup_glyph_mask=encode_mask(p))
        rows=[row('a',a,.65,[20,20,52,75]),row('b',b,.16,[20,13,52,75]),
              row('c',c,.45,[67,21,77,70]),row('noise',weak,.19,[120,120,145,150])]
        r=fuse_candidates(rows,200,200)
        self.assertEqual([x['id'] for x in r],['a','c'])
        self.assertEqual(r[0]['bbox_xyxy'],[20,13,52,75])
        self.assertEqual(r[0]['candidate_recovered'],1)
        self.assertTrue(np.array_equal(decode_mask(r[0]['cleanup_glyph_mask'],a.shape),b))
        self.assertEqual(rows[0]['bbox_xyxy'],[20,20,52,75])

    def fixture(self):
        h,w=220,300
        bas=np.full((h,w,3),244,np.uint8)
        src=bas.copy();donor=bas.copy()
        old=np.zeros((h,w),np.uint8);new=np.zeros_like(old)
        cv.putText(old,'JP',(48,86),cv.FONT_HERSHEY_SIMPLEX,1.4,255,3)
        cv.putText(new,'CN',(47,86),cv.FONT_HERSHEY_SIMPLEX,1.4,255,3)
        src[old>0]=15;donor[new>0]=15
        r=dict(id='a',label='text',bbox_xyxy=[30,35,145,110],donor_shape=[30,35,145,110],cleanup_glyph_mask=encode_mask(old),donor_glyph_mask=encode_mask(new))
        e=dict(id='a',clear=r['bbox_xyxy'],donor=r['donor_shape'],approved=True)
        return src,donor,r,e

    def test_no_rectangular_copy_and_outside_exact(self):
        src,donor,r,e=self.fixture()
        out,auth,rows,pending=render_pair(src,donor,[r],[e])
        self.assertEqual(pending,{})
        self.assertEqual(len(rows),1);self.assertGreater(rows[0]['changed_px'],100)
        self.assertTrue(np.array_equal(out[~auth],src[~auth]))
        self.assertLess(int(auth.sum()),(145-30)*(110-35)*.75)
        self.assertTrue(np.array_equal(out[donor[:,:,0]==15],donor[donor[:,:,0]==15]))

    def test_unselected_and_no_paste_are_original(self):
        src,donor,r,e=self.fixture()
        for row,selected in [(dict(e,approved=False),True),(dict(e,no_paste=True),False)]:
            out,auth,rows,pending=render_pair(src,donor,[r],[row],selected_only=selected)
            self.assertFalse(auth.any());self.assertEqual(rows,[]);self.assertTrue(np.array_equal(out,src))

    def test_no_mask_no_paste_and_cancel(self):
        src,donor,r,e=self.fixture();r.pop('donor_glyph_mask')
        out,auth,rows,pending=render_pair(src,donor,[r],[e])
        self.assertIn('a',pending);self.assertFalse(auth.any());self.assertTrue(np.array_equal(src,out))
        out,auth,rows,pending=render_pair(src,donor,[r],[e],stopped=lambda:True)
        self.assertIsNone(out)

    def test_same_lettering_keeps_original(self):
        src,donor,r,e=self.fixture()
        r['donor_glyph_mask']=r['cleanup_glyph_mask']
        out,auth,rows,pending=render_pair(src,src.copy(),[r],[e])
        self.assertFalse(auth.any());self.assertTrue(np.array_equal(src,out))

    def test_intersecting_physical_masks_skip_both(self):
        src,donor,r,e=self.fixture()
        out,auth,rows,pending=render_pair(src,donor,[r,dict(r,id='b')],[e,dict(e,id='b')])
        self.assertEqual(set(pending),{'a','b'});self.assertFalse(auth.any())

    def test_tone_fields_do_not_treat_halftone_or_isolated_object_as_paper(self):
        gray=np.full((100,110),123,np.uint8);gray[30:70,30:75]=0
        self.assertFalse(_flat_field(gray,dark=True).any())
        gray[:]=0;gray[40:55,40:70]=250
        self.assertTrue(_flat_field(gray,dark=True)[45,45])
        gray[:]=np.indices(gray.shape).sum(axis=0)%2*220
        self.assertFalse(_flat_field(gray,dark=True).all())

    def test_verified_preview_receipt_and_input_protection(self):
        src,donor,r,e=self.fixture()
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);j=p/'jp.png';c=p/'cn.png';a=p/'aligned.png'
            for x,i in [(j,src),(c,donor),(a,donor)]:Image.fromarray(i).save(x)
            meta={'source_sha256':sha(j),'width':300,'height':220,'regions':[r]}
            reg={'path':a,'return_sha256':sha(c),'aligned_sha256':sha(a),'metrics':{'origin':'reverified_project_pair'}}
            out,issues=preview(j,c,reg,meta,[e],p/'work');self.assertTrue(out.is_file())
            d=json.loads(workspace_sidecar(p/'work',out).read_text())
            self.assertEqual(d['outside_changed'],0);self.assertEqual(d['output_sha256'],sha(out))
            self.assertFalse(d['approved_for_publication']);self.assertEqual(sha(j),meta['source_sha256'])
            with self.assertRaises(ValueError):
                preview(j,c,dict(reg,metrics={'origin':'same_name_preview'}),meta,[e],p/'work')
            with self.assertRaises(ValueError):
                preview(j,c,dict(reg,return_sha256='bad'),meta,[e],p/'work')

if __name__=='__main__':unittest.main()
