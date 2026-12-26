"""R37: local mask rendering across verified paper polarity transitions."""
import unittest
import numpy as np
import cv2 as cv
from manga_hd_transfer.roundtrip_paired_mask import _antialiased_rim,_preserve_dark_paper,_stroke_radius,_whole_group_white
from manga_hd_transfer.koharu_mask_codec import encode_mask
from manga_hd_transfer.roundtrip_paired_mask import render_pair

class PairedOutlineTests(unittest.TestCase):
    def test_counter_remaining_dark_center_and_uniform_radius(self):
        m=np.zeros((100,130),bool);m[15:85,20:110]=True;m[29:71,35:95]=False
        r=_antialiased_rim(m,5.)
        self.assertGreater(r[14,65],.99)
        self.assertEqual(r[7,65],0.)
        self.assertGreater(r[30,65],.99)
        self.assertEqual(r[49,65],0.,'closed aperture must retain its core')
        self.assertEqual(r[49,66],0.)
        self.assertTrue(((r>=0)&(r<=1)).all())
        self.assertTrue(np.array_equal(r,r[:,::-1])) # symmetric geometry

    def test_tiny_counter_not_flooded(self):
        m=np.ones((40,40),bool);m[:3,:]=False;m[-3:,:]=False;m[:,:3]=False;m[:,-3:]=False;m[17:23,17:23]=False
        r=_antialiased_rim(m,5.)
        self.assertLess(r[20,20],.2)
        self.assertTrue(np.any((r>0)&(~m)))
        self.assertTrue(np.any((r==0)&(~m)))

    def test_polarity_change_stroke_consistent_requires_proof(self):
        h,w=170,180;a=np.zeros((h,w,3),np.uint8);z=np.full_like(a,255)
        # Bright texture below a dark top. Both editions share texture there.
        base=((np.indices((h-90,w)).sum(axis=0)%4)*35+105).astype(np.uint8)
        a[90:]=z[90:]=base[...,None]
        om=np.zeros((h,w),np.uint8);nm=np.zeros_like(om)
        cv.putText(om,'J',(21,78),cv.FONT_HERSHEY_SIMPLEX,1.7,255,4)
        cv.putText(nm,'O',(91,112),cv.FONT_HERSHEY_SIMPLEX,1.7,255,4)
        a[om>0]=249;z[nm>0]=0
        old=cv.dilate(om,np.ones((13,13),np.uint8))>0;new=cv.dilate(nm,np.ones((13,13),np.uint8))>0
        physical=cv.dilate((old|new).astype(np.uint8),np.ones((7,7),np.uint8))>0
        ag=cv.cvtColor(a,cv.COLOR_RGB2GRAY);zg=cv.cvtColor(z,cv.COLOR_RGB2GRAY)
        out=_preserve_dark_paper(a,z,ag,zg,old,new,physical,np.ones_like(old),new)
        self.assertTrue(np.array_equal(out[~physical],z[~physical]))
        old_upper=(om>0)&(np.indices(om.shape)[0]<85)
        self.assertLess(np.percentile(out[old_upper],90),20)
        self.assertGreater(np.count_nonzero((out[:,:,0]>210)&new&(np.indices(om.shape)[0]<85)),20)
        # Color mismatch must not trigger grayscale rerender.
        colored=a.copy();colored[0,0]=[10,55,100]
        self.assertTrue(np.array_equal(_preserve_dark_paper(colored,z,ag,zg,old,new,physical,np.ones_like(old),new),z))

    def test_optional_white_group_has_opaque_white_face_and_dark_counter(self):
        h,w=150,170
        z=np.full((h,w,3),255,np.uint8)
        ink=np.zeros((h,w),np.uint8);cv.rectangle(ink,(35,30),(135,120),255,8)
        z[ink>0]=0;zg=cv.cvtColor(z,cv.COLOR_RGB2GRAY)
        raw=cv.dilate(ink,np.ones((7,7),np.uint8))>0
        physical=cv.dilate(raw.astype(np.uint8),np.ones((7,7),np.uint8))>0
        mismatch=physical.copy()
        out=_whole_group_white(z,zg,raw,physical,np.ones_like(raw),mismatch,0)
        self.assertIsNotNone(out)
        self.assertGreater(np.mean(out[ink>0]),230)
        self.assertTrue(np.array_equal(out[~physical],z[~physical]))
        # No white paint is emitted outside the glyph's physical footprint.
        center=(75,85)
        self.assertFalse(ink[center])
        self.assertEqual(tuple(out[center]),tuple(z[center]))

    def test_physical_scope_exact_and_other_rows_unchanged(self):
        h,w=240,300
        src=np.full((h,w,3),245,np.uint8);donor=src.copy()
        old=np.zeros((h,w),np.uint8);new=old.copy()
        cv.putText(old,'JP',(30,100),cv.FONT_HERSHEY_SIMPLEX,1.5,255,3)
        cv.putText(new,'CN',(30,100),cv.FONT_HERSHEY_SIMPLEX,1.5,255,3)
        src[old>0]=0;donor[new>0]=0
        r={'id':'a','label':'text','bbox_xyxy':[15,45,130,128],'donor_shape':[15,45,130,128],'cleanup_glyph_mask':encode_mask(old),'donor_glyph_mask':encode_mask(new)}
        e={'id':'a','clear':r['bbox_xyxy'],'donor':r['donor_shape'],'approved':True}
        out,auth,rows,pending=render_pair(src,donor,[r],[e])
        self.assertEqual(pending,{});self.assertEqual(len(rows),1)
        self.assertTrue(np.array_equal(out[~auth],src[~auth]))

if __name__=='__main__':unittest.main()
