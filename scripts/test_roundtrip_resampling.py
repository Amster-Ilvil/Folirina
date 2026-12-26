"""Bounded cubic lettering enlargement and legacy compatibility."""
import unittest

import cv2 as cv
import numpy as np

from manga_hd_transfer.roundtrip_resampling import resize_alpha,resize_ink
from manga_hd_transfer.roundtrip_free_layers import compose,mark_placement


class ResampleTests(unittest.TestCase):
    def fixture(self):
        # Thin native strokes, separate holes and highly saturated pigment.
        a=np.zeros((51,63),np.float32)
        a[3:46,5:10]=1
        a[3:8,5:28]=1
        a[41:46,5:28]=1
        a[3:46,24:28]=1
        a[21:24,8:25]=1
        a[7:42,6]=.4
        cv.line(a,(32,5),(55,43),1,3,cv.LINE_8)
        a[12:33,41]=.5
        a[22:25,36:55]=1
        rgb=np.full((*a.shape,3),[231,37,118],np.uint8)
        rgb[:,30:]=[34,167,224]
        rgb[a==0]=[12,214,0] # transparent RGB must never become pigment
        return a,rgb

    def test_quality_and_exact_native(self):
        a,rgb=self.fixture();before=a.copy();before_rgb=rgb.copy()
        for scale in (50,75,99,100,101,125,160):
            with self.subTest(scale=scale):
                h,w=a.shape;target=(round(w*scale/100),round(h*scale/100))
                old,op=resize_ink(a,rgb,target,scale,resample_revision=0)
                new,npremul=resize_ink(a,rgb,target,scale,resample_revision=1)
                np.testing.assert_array_equal(resize_alpha(a,target,scale),new)
                self.assertTrue(np.isfinite(new).all())
                self.assertTrue((new>=0).all() and (new<=1).all())
                self.assertTrue((npremul>=0).all() and (npremul<=new[...,None]*255+1e-5).all())
                self.assertFalse(np.any((new>0)&(old==0)))
                if scale<=100:
                    np.testing.assert_allclose(old,new,atol=1e-6)
                    np.testing.assert_allclose(op,npremul,atol=4e-5)
                    for bg in (0,137,255):
                        np.testing.assert_array_equal(np.rint(bg*(1-old[...,None])+op),np.rint(bg*(1-new[...,None])+npremul))
                if scale in (125,160):
                    mid=lambda x:np.count_nonzero((x>.1)&(x<.9))
                    self.assertLess(mid(new),mid(old))
                    self.assertGreater(np.sum(new>.9),0)
                    self.assertTrue(np.all(new[:2,:2]==0))
        native,native_rgb=resize_ink(a,rgb,(a.shape[1],a.shape[0]),100)
        np.testing.assert_array_equal(native,before)
        np.testing.assert_array_equal(native_rgb,before_rgb*before[...,None])
        np.testing.assert_array_equal(before,a);np.testing.assert_array_equal(before_rgb,rgb)

    def test_legacy_renderer_and_support_match(self):
        a,rgb=self.fixture();h,w=a.shape
        plate=np.full((180,190,3),193,np.uint8)
        layer=([25,30,25+w,30+h],a,rgb,(25+w/2,30+h/2))
        entries=[dict(id='a',paste_scale=150)]
        legacy,pos=compose(plate,{'a':layer},entries)
        x,y,u,v=pos['a'][0]
        olda=cv.resize(a,(u-x,v-y),interpolation=cv.INTER_LINEAR)
        oldpm=cv.resize(a[...,None]*rgb,(u-x,v-y),interpolation=cv.INTER_LINEAR)
        patch=np.rint(193*(1-olda[...,None])+oldpm).astype(np.uint8)
        np.testing.assert_array_equal(legacy[y:v,x:u],patch)
        entries[0]['resample_revision']=1
        new,pos=compose(plate,{'a':layer},entries)
        self.assertFalse(np.array_equal(legacy,new))
        mask=np.zeros(plate.shape[:2],bool);mark_placement(mask,layer,entries[0])
        self.assertEqual(np.count_nonzero(mask),pos['a'][1])
        np.testing.assert_array_equal(new[~mask],plate[~mask])
        # Scale changes always re-render from the same archived layer; the
        # returned native-size result cannot inherit previous interpolation.
        native,_=compose(plate,{'a':layer},[dict(id='a',paste_scale=100)])
        for scale in (50,160,75,125,100):
            frame,_=compose(plate,{'a':layer},[dict(id='a',paste_scale=scale,resample_revision=1)])
        np.testing.assert_array_equal(frame,native)
        # RGBA transparent export must preserve the exact alpha witness.
        rgba,_=compose(np.zeros((*plate.shape[:2],4),np.uint8),{'a':layer},entries)
        self.assertFalse(np.any(rgba[...,3][~mask]))
        np.testing.assert_array_equal(rgba[y:v,x:u,3],np.rint(resize_alpha(a,(u-x,v-y),150)*255).astype(np.uint8))
    def test_single_pixel_dimensions(self):
        for h,w in ((1,1),(1,4),(4,1)):
            a=np.linspace(0,1,h*w,dtype=np.float32).reshape(h,w)
            c=np.full((h,w,3),128,np.uint8)
            target=(max(1,round(w*1.6)),max(1,round(h*1.6)))
            x,pm=resize_ink(a,c,target,160)
            self.assertEqual(x.shape,(target[1],target[0]))
            self.assertTrue(np.all(pm>=0))

if __name__=='__main__':unittest.main()
