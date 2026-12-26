"""Inner-only enhancement of a verified white-faced glyph."""
import unittest
import cv2 as cv
import numpy as np
from manga_hd_transfer.roundtrip_ink_palette import outlined_face_inner_stroke
from manga_hd_transfer.roundtrip_full_sheet import prepare

class NestedKeylineTest(unittest.TestCase):
    def test_scale_aware_counter_and_independent_disable(self):
        for scale in (1,2,3):
            g=np.zeros((90*scale,100*scale),np.float32)
            # Closed outer keyline, white face, then a thick nested black ring.
            cv.rectangle(g,(10*scale,10*scale),(86*scale,76*scale),1,3*scale)
            cv.rectangle(g,(28*scale,29*scale),(67*scale,58*scale),1,5*scale)
            face=np.zeros_like(g)
            cv.rectangle(face,(12*scale,12*scale),(84*scale,74*scale),1,-1)
            cv.rectangle(face,(25*scale,26*scale),(70*scale,61*scale),0,-1)
            rgb=np.zeros((*g.shape,3),np.uint8); permit=np.ones_like(g,bool)
            m=outlined_face_inner_stroke(g,rgb,face>0,permit)
            self.assertGreater(m.sum(),0)
            self.assertFalse(np.any(m[g>=.52]))
            self.assertFalse(np.any(m[face>0]))
            self.assertEqual(m[43*scale,47*scale],0)
            self.assertEqual(m[0,0],0)
            self.assertEqual(outlined_face_inner_stroke(g,rgb,face>0,permit,width=0).sum(),0)
            self.assertEqual(outlined_face_inner_stroke(g,rgb,face>0,~permit).sum(),0)
            # Measurable full-opacity neighboring edge, proportional to scale.
            mid=43*scale
            self.assertGreaterEqual(int((m[mid]>=.95).sum()),2*scale)
    def test_end_to_end_realistic_nested_glyph(self):
        p=np.full((180,220,3),63,np.uint8)
        d=np.full_like(p,255)
        cv.rectangle(d,(20,20),(190,150),0,6)
        cv.rectangle(d,(57,50),(149,118),0,9)
        cv.rectangle(d,(79,70),(126,98),0,5)
        r=dict(id='sfx',bbox_xyxy=[12,12,200,160],export_kind='tight_sfx')
        old=prepare(p,d,[r],[dict(id='sfx',white_outline_px=0)])
        new=prepare(p,d,[r],[])
        self.assertGreater(new['direct_outline_pixels'].get('sfx',0),0)
        self.assertTrue(np.array_equal(p,new['cleaned']))
        ink=d[:,:,0]==0
        np.testing.assert_array_equal(new['direct_rgb'][ink],old['direct_rgb'][ink])
        off=prepare(p,d,[r],[dict(id='sfx',white_outline_px=0)])
        np.testing.assert_array_equal(old['direct_alpha'],off['direct_alpha'])
if __name__=='__main__':unittest.main()
