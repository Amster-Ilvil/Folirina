"""Merged thin frame and thick outlined glyph, and detached thick stroke."""
import unittest
import cv2 as cv
import numpy as np
from manga_hd_transfer.roundtrip_full_sheet import prepare,white_matte,UNASSIGNED
from manga_hd_transfer.roundtrip_lettering_defaults import opaque_white_faces,recover_crossing_white_faces
from manga_hd_transfer.roundtrip_lettering_topology import source_containers,structural_rims

def opaque(p,x,y):
    return p['direct_alpha'][y,x]>=.99 and p['direct_rgb'][y,x].min()>=245

class CrossingFacesTest(unittest.TestCase):
    @staticmethod
    def fixture(scale=1.,quality=100):
        d=np.full((320,400,3),255,np.uint8)
        # Thin source balloon contour joins two outlined glyph chambers.
        # An extra row of solid marks provides paper/structure evidence.
        cv.rectangle(d,(28,28),(209,274),(0,0,0),2)
        for y in (62,105,150,198,239):
            cv.rectangle(d,(60,y),(83,y+12),(0,0,0),-1)
        cv.rectangle(d,(196,92),(283,207),(0,0,0),6)
        cv.line(d,(196,148),(283,148),(0,0,0),6)
        cv.rectangle(d,(227,168),(249,186),(0,0,0),-1)
        if scale!=1:d=cv.resize(d,None,fx=scale,fy=scale,interpolation=cv.INTER_LINEAR)
        if quality<100:
            _,q=cv.imencode('.jpg',d,[cv.IMWRITE_JPEG_QUALITY,quality]);d=cv.imdecode(q,cv.IMREAD_COLOR)
        def q(x,y):return (round(x*scale),round(y*scale))
        poly=[q(28,28),q(209,28),q(209,274),q(28,274)]
        x,y=q(60,58);u,v=q(90,258)
        region=dict(id='bubble',bbox_xyxy=[x,y,u,v],export_kind='koharu_bubble',export_outline=poly)
        return d,region,q
    def test_crossed_outline_and_frame_remain_separate(self):
        for scale,quality in ((.85,84),(1,100),(1.25,86)):
            d,r,q=self.fixture(scale,quality)
            with self.subTest(scale=scale):
                result=prepare(np.full_like(d,63),d,[r],[])
                for xy in ((240,116),(260,175),(270,190)):
                    x,y=q(*xy);self.assertTrue(opaque(result,x,y),xy)
                # Closed white paper not swallowed; black divider and
                # internal stroke remain black, not treated as the face.
                for xy in ((110,100),(110,210)):
                    x,y=q(*xy);self.assertLess(result['direct_alpha'][y,x],.16,xy)
                x,y=q(209,65);self.assertLess(result['direct_alpha'][y,x],.16)
                for xy in ((240,148),(237,178)):
                    x,y=q(*xy);self.assertGreater(result['direct_alpha'][y,x],.8)
                    self.assertLess(result['direct_rgb'][y,x].max(),75)
                np.testing.assert_array_equal(result['cleaned'],np.full_like(d,63))
    def test_capsule_white_stroke_near_verified_peer_only(self):
        d=np.full((210,330,3),255,np.uint8)
        # Peer with two closed outlined chambers.
        cv.rectangle(d,(35,24),(145,120),0,5)
        cv.line(d,(35,72),(145,72),0,5)
        # Thick, detached rounded outlines. Same geometry, but only the
        # first has nearby verified white strokes.
        for x,y in ((90,142),(245,145)):
            cv.line(d,(x-21,y),(x+21,y),0,23)
            cv.line(d,(x-21,y),(x+21,y),(255,255,255),11)
        result=prepare(np.full_like(d,63),d,[],[])
        self.assertTrue(opaque(result,90,142))
        self.assertFalse(opaque(result,245,145))
        self.assertLess(result['direct_rgb'][142,59].max(),75)
        self.assertGreater(result['direct_alpha'][142,59],.8)
    def test_open_shape_not_filled_and_rgba_unmodified(self):
        d=np.full((180,240,3),255,np.uint8)
        cv.rectangle(d,(24,17),(150,145),0,5)
        d[13:23,70:93]=255
        r=dict(id='manual',bbox_xyxy=[8,5,170,165],export_kind='tight_sfx')
        p=prepare(np.full_like(d,63),d,[r],[])
        self.assertFalse(opaque(p,90,90))
        rgba=np.dstack((d,np.zeros(d.shape[:2],np.uint8)))
        rgba[25:90,90:95,3]=255
        p=prepare(np.full_like(d,63),rgba,[r],[])
        self.assertEqual(p['direct_alpha'][90,100],0.)

if __name__=='__main__':
    unittest.main()
