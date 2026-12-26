"""Verified white backing must not depend on source detection coverage."""
import unittest
import cv2 as cv
import numpy as np

from manga_hd_transfer.roundtrip_full_sheet import prepare, UNASSIGNED
from manga_hd_transfer.roundtrip_lettering_defaults import opaque_white_faces, atomic_face_owners


class UnassignedWhiteFaceTest(unittest.TestCase):
    @staticmethod
    def scene(scale=1., rotation=0, quality=100):
        # Two independent outlined letters outside a third, ordinary dialogue
        # zone. These abstract shapes contain real internal black strokes.
        a=np.full((320,420,3),255,np.uint8)
        cv.rectangle(a,(24,35),(125,174),(0,0,0),4)
        cv.line(a,(24,86),(125,86),(0,0,0),4)
        cv.rectangle(a,(60,116),(86,148),(0,0,0),3)
        cv.rectangle(a,(175,105),(263,202),(0,0,0),5)
        cv.line(a,(175,151),(263,151),(0,0,0),4)
        cv.rectangle(a,(300,30),(400,190),(0,0,0),3)
        for y in range(50,170,25):
            cv.rectangle(a,(340,y),(359,y+10),(0,0,0),-1)
        # Isolated ordinary solid stroke must remain original, not white.
        cv.rectangle(a,(175,240),(197,275),(0,0,0),-1)
        a=np.pad(a,((40,40),(40,40),(0,0)),constant_values=255)
        if scale!=1:
            a=cv.resize(a,None,fx=scale,fy=scale,interpolation=cv.INTER_LINEAR)
        h,w=a.shape[:2]
        matrix=cv.getRotationMatrix2D((w/2,h/2),rotation,1.)
        a=cv.warpAffine(a,matrix,(w,h),borderValue=(255,255,255))
        if quality<100:
            _,jpg=cv.imencode('.jpg',a,[cv.IMWRITE_JPEG_QUALITY,quality])
            a=cv.imdecode(jpg,cv.IMREAD_COLOR)
        def point(x,y):
            return tuple(np.rint(matrix @ np.array([(x+40)*scale,(y+40)*scale,1.])).astype(int))
        poly=[point(x,y) for x,y in [(300,30),(400,30),(400,190),(300,190)]]
        xs,ys=zip(*poly)
        region=dict(id='bubble',bbox_xyxy=[min(xs),min(ys),max(xs),max(ys)],export_kind='koharu_bubble',export_outline=poly)
        return a,point,region

    def test_outside_box_confirmed_white_face_remains_whole(self):
        for scale,rotation,quality in ((.8,-9,83),(1.,0,100),(1.3,12,85)):
            with self.subTest(scale=scale,rotation=rotation):
                donor,point,region=self.scene(scale,rotation,quality)
                p=prepare(np.full_like(donor,75),donor,[region],[])
                alpha,rgb=p['direct_alpha'],p['direct_rgb']
                for x,y in ((46,55),(105,132),(205,126),(210,176)):
                    u,v=point(x,y)
                    self.assertEqual(alpha[v,u],1.)
                    np.testing.assert_array_equal(rgb[v,u],[255,255,255])
                for x,y in ((24,65),(60,127),(175,126),(185,260)):
                    u,v=point(x,y)
                    self.assertGreater(alpha[v,u],.82)
                    self.assertLess(rgb[v,u].max(),75)
                for x,y in ((280,20),(320,110),(380,132)):
                    u,v=point(x,y)
                    self.assertLess(alpha[v,u],.15)
                self.assertGreater(p['direct_fill_pixels'][UNASSIGNED],1000)

    def test_no_detector_still_renders_verified_keyline(self):
        donor,point,_=self.scene()
        p=prepare(np.full_like(donor,75),donor,[],[])
        x,y=point(46,55)
        self.assertEqual(p['direct_alpha'][y,x],1.)
        self.assertGreater(p['direct_fill_pixels'][UNASSIGNED],1000)

    def test_orphan_rim_requires_real_ink_and_does_not_override_locked_owner(self):
        groups=np.zeros((20,30),np.int32)
        groups[4:16,4:25]=1
        ink=np.zeros_like(groups)
        ink[3:17,3:26]=9
        ink[groups>0]=0
        strong=np.where(ink,.95,0).astype(np.float32)
        weak=np.where(ink,.30,0).astype(np.float32)
        empty=np.zeros_like(ink,bool)
        self.assertTrue(np.all(atomic_face_owners(groups,ink,strong,empty,9)[groups>0]==9))
        self.assertFalse(np.any(atomic_face_owners(groups,ink,weak,empty,9)))
        ink[3,7:11]=2
        # A user-pinned competing outline may not be silently claimed.
        owner=atomic_face_owners(groups,ink,strong,empty,9,protected_owners=(2,))
        # Foreign strokes remain protected even if not part of fill; if
        # they are inside the chamber the result must defer atomically.
        ink[5,5]=2
        strong[5,5]=.95
        owner=atomic_face_owners(groups,ink,strong,empty,9,protected_owners=(2,))
        self.assertFalse(np.any(owner[groups>0]))

    def test_intentional_rgba_is_not_inferred_as_flat_white(self):
        donor=np.zeros((80,100,4),np.uint8)
        cv.rectangle(donor,(15,12),(70,66),(0,0,0,255),3)
        p=prepare(np.full((80,100,3),75,np.uint8),donor,[],[])
        self.assertEqual(p['direct_alpha'][35,35],0.)
        self.assertEqual(p['direct_alpha'][12,35],1.)

if __name__=='__main__':
    unittest.main()
