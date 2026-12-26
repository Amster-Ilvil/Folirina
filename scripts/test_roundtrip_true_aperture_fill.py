"""White body fill must not turn true apertures in an outlined glyph white."""
import unittest
import cv2 as cv
import numpy as np
from manga_hd_transfer.roundtrip_full_sheet import prepare
from manga_hd_transfer.roundtrip_lettering_defaults import (
    opaque_white_faces,explicit_white_topology,verified_outline_apertures)


class TrueApertureFillTest(unittest.TestCase):
    @staticmethod
    def fixture():
        d=np.full((260,350,3),255,np.uint8)
        # Concave compound outline with three *nested* negative spaces.
        outer=np.array([[30,35],[90,35],[90,18],[140,18],[140,43],[214,43],
                        [214,91],[170,91],[170,151],[240,151],[240,184],
                        [161,184],[161,217],[105,217],[105,171],[30,171]],np.int32)
        m=cv.fillPoly(np.zeros(d.shape[:2],np.uint8),[outer],1)
        d[m>0]=0
        inside=cv.erode(m,cv.getStructuringElement(cv.MORPH_ELLIPSE,(11,11)))>0
        d[inside]=255
        for a,b in (((48,51),(68,126)),((113,53),(145,82)),((117,122),(148,153))):
            cv.rectangle(d,a,b,0,5)
        cv.rectangle(d,(178,104),(225,137),0,5)
        # Ordinary thick solid glyph; explicit solid-white can still fill
        # its genuinely enclosed letter holes when requested.
        cv.rectangle(d,(265,55),(329,165),0,-1)
        cv.rectangle(d,(286,78),(308,98),(255,255,255),-1)
        cv.rectangle(d,(286,122),(308,142),(255,255,255),-1)
        return d

    def test_white_body_preserves_real_outlined_negative_space_at_scale(self):
        donor=self.fixture()
        # All decisions are based on original stroke topology; vary scale,
        # angle and JPEG contamination without character or page identity.
        for scale in (.8,1.,1.4):
            for angle in (-11,0,17):
                xy=cv.getRotationMatrix2D((175,130),angle,scale)
                xy[:,2]+=[100,100]
                im=cv.warpAffine(donor,xy,(550,450),borderValue=(255,255,255))
                _,buf=cv.imencode('.jpg',im,[cv.IMWRITE_JPEG_QUALITY,88])
                im=cv.imdecode(buf,cv.IMREAD_COLOR)
                def pt(x,y):
                    u,v=np.rint(xy @ np.array([x,y,1.])).astype(int)
                    return v,u
                body=pt(99,94)
                holes=[pt(58,88),pt(129,67),pt(130,137)]
                still_dark=[pt(58,51),pt(129,53),pt(130,122)]
                face=opaque_white_faces(im)
                protected=verified_outline_apertures(im,face)
                self.assertTrue(face[body])
                self.assertTrue(all(protected[p] for p in holes))
                explicit=explicit_white_topology(im,automatic_faces=face)
                self.assertTrue(all(not explicit[p] for p in holes))
                h,w=im.shape[:2]
                def bounds(x1,y1,x2,y2):
                    points=np.array([[x1,y1,1.],[x2,y1,1.],[x2,y2,1.],[x1,y2,1.]]) @ xy.T
                    l,t=np.floor(points.min(0)).astype(int)
                    r,b=np.ceil(points.max(0)).astype(int)
                    return list(map(int,[max(0,l),max(0,t),min(w,r),min(h,b)]))
                regions=[dict(id='word',bbox_xyxy=bounds(19,10,245,225),export_kind='tight_sfx'),
                         dict(id='solid',bbox_xyxy=bounds(260,48,336,172),export_kind='tight_sfx')]
                for mode in ('auto','white','solid_white','hollow'):
                    with self.subTest(scale=scale,angle=angle,mode=mode):
                        p=prepare(np.full_like(im,135),im,regions,
                                  [dict(id=k,ink_fill=mode,white_outline_px=0) for k in ('word','solid')])
                        a,c=p['direct_alpha'],p['direct_rgb']
                        self.assertTrue(all(a[x]<.10 for x in holes))
                        if mode=='hollow':self.assertLess(a[body],.1)
                        else:
                            self.assertGreaterEqual(a[body],.99)
                            self.assertTrue(np.all(c[body]>=245))
                        self.assertTrue(all(a[x]>.9 and c[x].max()<35 for x in still_dark))
                        if mode=='solid_white':
                            self.assertGreaterEqual(a[pt(297,88)],.99)
                            self.assertTrue(np.all(c[pt(297,88)]>=245))

if __name__=='__main__':unittest.main()
