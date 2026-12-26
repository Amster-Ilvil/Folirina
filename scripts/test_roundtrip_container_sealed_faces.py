"""White ink chambers are not white spaces closed by a thin balloon rim."""
import unittest
import cv2 as cv
import numpy as np
from manga_hd_transfer.roundtrip_full_sheet import prepare
from manga_hd_transfer.roundtrip_lettering_defaults import opaque_white_faces
from manga_hd_transfer.roundtrip_lettering_topology import prune_container_sealed_faces,text_only_donor

class ContainerSealedFaceTest(unittest.TestCase):
    def fixture(self,scale,quality=100):
        q=lambda n:round(n*scale)
        d=np.full((q(230),q(300),3),255,np.uint8)
        def line(a,b,t):cv.line(d,tuple(map(q,a)),tuple(map(q,b)),(0,0,0),max(1,q(t)))
        def rect(a,b,t):cv.rectangle(d,tuple(map(q,a)),tuple(map(q,b)),(0,0,0),max(1,q(t)))
        rect((55,35),(104,105),5);rect((130,35),(185,105),5)
        line((104,38),(130,38),6)
        line((20,105),(250,105),1)
        poly=np.array([(q(20),q(105)),(q(250),q(105)),(q(250),q(215)),(q(20),q(215))],np.int32)
        regions=[dict(id='glyph',bbox_xyxy=[q(45),q(24),q(193),q(112)],export_kind='tight_sfx'),
                 dict(id='bubble',bbox_xyxy=[q(35),q(132),q(60),q(195)],export_kind='koharu_bubble',
                      export_outline=poly.tolist())]
        if quality<100:
            _,b=cv.imencode('.jpg',d,[cv.IMWRITE_JPEG_QUALITY,quality]);d=cv.imdecode(b,cv.IMREAD_COLOR)
        return d,regions,poly,q
    def test_multiscale_false_white_gap_and_true_white_chambers(self):
        for scale,quality in ((.75,100),(1,90),(1.5,82),(2,100)):
            with self.subTest(scale=scale):
                d,r,poly,q=self.fixture(scale,quality)
                base=np.full_like(d,70);before=d.copy()
                g=cv.cvtColor(d,cv.COLOR_RGB2GRAY)
                f,gr=opaque_white_faces(d,containers=[(poly,cv.boundingRect(poly))],return_groups=True)
                self.assertTrue(f[q(70),q(116)])
                for edits in ([],[dict(id='glyph',ink_fill='white')],[dict(id='glyph',ink_fill='solid_white')]):
                    p=prepare(base,d,r,edits)
                    self.assertLess(p['direct_alpha'][q(70),q(116)],.05)
                    for x,y in ((76,65),(156,65)):
                        self.assertGreaterEqual(p['direct_alpha'][q(y),q(x)],.99)
                        self.assertGreaterEqual(p['direct_rgb'][q(y),q(x)].min(),245)
                    self.assertLess(p['direct_rgb'][q(35),q(76)].max(),35)
                    np.testing.assert_array_equal(p['cleaned'],base)
                np.testing.assert_array_equal(d,before)
                # Ordinary direct/selected preview also gets an opened donor.
                sanitized=text_only_donor(d,r,source=base)
                b=cv.cvtColor(sanitized,cv.COLOR_RGB2GRAY)<175
                free=np.pad(np.uint8(~b),1,constant_values=1)
                cv.floodFill(free,None,(0,0),2,flags=4)
                self.assertEqual(free[1+q(70),1+q(116)],2)
    def test_no_verified_guide_never_prunes_an_outline(self):
        d,r,poly,q=self.fixture(1.)
        g=cv.cvtColor(d,cv.COLOR_RGB2GRAY);a=(255-g).astype(np.float32)/255
        f,gr=opaque_white_faces(d,return_groups=True)
        actual,ids,false,seals,preserve=prune_container_sealed_faces(g,a,[],f,gr)
        np.testing.assert_array_equal(f,actual)
        self.assertFalse(false.any());self.assertFalse(seals.any())
if __name__=='__main__':unittest.main()
