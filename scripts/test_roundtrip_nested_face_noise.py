"""Small raster cavities in internal dark strokes cannot invalidate a real white face."""
import unittest
import cv2 as cv
import numpy as np
from manga_hd_transfer.roundtrip_full_sheet import prepare
from manga_hd_transfer.roundtrip_lettering_defaults import opaque_white_faces


class NestedFaceNoiseTest(unittest.TestCase):
    def fixture(self, scale, three_outlined=False, quality=90):
        q=lambda a: round(a*scale)
        d=np.full((q(210),q(200),3),255,np.uint8)
        def rect(a,b,c):
            cv.rectangle(d,tuple(map(q,a)),tuple(map(q,b)),(c,)*3,-1)
        # Broad, thin-walled face shares its outer silhouette with a small
        # detached-looking stroke. Three dark inner islands are present.
        rect((40,20),(170,180),0);rect((44,24),(166,176),255)
        rect((14,79),(42,105),0);rect((18,83),(38,101),255)
        rect((63,38),(98,67),0);rect((69,44),(92,61),255)
        rect((65,84),(100,115),0);rect((71,90),(94,109),255)
        rect((111,76),(123,106),0)
        # Four little pixel holes on the same island are not evidence of
        # independent printed glyphs inside a container.
        for i in range(4):
            rect((116,79+i*5),(117,80+i*5),255)
        if three_outlined:
            rect((114,79),(120,103),255)
        if quality<100:
            _,raw=cv.imencode('.jpg',d,[cv.IMWRITE_JPEG_QUALITY,quality])
            d=cv.imdecode(raw,cv.IMREAD_COLOR)
        return d,q

    def test_nested_noise_does_not_cancel_white_body(self):
        for scale,quality in ((.75,90),(1,100),(1.5,85),(2,90)):
            with self.subTest(scale=scale,quality=quality):
                d,q=self.fixture(scale,quality=quality)
                base=np.full_like(d,135); original=d.copy()
                faces=opaque_white_faces(d)
                self.assertTrue(faces[q(148),q(145)])
                self.assertTrue(faces[q(93),q(28)])
                # True counters and internal dark strokes are not white backing.
                self.assertFalse(faces[q(50),q(80)])
                region=[dict(id='outlined',bbox_xyxy=[q(8),q(14),q(180),q(190)],
                             export_kind='tight_sfx')]
                for mode in ('auto','white','hollow'):
                    render=prepare(base,d,region,[dict(id='outlined',ink_fill=mode,white_outline_px=0)])
                    a=render['direct_alpha']; rgb=render['direct_rgb']
                    for y,x in ((148,145),(93,28)):
                        self.assertGreaterEqual(a[q(y),q(x)],.99) if mode!='hollow' else self.assertLess(a[q(y),q(x)],.05)
                        if mode!='hollow':self.assertGreaterEqual(rgb[q(y),q(x)].min(),245)
                    self.assertLess(rgb[q(39),q(70)].max(),35)
                    if mode=='auto':
                        self.assertLess(a[q(50),q(80)],.05)
                    np.testing.assert_array_equal(render['cleaned'],base)
                np.testing.assert_array_equal(d,original)

    def test_three_independent_outlined_islands_still_reject_paper(self):
        for scale in (.75,1,1.5,2):
            with self.subTest(scale=scale):
                d,q=self.fixture(scale,three_outlined=True)
                faces=opaque_white_faces(d)
                # Real independent outlined objects in the cavity remain
                # evidence of paper, rather than a single broad glyph face.
                self.assertFalse(faces[q(148),q(145)])
                self.assertFalse(faces[q(52),q(80)])  # nested object is separate, not body

if __name__=='__main__':unittest.main()
