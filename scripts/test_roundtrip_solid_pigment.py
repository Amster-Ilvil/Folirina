"""Protect real white gaps in chromatic solid lettering, without page rules."""
import unittest
import cv2 as cv
import numpy as np
from manga_hd_transfer.roundtrip_solid_pigment import protect_solid_black_negative_space


class SolidPigmentNegativeSpaceTest(unittest.TestCase):
    def fixture(self):
        d=np.full((135,240,3),255,np.uint8)
        faces=np.zeros(d.shape[:2],np.uint8)
        # Same connected piece of colored solid ink: a strong source-color
        # chamber plus a different purely white enclosed inter-stroke gap.
        cv.rectangle(d,(12,18),(108,110),(78,117,92),-1)
        cv.rectangle(d,(20,26),(67,102),(176,198,183),-1)
        cv.rectangle(faces,(20,26),(67,102),1,-1)
        gap=np.zeros_like(faces)
        cv.fillPoly(gap,[np.array([(73,35),(101,65),(75,94)],np.int32)],1)
        d[gap>0]=[249,251,250]
        faces[gap>0]=1
        # A true white-faced glyph sharing the selected group, but a separate
        # source component: do not reject its independently verified face.
        cv.rectangle(d,(134,18),(205,108),(20,20,20),-1)
        cv.rectangle(d,(142,26),(197,100),(255,255,255),-1)
        separate=np.zeros_like(faces)
        cv.rectangle(separate,(142,26),(197,100),1,-1)
        faces[separate>0]=1
        a=(255-d.min(axis=2).astype(np.float32))/255.
        return d, faces>0, (a>0), a, gap>0, separate>0

    def test_connected_colored_body_protects_weak_neutral_sibling(self):
        d,faces,owned,a,gap,separate=self.fixture()
        old=faces.copy(); original=d.copy()
        r=protect_solid_black_negative_space(faces,owned,a,d)
        self.assertTrue(np.all(r[26:103,20:68]))
        self.assertFalse(np.any(r[gap]))
        self.assertTrue(np.all(r[separate]))
        np.testing.assert_array_equal(faces,old)
        np.testing.assert_array_equal(d,original)

    def test_colored_outline_only_is_not_solid_color_witness(self):
        # A colored outline may itself enclose a deliberately white body.
        d=np.full((101,132,3),255,np.uint8)
        cv.rectangle(d,(10,10),(121,90),(75,120,85),-1)
        cv.rectangle(d,(16,16),(115,84),(255,255,255),-1)
        face=np.zeros(d.shape[:2],bool);face[16:85,16:116]=True
        a=(255-d.min(axis=2).astype(np.float32))/255.
        r=protect_solid_black_negative_space(face,a>0,a,d)
        np.testing.assert_array_equal(r,face)

    def test_color_evidence_does_not_leak_across_independent_masks(self):
        d,faces,owned,a,gap,separate=self.fixture()
        # Different independent selected layer: no chromatic solid witness
        # may leak from the other owner's stroke, even on one page.
        owned[:,:120]=False
        r=protect_solid_black_negative_space(faces,owned,a,d)
        self.assertTrue(np.all(r[separate]))
        self.assertTrue(np.all(r[gap]))

if __name__=='__main__':unittest.main()
