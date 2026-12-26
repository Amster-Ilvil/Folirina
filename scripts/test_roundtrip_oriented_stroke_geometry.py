"""Rotation-independent attachment-free glyph topology regression."""
import unittest
import cv2 as cv
import numpy as np

from manga_hd_transfer.roundtrip_ink_palette import contrast_ring, style_rgba, connected_text_backing
from manga_hd_transfer.roundtrip_stroke_geometry import oriented_extent, opposing_channel_mask


def rotate(mask, angle):
    h,w=mask.shape
    t=cv.getRotationMatrix2D((w/2,h/2),angle,1.)
    return cv.warpAffine(np.uint8(mask), t, (w,h), flags=cv.INTER_NEAREST)>0


class OrientedStrokeGeometryTest(unittest.TestCase):
    def test_rotated_parallel_strokes_keep_open_channels_and_white_both_sides(self):
        g=np.zeros((144,144),np.uint8)
        channel=np.zeros_like(g);edge=np.zeros_like(g)
        for y in (52,64,76):
            g[y:y+3,45:100]=1
            edge[y-2,51:94]=1;edge[y+4,51:94]=1
        channel[59:61,53:92]=1;channel[71:73,53:92]=1
        for angle in range(0,180,15):
            with self.subTest(angle=angle):
                m,c,e=[rotate(x,angle) for x in (g,channel,edge)]
                r=contrast_ring(m,np.ones_like(m),8)
                self.assertGreaterEqual(np.mean(r[c]<.1),.49)
                self.assertGreaterEqual(np.mean(r[e]>.8),.95)
                self.assertTrue(np.all(r[m]==1))
                # No RGB change to any original opaque source pigment.
                rgb=np.zeros((*m.shape,3),np.uint8);rgb[m]=[21,54,111]
                a,cl=style_rgba(rgb,m.astype(np.float32),rgb,
                    {'contrast':'adaptive','sides':'both'},8,np.ones_like(m))
                np.testing.assert_array_equal(cl[m],rgb[m])
                np.testing.assert_array_equal(a[m],1)

    def test_open_channel_in_one_connected_ink_component(self):
        # Opposing walls belong to the SAME component, so component labels
        # alone or a horizontal/vertical glyph-box rule cannot solve this.
        g=np.zeros((144,144),np.uint8)
        c=np.zeros_like(g);e=np.zeros_like(g)
        g[35:112,50:54]=1;g[35:112,64:68]=1;g[108:112,50:68]=1
        c[47:96,58:60]=1;e[47:96,55:57]=1
        for angle in range(0,180,15):
            with self.subTest(angle=angle):
                m,k,leg=[rotate(x,angle) for x in (g,c,e)]
                self.assertEqual(cv.connectedComponents(np.uint8(m),connectivity=8)[0],2)
                r=contrast_ring(m,np.ones_like(m),8)
                self.assertGreater(np.mean(r[k]<.1),.59)
                self.assertGreater(np.mean(r[leg]>.8),.95)
                # Restoring an internal transparent stripe isn't sufficient:
                # the true open mouth must stay connected to outside after
                # the added white outline, including rotated pixel grids.
                empty=np.pad(np.uint8(~(m|(r>.01))),1,constant_values=1)
                cv.floodFill(empty,None,(0,0),2,flags=4)
                exterior=empty[1:-1,1:-1]==2
                seam=k&(r<=.01)
                self.assertTrue(seam.any())
                self.assertTrue(exterior[seam].all())

    def test_convex_ink_does_not_get_false_seams_or_paper_backing(self):
        g=np.zeros((100,100),np.uint8)
        cv.circle(g,(50,50),20,1,-1)
        m=g>0
        permit=np.ones_like(m);permit[:,:30]=False
        r=contrast_ring(m,permit,8)
        seam=opposing_channel_mask(m,(r>0)&permit&~m,8)
        self.assertFalse(seam.any())
        self.assertFalse(r[:,:30].any())
        self.assertTrue(np.all(r[m&permit]==1))

    def test_pale_components_do_not_lose_outline_next_to_opaque_ink(self):
        alpha=np.zeros((110,160),np.float32)
        alpha[20:50,15:35]=1
        alpha[34:37,80:128]=.25
        rgb=np.zeros((*alpha.shape,3),np.uint8)
        rgb[20:50,15:35]=[18,29,41]
        rgb[34:37,80:128]=[36,115,180]
        permit=np.ones_like(alpha,bool)
        a,c=style_rgba(rgb,alpha,rgb,{'contrast':'adaptive','sides':'both'},8,permit)
        # Distinct light-colored ink is entitled to the same visible outline
        # as a black glyph; distance to the OTHER dark word is immaterial.
        self.assertGreater(np.mean(a[32,87:120]),.95)
        self.assertGreater(np.mean(a[38,87:120]),.95)
        np.testing.assert_array_equal(c[32,87:120],255)
        np.testing.assert_array_equal(c[alpha==1],rgb[alpha==1])
        self.assertFalse(a[:,145:].any())
        # Block mode must include the same accepted light-colored component,
        # without using its whole detection rectangle or stretching the white
        # area to the unrelated dark word.
        block=connected_text_backing(alpha>.14,permit,8,solid=alpha>=.52)
        self.assertTrue(np.all(block[34:37,80:128]==1))
        self.assertFalse(block[:,40:75].any())
        self.assertFalse(block[:,128:].any())


    def test_orientation_extent_tracks_stroke_and_not_page_axes(self):
        g=np.zeros((144,144),np.uint8);g[70:73,45:100]=1
        for angle in range(0,180,15):
            major,minor=oriented_extent(rotate(g,angle))
            self.assertGreater(major,52)
            self.assertLess(minor,5)
            self.assertGreater(major/minor,10)

if __name__=='__main__':unittest.main()
