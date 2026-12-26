"""Regression: filling a chamber must never paint over its outline or nested ink."""
import unittest
import cv2 as cv
import numpy as np
from manga_hd_transfer.roundtrip_full_sheet import prepare
from manga_hd_transfer.roundtrip_ink_palette import style_rgba
from manga_hd_transfer.roundtrip_full_sheet import white_matte


class StrokePreservationTest(unittest.TestCase):
    def test_thin_outline_internal_counter_grid_all_fill_styles(self):
        # Self-contained synthetic outlined letter, nested disconnected black
        # dividers with white pockets, and an independent solid glyph.
        donor=np.full((190,260,3),255,np.uint8)
        cv.rectangle(donor,(18,18),(160,144),(0,0,0),4)
        cv.line(donor,(18,51),(160,51),(0,0,0),4)
        for x in (49,88,127):
            cv.rectangle(donor,(x-10,78),(x+10,111),(0,0,0),3)
            cv.line(donor,(x-10,95),(x+10,95),(0,0,0),3)
        cv.rectangle(donor,(190,50),(216,118),(0,0,0),-1)
        donor=np.pad(donor,((45,45),(45,45),(0,0)),constant_values=255)
        # All four types of style use the same layer renderer. Inner dark
        # topology must survive regardless of manual/automatic fill.
        styles=[
            {},
            dict(ink_fill='white'),
            dict(ink_fill='solid_white'),
            dict(ink_fill='white',ink_face='white_rim',white_outline_px=3),
            dict(ink_fill='auto',ink_face='white_rim',white_outline_px=3),
            dict(ink_fill='hollow',ink_face='white_rim',white_outline_px=3),
            dict(ink_fill='hollow',ink_face='white',white_outline_px=2),
            dict(ink_fill='solid_white',ink_face='white',white_outline_px=2),
            dict(ink_fill='white',ink_palette={'face':'#CB7A3F','counter':'#FFFFFF',
                 'outline':'#FFFFFF','sides':'both'},white_outline_px=3),
        ]
        for size in (.7,1.0,1.35):
            im=cv.resize(donor,None,fx=size,fy=size,interpolation=cv.INTER_LINEAR)
            h,w=im.shape[:2]
            for rotation in (-13,0,17):
                matrix=cv.getRotationMatrix2D((w/2,h/2),rotation,1.)
                rotated=cv.warpAffine(im,matrix,(w,h),borderValue=(255,255,255))
                _, encoded=cv.imencode('.jpg',rotated,[cv.IMWRITE_JPEG_QUALITY,84])
                rotated=cv.imdecode(encoded,cv.IMREAD_COLOR)
                # Map ground-truth outline and enclosed dark strokes away
                # from the separate solid mark and page edge.
                outlined=np.zeros(donor.shape[:2],np.uint8)
                outlined[:,:215]=(donor[:,:215].max(2)<30)
                outline=cv.resize(outlined,(w,h),interpolation=cv.INTER_NEAREST)
                outline=cv.warpAffine(outline,matrix,(w,h),flags=cv.INTER_NEAREST)>0
                core=outline&(rotated.max(2)<25)
                # Ground truth upper chamber center (large and unambiguous).
                xy=matrix @ np.array([120*size,79*size,1.])
                x,y=np.rint(xy).astype(int)
                for style in styles:
                    with self.subTest(scale=size,rotation=rotation,style=style):
                        p=prepare(np.full_like(rotated,40),rotated,
                                  [dict(id='g',bbox_xyxy=[0,0,w,h],export_kind='tight_sfx')],
                                  [dict(id='g',**style)])
                        a=p['direct_alpha'];rgb=p['direct_rgb']
                        self.assertGreater(int(core.sum()),100)
                        self.assertTrue(np.all(a[core]>=.90))
                        self.assertTrue(np.all(rgb[core].max(1)<70))
                        if style.get('ink_fill')=='hollow':
                            self.assertLess(a[y,x],.08)
                        else:
                            self.assertEqual(a[y,x],1.)
                            expected=[203,122,63] if 'ink_palette' in style else [255]*3
                            np.testing.assert_array_equal(rgb[y,x],expected)
                        # The unrelated clean background must remain unfilled.
                        self.assertLess(a[2,2],.15)

    def test_white_rim_solid_glyph_keeps_legible_keyline(self):
        img=np.full((76,76,3),255,np.uint8)
        cv.rectangle(img,(24,10),(43,65),(0,0,0),-1)
        result=prepare(np.zeros_like(img),img,[dict(id='a',bbox_xyxy=[10,5,60,70])],
                       [dict(id='a',ink_face='white_rim',ink_fill='auto',white_outline_px=2)])
        self.assertEqual(result['direct_alpha'][30,24],1.)
        self.assertLess(result['direct_rgb'][30,24].max(),160)
        self.assertEqual(result['direct_rgb'][30,32].min(),255)

    def test_counter_palette_is_a_backing_even_for_weak_original_pigment(self):
        donor=np.full((25,25,3),255,np.uint8)
        donor[5:20,5:20]=190
        donor[9:16,9:16]=0
        rgb,a=white_matte(donor)
        pocket=np.zeros(a.shape,bool);pocket[5:20,5:20]=True
        aa,color=style_rgba(donor,a,rgb,{'counter':'#FFCC55'},0,np.ones(a.shape,bool),
                            counter_mask=pocket)
        self.assertTrue(np.all(color[9:16,9:16]==0))
        self.assertTrue(np.all(aa[9:16,9:16]==1))
        # A weak anti-aliased donor pixel is not overwritten by counter color.
        self.assertLess(color[5,5,0],255)

if __name__=='__main__':
    unittest.main()
