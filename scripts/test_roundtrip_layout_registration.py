"""Uniform full-sheet correction from independent positions after complete redraw."""
import unittest
import cv2 as cv
import numpy as np
from manga_hd_transfer.roundtrip_full_sheet_registration import register_full_sheet_layout


class TextLayoutRegistrationTest(unittest.TestCase):
    page_size=(1000,1500)
    positions=np.array([
        (106,125),(465,180),(873,215),(235,385),
        (693,492),(887,600),(115,692),(468,792),
        (220,1040),(570,1162),(860,1192),(310,1372)
    ],float)

    def make_case(self,shape,scale,offset,positions=None,*,jitter=False):
        h,w=shape
        positions=self.positions if positions is None else np.asarray(positions,float)
        arr=np.full((h,w,3),255,np.uint8)
        for i,(x,y) in enumerate(positions):
            if jitter:
                x+=((i%3)-1)*2; y+=((i%5)-2)*1.5
            xx,yy=np.rint((np.array([x,y])-offset)/scale).astype(int)
            a,b=np.rint(np.array([20+(i%2)*2,25+(i%4)])/scale).astype(int)
            cv.rectangle(arr,(xx-a,yy-b),(xx+a,yy+b),(0,0,0),3)
            cv.line(arr,(xx-a//3,yy-b//2),(xx+a//3,yy+b//2),(0,0,0),3)
        rows=[dict(id=str(i), bbox_xyxy=[int(x-26),int(y-35),int(x+26),int(y+35)],
                    export_kind='tight_text') for i,(x,y) in enumerate(self.positions)]
        return arr,rows

    def assert_transform(self,shape,scale,offset):
        arr,rows=self.make_case(shape,scale,offset,jitter=True)
        fit=register_full_sheet_layout(self.page_size,arr,rows)
        self.assertIsNotNone(fit)
        self.assertAlmostEqual(scale,fit['scale'],delta=.004)
        self.assertAlmostEqual(offset[0],fit['tx'],delta=4.0)
        self.assertAlmostEqual(offset[1],fit['ty'],delta=4.0)
        self.assertLess(fit['new_error'],fit['old_error']*.4)
        self.assertGreaterEqual(fit['inlier_count'],10)
        self.assertEqual(fit['provenance'],'same_name_geometry_only')

    def test_horizontal_padding(self):
        self.assert_transform((1900,1320),.80,(-28,-10))

    def test_vertical_padding(self):
        self.assert_transform((2050,1250),.80,(0,-70))

    def test_offcenter_padding(self):
        self.assert_transform((1900,1360),.795,(-67,-8))

    def test_already_aspect_matched_and_blank_not_changed(self):
        arr,rows=self.make_case((1800,1200),5/6,(0,0))
        self.assertIsNone(register_full_sheet_layout(self.page_size,arr,rows))
        blank=np.full((1900,1320,3),255,np.uint8)
        self.assertIsNone(register_full_sheet_layout(self.page_size,blank,rows))

    def test_unrelated_layout_not_changed(self):
        # An unrelated page with similarly sized components, but their
        # relative positions differ. Don't force it into a convincing fit.
        rng=np.random.default_rng(612)
        for _ in range(5):
            pos=rng.uniform((75,80),(920,1420),(len(self.positions),2))
            arr,rows=self.make_case((1900,1320),.8,(-26,-8),positions=pos)
            self.assertIsNone(register_full_sheet_layout(self.page_size,arr,rows))

    def test_sufficient_independent_spread_and_same_name_white_only(self):
        arr,rows=self.make_case((1900,1320),.8,(-28,-10))
        self.assertIsNone(register_full_sheet_layout(self.page_size,arr,rows[:5]))
        arr=np.minimum(arr,np.full_like(arr,150))
        self.assertIsNone(register_full_sheet_layout(self.page_size,arr,rows))
        arr,rows=self.make_case((1900,1320),.8,(-28,-10))
        for row in rows[::2]:row['focus_review']=True
        self.assertIsNone(register_full_sheet_layout(self.page_size,arr,rows))

    def test_dense_pathological_metadata_keeps_original_preview(self):
        arr,rows=self.make_case((1900,1320),.8,(-28,-10))
        many=[dict(bbox_xyxy=[x-14,y-18,x+14,y+18]) for x in range(20,980,30)
              for y in range(40,1450,35)]
        self.assertIsNone(register_full_sheet_layout(self.page_size,arr,many))

    def test_nonblank_padding_must_not_be_cropped(self):
        arr,rows=self.make_case((1900,1320),.8,(-28,-10))
        # Left margin maps outside the target canvas. Do not silently crop
        # even a stroke with no corresponding source box.
        cv.rectangle(arr,(1,800),(18,850),(0,0,0),3)
        self.assertIsNone(register_full_sheet_layout(self.page_size,arr,rows))

    def test_letter_positions_are_not_paste_clips(self):
        arr,rows=self.make_case((1900,1320),.8,(-28,-10))
        # The unassigned shape beyond any source box isn't an anchor. It must
        # never turn a successful fit into a region-clipped paste.
        cv.rectangle(arr,(1000,930),(1100,1040),(0,0,0),10)
        fit=register_full_sheet_layout(self.page_size,arr,rows)
        self.assertIsNotNone(fit)
        self.assertAlmostEqual(.8,fit['scale'],delta=.004)


if __name__=='__main__':
    unittest.main()
