"""Original-page container evidence protects its rim but not translated glyphs."""
import unittest
import numpy as np
import cv2 as cv

from manga_hd_transfer.roundtrip_full_sheet import prepare
from manga_hd_transfer.roundtrip_lettering_defaults import opaque_white_faces


class ContainerGuideTest(unittest.TestCase):
    def test_detected_paper_is_not_filled_and_letter_in_it_is_opaque(self):
        donor=np.full((200,240,3),255,np.uint8)
        # Empty space in a real container looks like a large hollow outline
        # without the source-page polygon. The small hollow glyph is separate.
        cv.rectangle(donor,(12,14),(223,179),(0,0,0),3)
        cv.rectangle(donor,(76,65),(115,111),(0,0,0),3)
        gray=np.full_like(donor,38)
        outline=[[10,13],[225,13],[225,181],[10,181]]
        regions=[dict(id='container',bbox_xyxy=[4,6,234,189],
                      export_outline=outline,export_kind='koharu_bubble')]
        layer=prepare(gray,donor,regions,[],source=gray)
        self.assertEqual(float(layer['direct_alpha'][43,43]),0)
        self.assertEqual(float(layer['direct_alpha'][86,92]),1)
        self.assertTrue(np.all(layer['direct_rgb'][86,92]==255))
        self.assertTrue(np.all(layer['direct_rgb'][65,90]<20))
        self.assertEqual(float(layer['direct_alpha'][14,36]),0.)

    def test_large_outline_uses_same_geometry_as_small(self):
        small=np.full((96,112,3),255,np.uint8)
        cv.ellipse(small,(54,45),(30,32),0,0,360,(0,0,0),3)
        large=cv.resize(small,None,fx=6,fy=6,interpolation=cv.INTER_NEAREST)
        for img in (small,large):
            h,w=img.shape[:2]; face=opaque_white_faces(img)
            self.assertTrue(face[h//2,w//2])
            self.assertFalse(face[1,1])

    @staticmethod
    def _counter_bars(donor):
        for x,y,w,h in ((130,55,22,8),(127,75,18,7),(161,75,18,7),
                        (129,95,18,7),(163,95,18,7),(145,145,43,8),(145,165,43,8)):
            cv.rectangle(donor,(x,y),(x+w,y+h),(0,0,0),-1)
        cv.fillPoly(donor,[np.array([[160,112],[171,125],[160,136],[149,125]],np.int32)],(0,0,0))

    def _dense_counter_fixture(self):
        donor=np.full((270,290,3),255,np.uint8)
        mask=np.zeros(donor.shape[:2],np.uint8)
        poly=np.array([[118,30],[152,24],[170,42],[202,38],[213,61],[200,77],
                       [222,110],[207,127],[215,166],[203,191],[170,190],[144,203],
                       [115,181],[118,161],[101,133],[109,110],[100,82],[114,63]],np.int32)
        cv.fillPoly(mask,[poly],1)
        cv.rectangle(mask,(35,58),(115,175),1,-1)
        donor[mask>0]=0
        right=np.zeros_like(mask);cv.fillPoly(right,[poly],1)
        inner=cv.erode(right,cv.getStructuringElement(cv.MORPH_ELLIPSE,(11,11)))
        donor[inner>0]=255
        cv.rectangle(donor,(41,64),(92,169),(255,255,255),-1)
        self._counter_bars(donor)
        return donor,mask

    def test_dense_counter_bars_in_joined_outline_are_glyph_not_paper(self):
        donor,_=self._dense_counter_fixture()
        region=dict(id='complex', export_kind='tight_sfx', bbox_xyxy=[20,15,250,220])
        plate=np.full_like(donor,60)
        samples=((115,140),(130,180),(100,65))
        for mode in ('auto','white','solid_white','hollow'):
            with self.subTest(mode=mode):
                result=prepare(plate,donor,[region],[dict(id='complex',ink_fill=mode)])
                for y,x in samples:
                    self.assertEqual(float(result['direct_alpha'][y,x]),0. if mode=='hollow' else 1.)
                    if mode!='hollow':self.assertTrue(np.all(result['direct_rgb'][y,x]==255))
                self.assertTrue(np.all(result['direct_rgb'][80,165]==0))
                self.assertEqual(float(result['direct_alpha'][80,165]),1.)
                self.assertFalse(result['direct_alpha'][10,10])

    def test_dense_counter_cluster_rotation_scaling_and_jpeg(self):
        from manga_hd_transfer.roundtrip_lettering_defaults import explicit_white_topology
        donor,mask=self._dense_counter_fixture()
        truth=(donor.min(axis=2)>=250)&(mask>0)
        for scale in (.65,1.,1.6):
            for angle in (-18,0,23):
                matrix=cv.getRotationMatrix2D((145,135),angle,scale)
                matrix[:,2]+=np.array([85,90])
                image=cv.warpAffine(donor,matrix,(460,450),borderValue=(255,255,255))
                expected=cv.warpAffine(np.uint8(truth),matrix,(460,450),flags=cv.INTER_NEAREST)>0
                expected=cv.erode(np.uint8(expected),np.ones((3,3),np.uint8))>0
                allowed=cv.warpAffine(mask,matrix,(460,450),flags=cv.INTER_NEAREST)>0
                allowed=cv.dilate(np.uint8(allowed),np.ones((5,5),np.uint8))>0
                _,encoded=cv.imencode('.jpg',image,[cv.IMWRITE_JPEG_QUALITY,82])
                image=cv.imdecode(encoded,cv.IMREAD_COLOR)
                for method in (opaque_white_faces,explicit_white_topology):
                    with self.subTest(scale=scale,angle=angle,method=method.__name__):
                        result=method(image)
                        self.assertGreater(np.count_nonzero(result&expected)/np.count_nonzero(expected),.95)
                        self.assertFalse(np.any(result&~allowed))

    def test_regular_paper_with_many_parallel_marks_stays_transparent(self):
        donor=np.full((270,290,3),255,np.uint8)
        cv.ellipse(donor,(150,130),(105,100),0,0,360,(0,0,0),4)
        self._counter_bars(donor)
        region=dict(id='paper',export_kind='tight_sfx',bbox_xyxy=[20,15,270,250])
        plate=np.full_like(donor,60)
        for mode in ('auto','white','solid_white'):
            result=prepare(plate,donor,[region],[dict(id='paper',ink_fill=mode)])
            self.assertEqual(float(result['direct_alpha'][115,140]),0.)
            self.assertEqual(float(result['direct_alpha'][130,200]),0.)
            if mode=='auto':self.assertFalse(result['direct_fill_pixels'].get('paper'))
