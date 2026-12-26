"""Offline checks for translation-layer styles; no copyrighted image fixtures."""
import unittest

import cv2
import numpy as np

from manga_hd_transfer.roundtrip_free_layers import compose
from manga_hd_transfer.roundtrip_full_sheet import prepare, white_matte


class TranslationInkLayerTest(unittest.TestCase):
    def test_same_styles_for_dialogue_sfx_open_text_and_punctuation(self):
        # The same outlined stroke is labelled four different ways.
        h,w=95,230
        blank=np.zeros((h,w,3),np.uint8)
        donor=np.full_like(blank,255)
        regions=[]
        for i,kind in enumerate(('koharu_bubble','tight_sfx','open_region','punctuation')):
            x=10+55*i
            cv2.rectangle(donor,(x+8,21),(x+30,55),(12,21,50),3)
            cv2.rectangle(donor,(x+13,62),(x+24,73),(12,21,50),2)
            regions.append(dict(id=str(i),bbox_xyxy=[x,16,x+43,80],export_kind=kind))
        reviews=[dict(id=str(i),ink_fill='white',white_outline_px=3,
                      ink_palette=dict(outline='#FFFFFF',face='#731755',sides='both'))
                 for i in range(4)]
        original=np.random.default_rng(7).integers(0,256,blank.shape,dtype=np.uint8)
        clean1=prepare(blank,donor,regions,reviews,source=blank)
        clean2=prepare(original,donor,regions,reviews,source=original)
        for key in ('direct_alpha','direct_rgb'):
            np.testing.assert_array_equal(clean1[key],clean2[key])
        for key in ('direct_fill_pixels','direct_outline_pixels'):
            values=list(clean1[key].values())
            assert len(values)==4 and min(values)>0 and len(set(values))==1,(key,values)
        np.testing.assert_array_equal(clean1['cleaned'],blank)
        np.testing.assert_array_equal(clean2['cleaned'],original)

    def test_boundary_assignment_does_not_crop_donor(self):
        img=np.full((56,76,3),255,np.uint8)
        cv2.line(img,(2,26),(72,26),(0,130,190),5)
        reviewed=[dict(id='l',bbox_xyxy=[9,15,35,38]),dict(id='r',bbox_xyxy=[40,15,60,40])]
        got=prepare(img,img,reviewed,[])
        rgb,alpha=white_matte(img)
        np.testing.assert_array_equal(got['direct_alpha'],alpha)
        np.testing.assert_array_equal(got['direct_rgb'],rgb)
        assert {'l','r'}<=set(got['base_ink_layers'])

    def test_transparent_layer_contains_the_same_styled_ink_as_rgb_composite(self):
        ink=(np.array([0,16,200],np.uint8)[None,None,:]*np.ones((7,5,1),np.uint8))
        alpha=np.full((7,5),.65,np.float32)
        layer=([4,4,9,11],alpha,ink,[6.5,7.5])
        entries=[{'id':'x','paste_offset':[3,-1],'paste_scale':130}]
        rgba,_=compose(np.zeros((16,16,4),np.uint8),{'x':layer},entries)
        background=np.full((16,16,3),78,np.uint8)
        rgb,_=compose(background,{'x':layer},entries)
        a=rgba[...,3:4].astype(float)/255
        rebuilt=np.rint(rgba[...,:3]*a+background*(1-a)).astype(int)
        self.assertLessEqual(np.abs(rebuilt-rgb).max(),1)

    def test_balloon_background_is_not_a_fill_even_when_owned_by_same_box(self):
        donor=np.full((150,190,3),255,np.uint8)
        cv2.rectangle(donor,(7,7),(182,143),(0,0,0),3)
        for x in (37,78,119):
            cv2.rectangle(donor,(x,61),(x+20,87),(0,0,0),2)
        region=[dict(id='a',bbox_xyxy=[0,0,190,150],export_kind='tight_sfx')]
        review=[dict(id='a',ink_fill='white',white_outline_px=3,
                     ink_palette={'face':'#A50068','outline':'#FFFFFF'})]
        result=prepare(donor,donor,region,review)
        self.assertEqual(result['direct_alpha'][45,48],0)
        self.assertEqual(result['direct_alpha'][74,46],1)
        np.testing.assert_array_equal(result['direct_rgb'][74,46],[165,0,104])
        np.testing.assert_array_equal(result['direct_rgb'][7,30],[0,0,0])

    def test_explicit_white_counters_cover_dark_plate_through_weak_matte(self):
        background=np.full((106,164,3),21,np.uint8)
        donor=np.full_like(background,248)
        cv2.rectangle(donor,(19,18),(143,86),(0,0,0),-1)
        cv2.rectangle(donor,(29,28),(134,76),(248,248,248),-1)
        region=[dict(id='a',bbox_xyxy=[11,10,153,96])]
        white=prepare(background,donor,region,[dict(id='a',ink_face='white',
                                                    ink_fill='solid_white')])
        self.assertTrue(np.all(white['direct_alpha'][32:69,34:120]==1))
        self.assertTrue(np.all(white['direct_rgb'][32:69,34:120]==255))
        self.assertLess(white['direct_alpha'][12,12],.05)

    def test_explicit_white_preserves_nested_black_glyph_rims(self):
        base=np.full((230,275,3),25,np.uint8)
        img=np.full_like(base,255)
        cv2.rectangle(img,(18,16),(156,105),(0,0,0),3)
        for x in (53,84,115):
            cv2.rectangle(img,(x-6,54),(x+6,66),(0,0,0),5)
            # The donor shows a narrow line through the open counter.
            img[60:62,x-5:x+6]=0
        cv2.line(img,(13,117),(249,201),(0,0,0),2)
        region=[dict(id='a',bbox_xyxy=[12,10,255,207])]
        p=prepare(base,img,region,[dict(id='a',ink_face='white',
                                       ink_fill='solid_white',white_outline_px=3)])
        for x in (53,84,115):
            self.assertGreaterEqual(p['direct_alpha'][59,x-6],.99)
            self.assertLess(p['direct_rgb'][59,x-6].max(),25)
            self.assertEqual(p['direct_alpha'][60,x],1)
            self.assertLess(p['direct_rgb'][60,x].max(),25)
            self.assertTrue(np.all(p['direct_rgb'][58,x]==255))
        self.assertTrue(np.all(p['direct_rgb'][43,43]==255))

    def test_group_metadata_never_changes_rendered_pixels(self):
        img=np.full((45,70,3),255,np.uint8)
        cv2.rectangle(img,(6,8),(21,32),(0,0,0),3)
        cv2.rectangle(img,(41,8),(55,32),(0,0,0),3)
        r=[dict(id='a',bbox_xyxy=[1,1,34,43]),dict(id='b',bbox_xyxy=[35,1,69,43])]
        settings=[dict(id='a',white_outline_px=2),dict(id='b',ink_palette={'face':'#007455'})]
        plain=prepare(img,img,r,settings)
        grouped=prepare(img,img,r,[dict(s,ink_style_sync=True,ink_style_group='a'*32) for s in settings])
        for k in ('direct_alpha','direct_rgb'):
            np.testing.assert_array_equal(plain[k],grouped[k])



    def test_auto_white_body_is_opaque_and_keeps_black_dividers(self):
        background=np.full((140,180,3),24,np.uint8)
        donor=np.full_like(background,255)
        cv2.rectangle(donor,(23,24),(90,95),(0,0,0),3)
        cv2.line(donor,(50,24),(50,95),(0,0,0),3)
        rows=[dict(id='g',bbox_xyxy=[20,20,94,99],export_kind='tight_sfx')]
        p=prepare(background,donor,rows,[])
        for x in (36,76):
            self.assertEqual(p['direct_alpha'][60,x],1.)
            np.testing.assert_array_equal(p['direct_rgb'][60,x],[255,255,255])
        self.assertEqual(p['direct_alpha'][60,50],1.)
        np.testing.assert_array_equal(p['direct_rgb'][60,50],[0,0,0])
        self.assertEqual(p['direct_alpha'][60,18],0.)
        hollow=prepare(background,donor,rows,[dict(id='g',ink_fill='hollow',white_outline_px=0)])
        self.assertEqual(hollow['direct_alpha'][60,36],0.)
        np.testing.assert_array_equal(p['cleaned'],background)

    def test_auto_white_recovers_joined_chamber_without_filling_paper(self):
        # Three connected black-outline strokes. The large top chamber has
        # separate black dividers and formerly looked like a balloon.
        donor=np.full((170,240,3),255,np.uint8)
        plate=np.full_like(donor,32)
        cv2.rectangle(donor,(12,12),(108,72),(0,0,0),3)
        cv2.rectangle(donor,(12,72),(108,104),(0,0,0),3)
        cv2.rectangle(donor,(12,104),(108,143),(0,0,0),3)
        donor[20:29,44:57]=248  # exported near-white matte, not a black stroke
        for x in (32,54,76):
            cv2.rectangle(donor,(x,33),(x+8,50),(0,0,0),-1)
        cv2.rectangle(donor,(119,8),(233,157),(0,0,0),3)
        for x in (138,168,198):
            cv2.rectangle(donor,(x,58),(x+16,83),(0,0,0),2)
        rows=[dict(id='g',bbox_xyxy=[3,3,115,154],export_kind='tight_sfx'),
              dict(id='b',bbox_xyxy=[116,3,239,162],export_kind='tight_sfx')]
        p=prepare(plate,donor,rows,[])
        for x,y in ((50,23),(50,83),(50,123)):
            self.assertEqual(p['direct_alpha'][y,x],1.)
            np.testing.assert_array_equal(p['direct_rgb'][y,x],[255,255,255])
        np.testing.assert_array_equal(p['direct_rgb'][42,35],[0,0,0])
        self.assertEqual(p['direct_alpha'][40,180],0.)
        self.assertEqual(p['direct_alpha'][65,114],0.)

    def test_default_rim_is_only_for_open_black_and_zero_disables_it(self):
        background=np.full((118,160,3),40,np.uint8)
        donor=np.full_like(background,255)
        rows=[dict(id='open',bbox_xyxy=[7,7,39,40],export_kind='tight_text'),
              dict(id='bubble',bbox_xyxy=[46,7,76,40],export_kind='koharu_bubble'),
              dict(id='caption',bbox_xyxy=[85,7,117,40],export_kind='tight_text',
                   export_outline=[[85,7],[117,7],[117,40],[85,40]]),
              dict(id='color',bbox_xyxy=[123,7,153,40],export_kind='tight_sfx')]
        for x,color in ((20,(0,0,0)),(59,(0,0,0)),(100,(0,0,0)),(138,(28,196,64))):
            cv2.line(donor,(x,14),(x,32),color,4)
        result=prepare(background,donor,rows,[])
        self.assertGreater(result['direct_outline_pixels']['open'],0)
        self.assertEqual(set(result['direct_outline_pixels']),{'open'})
        off=prepare(background,donor,rows,[dict(id='open',white_outline_px=0)])
        self.assertNotIn('open',off['direct_outline_pixels'])
        for k in ('bubble','caption','color'):
            for field in ('box_xyxy','alpha','rgb'):
                np.testing.assert_array_equal(result['styled_ink_layers'][k][field],
                                              off['styled_ink_layers'][k][field])

if __name__=='__main__':
    unittest.main()
