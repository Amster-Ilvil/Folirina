import unittest
import cv2 as cv
import numpy as np
from manga_hd_transfer import roundtrip_translation_brush as brush
from manga_hd_transfer.roundtrip_full_sheet import prepare,UNASSIGNED
from manga_hd_transfer.roundtrip_layer_archive import from_page,encode,decode
from manga_hd_transfer.roundtrip_free_layers import compose

class TranslationBrushTest(unittest.TestCase):
    def test_erase_and_opaque_color_non_destructive(self):
        donor=np.full((120,160,3),255,np.uint8)
        cv.rectangle(donor,(15,18),(45,49),(0,0,0),3)
        cv.rectangle(donor,(111,78),(143,104),(0,0,0),3)
        yy,xx=np.indices(donor.shape[:2])
        base=np.stack((xx%127+40,yy%97+63,(xx+yy)%147+20),axis=2).astype(np.uint8)
        original=donor.copy();base_before=base.copy()
        regs=[dict(id='letter',bbox_xyxy=[18,12,37,52],export_kind='tight_sfx')]
        reg=dict(aligned_sha256='a',return_sha256='b')
        p=brush.add(None,reg,160,120,'erase',[[126,75],[126,108]],44)
        p=brush.add(p,reg,160,120,'solid',[[75,22],[75,45]],12,[255,255,255])
        p=brush.add(p,reg,160,120,'solid',[[75,70],[90,70]],9,[20,190,60])
        pre=prepare(base,donor,regs,[])
        self.assertIn(UNASSIGNED,pre['styled_ink_layers'])
        brushed=brush.apply(pre,p)
        self.assertEqual(brushed['direct_alpha'][79,125],0.)
        self.assertEqual(brushed['direct_alpha'][31,75],0.)
        self.assertEqual(p['actions'][1]['kind'],'erase')
        np.testing.assert_array_equal(brushed['direct_rgb'][70,83],[20,190,60])
        self.assertEqual(brushed['direct_alpha'][18,15],1.)
        owners=brushed['direct_outline_owners'];alloc=brushed['direct_outline_allocation']
        entries=[dict(id=k) for k in brushed['direct_ids']]
        arc=from_page(brushed,owners,alloc,donor,regs,{},entries)
        stored=decode(encode(arc),base.shape[:2],set(brushed['direct_ids']))
        out,_=compose(base,stored['layers'],entries)
        np.testing.assert_array_equal(out[79,125],base[79,125])
        np.testing.assert_array_equal(out[31,75],base[31,75])
        np.testing.assert_array_equal(out[70,83],[20,190,60])
        np.testing.assert_array_equal(donor,original)
        np.testing.assert_array_equal(base,base_before)
        preview=brush.preview(donor,p)
        np.testing.assert_array_equal(preview[79,125],[255]*3)

    def test_legacy_white_brush_and_native_white_lettering(self):
        reg=dict(aligned_sha256='a',return_sha256='b')
        donor=np.full((64,64,4),255,np.uint8)
        donor[...,3]=0
        donor[8:16,8:16,3]=255 # actual white lettering, not a brush
        donor[24:48,24:48,:3]=0;donor[24:48,24:48,3]=255
        base=np.full((64,64,3),[12,97,186],np.uint8)
        p=brush.empty(reg,64,64)
        p['actions']=[dict(kind='solid',points=[[35,35]],width=26,color=[255]*3)]
        self.assertEqual(brush.validate(p,reg,64,64),p)
        prepared=prepare(base,donor,[dict(id='a',bbox_xyxy=[5,5,52,52],export_kind='tight_sfx')],[])
        brush.apply(prepared,p)
        self.assertEqual(prepared['direct_alpha'][35,35],0.)
        self.assertNotIn(brush.PAINT_LAYER,prepared['direct_ids'])
        self.assertEqual(prepared['direct_alpha'][10,10],1.)
        np.testing.assert_array_equal(prepared['direct_rgb'][10,10],[255]*3)

    def test_result_white_does_not_change_translation_or_base(self):
        reg=dict(aligned_sha256='a',return_sha256='b')
        base=np.full((64,64,3),[17,67,159],np.uint8)
        p=brush.add(None,reg,64,64,'solid',[[32,32]],12,[255]*3,white_is_erase=False)
        self.assertEqual(p['actions'][0]['kind'],'solid')
        out,_=compose(base,{},[],result_brush=p)
        np.testing.assert_array_equal(out[32,32],[255]*3)
        np.testing.assert_array_equal(out[10,10],base[10,10])
        self.assertTrue(np.all(base==[17,67,159]))
        p=brush.add(p,reg,64,64,'erase',[[32,32]],4,white_is_erase=False)
        out,_=compose(base,{},[],result_brush=p)
        np.testing.assert_array_equal(out[32,32],base[32,32])
        np.testing.assert_array_equal(out[32,37],[255]*3)

    def test_incremental_preview_exact_and_undo_replay(self):
        rng=np.random.default_rng(12)
        reg=dict(aligned_sha256='a',return_sha256='b')
        for channels in (3,4):
            donor=rng.integers(0,256,(150,220,channels),dtype=np.uint8)
            p=brush.empty(reg,220,150)
            for width,kind,color in [(1,'erase',None),(12,'solid',[8,20,100]),
                                   (29,'solid',[255,255,255]),(55,'erase',None),(512,'solid',[150,2,3])]:
                pts=rng.integers([0,0],[220,150],size=(9,2)).tolist()
                p=brush.add(p,reg,220,150,kind,pts,width,color)
            # Historical implementation: aggregate planes + white backing.
            base=brush.preview_base(donor)
            touched,paint,rgb=brush.planes(p)
            expected=base.copy();expected[touched]=255;expected[paint]=rgb[paint]
            direct=base.copy()
            for action in p['actions']:brush.preview_stroke(direct,action)
            np.testing.assert_array_equal(direct,expected)
            np.testing.assert_array_equal(brush.preview(donor,p),expected)
            p['actions'].pop()
            touched,paint,rgb=brush.planes(p)
            expected=base.copy();expected[touched]=255;expected[paint]=rgb[paint]
            np.testing.assert_array_equal(brush.preview(donor,p),expected)

    def test_last_stroke_undo_and_registration_identity(self):
        d=np.full((50,50,3),255,np.uint8)
        reg=dict(aligned_sha256='a',return_sha256='b')
        p=brush.add(None,reg,50,50,'solid',[[25,25]],14,[0,0,0])
        p=brush.add(p,reg,50,50,'erase',[[25,25]],6)
        _,paint,_=brush.planes(p)
        self.assertFalse(paint[25,25]);self.assertTrue(paint[25,31])
        p['actions'].pop()
        _,paint,_=brush.planes(p)
        self.assertTrue(paint[25,25])
        self.assertIsNone(brush.from_record({'translation_brush':p},dict(reg,aligned_sha256='changed'),50,50))
        p['actions'][0]['points']=[[99,0]]
        with self.assertRaises(ValueError):brush.validate(p,reg,50,50)

if __name__=='__main__':
    unittest.main()
