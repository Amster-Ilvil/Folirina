"""Regression for source-scope duplicates and chromatic solid pigment."""
import unittest
import cv2 as cv
import numpy as np
from manga_hd_transfer.roundtrip_full_sheet import prepare
from manga_hd_transfer.roundtrip_editable_ownership import coalesce_redundant_sfx

class DuplicateLetteringTest(unittest.TestCase):
    def test_aligned_duplicate_scopes_preserve_one_layer_and_manual_neighbor(self):
        o=np.zeros((210,220),np.int32); a=np.zeros(o.shape,np.float32)
        cv.rectangle(o,(45,26),(86,75),1,-1)
        cv.rectangle(o,(40,92),(79,151),2,-1)
        cv.rectangle(o,(101,62),(148,142),3,-1)
        a[o>0]=1
        r=[dict(id='envelope',export_kind='tight_sfx',bbox_xyxy=[27,10,165,174]),
           dict(id='fragment',export_kind='tight_sfx',bbox_xyxy=[30,12,109,164]),
           dict(id='neighbor',export_kind='tight_sfx',bbox_xyxy=[99,50,155,149])]
        ed={'neighbor':dict(independent_donor=True)}
        alloc={'envelope':1,'fragment':2,'neighbor':3}
        ink=o>0; other=o==3
        alias=coalesce_redundant_sfx(o,alloc,a,r,ed)
        self.assertEqual(alias,{'fragment':'envelope'})
        np.testing.assert_array_equal(o>0,ink)
        np.testing.assert_array_equal(o==3,other)
        self.assertFalse(np.any(o==2))
        # Preserving a previously moved group does not create an independent
        # fragment after an appearance change.
        ed['envelope']={'paste_offset':[9,12],'paste_scale':115}
        alias=coalesce_redundant_sfx(o,alloc,a,r,ed,prior_aliases=alias)
        self.assertEqual(alias,{'fragment':'envelope'})
        self.assertFalse(np.any(o==2))

    def test_pastel_solid_black_keeps_real_counter_transparent(self):
        d=np.full((200,220,3),255,np.uint8)
        cv.rectangle(d,(41,42),(167,158),(86,118,99),-1)
        cv.rectangle(d,(47,48),(161,152),(176,198,183),-1)
        cv.rectangle(d,(91,80),(117,116),(255,255,255),-1)
        base=np.full_like(d,150)
        r=dict(id='glyph',export_kind='tight_sfx',bbox_xyxy=[30,30,179,170])
        e=dict(id='glyph',ink_face='original',ink_fill='hollow',white_outline_px=0,
               ink_palette={'face':'#000000'})
        p=prepare(base,d,[r],[e])
        self.assertEqual(float(p['direct_alpha'][60,80]),1.)
        np.testing.assert_array_equal(p['direct_rgb'][60,80],[0,0,0])
        self.assertLess(float(p['direct_alpha'][97,103]),.1)
        self.assertEqual(float(p['direct_alpha'][20,20]),0.)
        np.testing.assert_array_equal(p['cleaned'],base)

    def test_disjoint_automatic_owners_remain_independent(self):
        o=np.zeros((220,220),np.int32); a=np.zeros(o.shape,np.float32)
        o[30:80,30:65]=1;o[125:175,135:170]=2;a[o>0]=1
        r=[dict(id='a',export_kind='tight_sfx',bbox_xyxy=[20,20,80,100]),
           dict(id='b',export_kind='tight_sfx',bbox_xyxy=[120,110,185,190])]
        old=o.copy()
        self.assertFalse(coalesce_redundant_sfx(o,{'a':1,'b':2},a,r,{}))
        np.testing.assert_array_equal(o,old)

if __name__=='__main__':unittest.main()
