"""Run with PYTHONPATH=src python scripts/test_roundtrip_editable_ownership.py."""
import unittest

import cv2 as cv
import numpy as np

from manga_hd_transfer.roundtrip_full_sheet import UNASSIGNED, prepare
from manga_hd_transfer.roundtrip_free_layers import compose
from manga_hd_transfer.roundtrip_layer_archive import from_page


def region(key, box, kind, **extras):
    return dict(id=key, label='text', shape=box, export_kind=kind, **extras)


def owners(source, regions):
    base=np.full_like(source,216)
    reviews=[dict(id=r['id'],white_outline_px=0,ink_fill='hollow') for r in regions]
    result=prepare(base,source,regions,reviews)
    o=result['direct_outline_owners']
    a=result['direct_outline_allocation']
    return base,reviews,result,o,a


class FullSheetOwnership(unittest.TestCase):
    def test_touching_frame_is_static_and_halo_outside_box_moves(self):
        src=np.full((320,240,3),255,np.uint8)
        cv.ellipse(src,(105,100),(85,88),0,0,360,(0,0,0),2)
        cv.rectangle(src,(80,196),(119,239),(0,0,0),3)
        r=[region('sfx',[73,181,125,219],'tight_sfx')]
        base,reviews,p,o,a=owners(src,r)
        # Outer cap touches the region by several pixels, but only the
        # lettering continues below the old detector edge.
        self.assertEqual(o[187,105],a[UNASSIGNED])
        self.assertEqual(o[239,105],a['sfx'])
        entries=[dict(id=k) for k in p['direct_ids']]
        arc=from_page(p,o,a,src,r,{e['id']:e for e in reviews},entries)
        before,_=compose(base,arc['layers'],entries)
        changed=[dict(e,paste_offset=[20,32],paste_scale=115) if e['id']=='sfx' else e for e in entries]
        after,_=compose(base,arc['layers'],changed,order=['sfx'])
        self.assertTrue(np.array_equal(before[:188], after[:188]))

    def test_bubble_outline_extends_glyph_ownership_not_outer_rim(self):
        src=np.full((280,200,3),255,np.uint8)
        cv.rectangle(src,(32,28),(151,236),(0,0,0),2)
        for top in (63,94,125,156):
            cv.rectangle(src,(78,top),(103,top+23),(0,0,0),2)
        r=[region('dialogue',[69,56,111,154],'koharu_bubble',
                  export_outline=[[32,28],[151,28],[151,236],[32,236]])]
        _,_,_,o,a=owners(src,r)
        self.assertEqual(o[179,92],a['dialogue'])
        self.assertEqual(o[236,100],0)

    def test_nested_detectors_get_two_glyphs_without_radical_halves(self):
        src=np.full((270,240,3),255,np.uint8)
        for y in (30,128):
            cv.rectangle(src,(64,y),(137,y+66),(0,0,0),4)
            cv.rectangle(src,(92,y+13),(121,y+49),(0,0,0),3)
        cv.line(src,(104,96),(104,128),(0,0,0),1)
        r=[region('left-fragment',[24,20,100,210],'tight_sfx'),
           region('right-fragment',[102,20,175,209],'tight_sfx'),
           region('outer',[24,19,176,210],'tight_text')]
        _,_,_,o,a=owners(src,r)
        self.assertEqual(o[30,64],a['right-fragment'])
        self.assertEqual(o[30,137],a['right-fragment'])
        self.assertEqual(o[194,64],a['outer'])
        self.assertEqual(o[194,137],a['outer'])
        self.assertFalse(np.any(o==a['left-fragment']))

    def test_frozen_masks_override_nested_boxes_without_stealing_peer(self):
        from manga_hd_transfer.koharu_mask_codec import encode_mask
        src=np.full((210,210,3),255,np.uint8)
        cv.rectangle(src,(68,28),(139,76),(0,0,0),4)
        cv.rectangle(src,(71,99),(130,181),(0,0,0),4)
        # All three declared rectangles overlap intentionally. The actual
        # split is over the translated layer only, not the source box.
        r=[region(key,[28,10,175,184],'tight_sfx') for key in ('peer','top','bottom')]
        masks=src.min(2)<255
        ys=np.arange(src.shape[0])[:,None]
        reviews=[dict(id=key,white_outline_px=0,ink_fill='hollow',independent_donor=True,
                      split_ink_mask=encode_mask(masks&test))
                 for key,test in zip(('peer','top','bottom'),
                                     (ys<80,(ys>=80)&(ys<140),ys>=140))]
        got=prepare(src,src,r,reviews)
        actual=got['direct_outline_owners']
        allocation=got['direct_outline_allocation']
        for e in reviews:
            from manga_hd_transfer.koharu_mask_codec import decode_mask
            expected=decode_mask(e['split_ink_mask'],src.shape[:2])>0
            np.testing.assert_array_equal(actual==allocation[e['id']],expected)
        np.testing.assert_array_equal(got['direct_alpha']>0,masks)
        reviews[-1]['split_ink_mask']=reviews[0]['split_ink_mask']
        with self.assertRaisesRegex(ValueError,'像素重叠'):
            prepare(src,src,r,reviews)


if __name__ == '__main__':
    unittest.main()
