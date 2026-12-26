"""Whole outlined lettering ownership, not individual characters or page IDs."""
import unittest
import cv2 as cv
import numpy as np
from manga_hd_transfer.roundtrip_full_sheet import prepare, white_matte

class OutlineRejoinTest(unittest.TestCase):
    @staticmethod
    def fixture(scale=1., quality=100):
        # Outer outlined glyph, detached internal counter strokes. A lower dash
        # is an independent glyph in the broad detector box.
        src=np.full((330,250,3),255,np.uint8)
        cv.rectangle(src,(51,25),(170,164),(0,0,0),4)
        cv.line(src,(91,25),(91,164),(0,0,0),4)
        cv.rectangle(src,(63,65),(76,119),(0,0,0),3)
        cv.rectangle(src,(109,73),(145,118),(0,0,0),3)
        cv.line(src,(109,95),(145,95),(0,0,0),3)
        cv.rectangle(src,(150,188),(165,284),(0,0,0),3)
        if scale!=1.:src=cv.resize(src,None,fx=scale,fy=scale,interpolation=cv.INTER_LINEAR)
        if quality<100:
            _,encoded=cv.imencode('.jpg',src,[cv.IMWRITE_JPEG_QUALITY,quality])
            src=cv.imdecode(encoded,cv.IMREAD_COLOR)
        def bounds(box):return [int(round(v*scale)) for v in box]
        def region(key,box):
            return dict(id=key,shape=bounds(box),export_kind='tight_sfx')
        # Partial scope is tightest but misses the bottom of the original
        # stroke; good scope covers all of the glyph with a small edge spill.
        regions=[region('broad',[41,14,188,300]),
                 region('fragment',[42,15,180,151]),
                 region('complete',[50,10,181,229])]
        return src,regions,bounds

    def test_nested_scopes_own_one_intact_glyph_and_fill(self):
        for s in (.75,1.,1.3):
            for quality in (100,82):
                donor,regions,bounds=self.fixture(s,quality)
                base=np.full_like(donor,43)
                for mode in ('auto','white','solid_white','hollow'):
                    with self.subTest(scale=s,quality=quality,mode=mode):
                        # A conflicting old inner-fragment color must not
                        # recolor another frame's complete original keyline.
                        e=[dict(id='fragment',ink_fill='solid_white',
                                ink_palette={'face':'#000000'},white_outline_px=0),
                           dict(id='complete',ink_fill=mode,white_outline_px=0)]
                        p=prepare(base,donor,regions,e)
                        own=p['direct_outline_owners'];idx=p['direct_outline_allocation']
                        a=p['direct_alpha'];rgb=p['direct_rgb']
                        x,y,u,v=bounds([46,20,175,170])
                        glyph=donor[y:v,x:u].max(2)<25
                        self.assertGreater(glyph.sum(),100)
                        self.assertTrue(np.all(own[y:v,x:u][glyph]==idx['complete']))
                        self.assertTrue(np.all(a[y:v,x:u][glyph]>=.90))
                        self.assertTrue(np.all(rgb[y:v,x:u][glyph].max(1)<70))
                        x,y=bounds([60,45])
                        if mode=='hollow':
                            self.assertLess(a[y,x],.08)
                        else:
                            self.assertGreaterEqual(a[y,x],.99)
                            np.testing.assert_array_equal(rgb[y,x],[255,255,255])
                            self.assertGreater(p['direct_fill_pixels']['complete'],100)
                        # The dash's ink remains on its own layer.
                        x,y=bounds([150,250]);self.assertEqual(own[y,x],idx['broad'])
                        self.assertNotIn('fragment',p['styled_ink_layers'])

    def test_explicit_style_on_tighter_complete_scope_is_independent(self):
        donor,regions,_=self.fixture()
        # A broad scope already had a user style; selecting a narrower full
        # glyph and choosing fill is intentional, not an automatic merge.
        prior=[dict(id='broad',ink_fill='hollow',white_outline_px=0)]
        new=prepare(donor,donor,regions,prior+[dict(id='complete',ink_fill='white',white_outline_px=0)])
        self.assertEqual(new['direct_outline_owners'][25,90],new['direct_outline_allocation']['complete'])
        self.assertEqual(new['direct_alpha'][45,60],1.)
        self.assertEqual(new['direct_outline_owners'][250,150],new['direct_outline_allocation']['broad'])

    def test_manually_pinned_fragment_is_not_automatically_reassigned(self):
        donor,regions,_=self.fixture()
        e=[dict(id='fragment',independent_donor=True,ink_fill='hollow')]
        p=prepare(donor,donor,regions,e)
        self.assertIn('fragment',p['styled_ink_layers'])
        self.assertEqual(p['direct_outline_owners'][90,63],p['direct_outline_allocation']['fragment'])

if __name__=='__main__':
    unittest.main()
