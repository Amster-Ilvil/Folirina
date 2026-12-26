"""Glyph face ownership must not split across neighboring editable layers."""
import unittest

import numpy as np

from manga_hd_transfer.roundtrip_lettering_defaults import atomic_face_owners
from manga_hd_transfer.roundtrip_ink_palette import ring_mask


class AtomicWhiteFaceTest(unittest.TestCase):
    def setUp(self):
        self.groups=np.zeros((23,34),np.int32)
        self.groups[4:8,3:12]=1
        self.groups[11:20,4:16]=1
        self.groups[5:12,24:30]=2
        self.ink=np.zeros_like(self.groups)
        self.ink[3:9,2:13]=4
        self.ink[10:21,3:17]=4
        self.ink[4:13,23:31]=7
        self.ink[self.groups>0]=0
        self.alpha=np.where(self.ink,.99,0).astype(np.float32)
        self.art=np.zeros_like(self.alpha,dtype=bool)

    def assign(self):
        return atomic_face_owners(self.groups,self.ink,self.alpha,self.art,8)

    def test_both_chambers_get_one_owner(self):
        owned=self.assign()
        self.assertTrue(np.all(owned[self.groups==1]==4))
        self.assertTrue(np.all(owned[self.groups==2]==7))
        self.assertFalse(np.any(owned[self.groups==0]))

    def test_small_chamber_conflict_defers_whole_keyline_only(self):
        self.ink[3:9,2:13] = np.where(self.ink[3:9,2:13],7,0)
        owned=self.assign()
        self.assertTrue(np.all(owned[self.groups==1]==0))
        self.assertTrue(np.all(owned[self.groups==2]==7))

    def test_structural_pixel_does_not_truncate_one_chamber(self):
        self.art[5,4]=True
        owned=self.assign()
        self.assertTrue(np.all(owned[self.groups==1]==0))
        self.assertTrue(np.all(owned[self.groups==2]==7))

    def test_small_foreign_stroke_overlap_keeps_full_backing(self):
        # An antialiased outline joining adjacent editable boxes may place a
        # few actual stroke pixels inside a shared white face. Keep these
        # strokes in their own layer, without dropping every white chamber.
        self.ink[5,5]=7
        self.alpha[5,5]=.95
        self.ink[6,5:10]=4
        self.alpha[6,5:10]=.95
        owned=self.assign()
        expected=self.groups==1
        self.assertTrue(np.all(owned[expected]>0))
        self.assertEqual(owned[5,5],7)
        self.assertTrue(np.all(owned[(self.groups==1)&(self.ink==0)]==4))
        locked=atomic_face_owners(self.groups,self.ink,self.alpha,self.art,8,protected_owners=(7,))
        self.assertFalse(np.any(locked[expected]))

    def test_white_inner_stroke_follows_only_inner_edges(self):
        glyph=np.zeros((18,29),bool)
        glyph[3:15,3:26]=True
        glyph[6:12,6:23]=False
        glyph[4:14,14]=True
        stroke=ring_mask(glyph, np.ones_like(glyph),3,inner=True,outer=False,adaptive=True)
        self.assertGreater(stroke[8,13],0)
        self.assertGreater(stroke[8,15],0)
        self.assertFalse(np.any(stroke[glyph]))
        self.assertFalse(stroke[8,2])
        self.assertFalse(stroke[8,10])
