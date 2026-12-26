"""Regression for mixed paper / open SFX and independent stroke styling."""
import unittest

import cv2 as cv
import numpy as np

from manga_hd_transfer.roundtrip_full_sheet import prepare
from manga_hd_transfer.roundtrip_lettering_topology import automatic_outline_paper


def white_pixels(result):
    return (result['direct_alpha']>.96)&(result['direct_rgb'].min(axis=2)>=248)


class OpenOutlineTest(unittest.TestCase):
    def test_filled_counter_never_disables_adjacent_black_strokes(self):
        plate=np.full((160,225,3),52,np.uint8)
        donor=np.full_like(plate,250)
        # A true hollow stroke and solid black print inside the same detection
        # box. A layer-wide fill check used to suppress the solid glyph's rim.
        cv.rectangle(donor,(25,45),(72,113),(0,0,0),-1)
        cv.rectangle(donor,(29,49),(68,109),(250,250,250),-1)
        cv.rectangle(donor,(142,43),(182,111),(0,0,0),-1)
        cv.rectangle(donor,(152,57),(172,72),(250,250,250),-1)
        cv.rectangle(donor,(152,81),(172,98),(250,250,250),-1)
        cv.circle(donor,(108,88),10,(135,0,95),-1)
        region=dict(id='mixed',label='text',export_kind='tight_text',
                    bbox_xyxy=[15,30,205,127])
        enabled=prepare(plate,donor,[region],[])
        disabled=prepare(plate,donor,[region],[dict(id='mixed',white_outline_px=0)])
        hollow=prepare(plate,donor,[region],[dict(id='mixed',ink_fill='hollow',ink_hollow_lock=True)])
        white=white_pixels(enabled)
        self.assertGreater(enabled['direct_fill_pixels']['mixed'],1800)
        self.assertEqual(enabled['direct_fill_pixels'],disabled['direct_fill_pixels'])
        self.assertTrue(white[42,162])    # exterior
        self.assertTrue(white[57,161])    # top of counter
        self.assertTrue(white[81,161])    # interior horizontal stroke
        self.assertFalse(white[65,161])   # don't plug the counter
        self.assertFalse(white[53,22])    # genuine hollow keyline left alone
        self.assertFalse(white[87,97])    # colored neighbor left alone
        self.assertTrue(white_pixels(hollow)[42,162])
        self.assertFalse(white_pixels(disabled)[42,162])
        self.assertFalse(disabled['direct_outline_pixels'].get('mixed'))
        np.testing.assert_array_equal(enabled['cleaned'],plate)

    def test_open_bubble_with_gaps_is_paper_not_open_text(self):
        p=np.full((360,405,3),62,np.uint8)
        d=np.full_like(p,255)
        cv.rectangle(d,(42,32),(241,300),(0,0,0),3)
        d[29:36,115:117]=255
        d[150:152,237:246]=255
        for x,y in ((80,78),(147,86),(84,138),(165,174),(100,233),(175,240)):
            cv.rectangle(d,(x,y),(x+22,y+21),(0,0,0),-1)
        cv.rectangle(d,(280,135),(322,220),(0,0,0),-1)
        cv.rectangle(d,(290,153),(312,173),(255,255,255),-1)
        g=d[:,:,0]
        mask=automatic_outline_paper(g,(255-g).astype(np.float32)/255,[],None)
        self.assertTrue(mask[76,140])
        self.assertTrue(mask[85,87])
        self.assertFalse(mask[165,294])
        region=dict(id='mixed',export_kind='tight_sfx',bbox_xyxy=[23,14,345,321])
        result=prepare(p,d,[region],[])
        white=white_pixels(result)
        self.assertFalse(white[77,92])
        self.assertFalse(white[31,76])
        self.assertFalse(white[175,183])
        self.assertTrue(white[134,302])
        self.assertTrue(white[153,305])
        np.testing.assert_array_equal(result['cleaned'],p)

    def test_open_black_letter_without_detector_box_gets_rim(self):
        plate=np.full((260,320,3),62,np.uint8)
        donor=np.full_like(plate,255)
        # Known title plus a separate missed black glyph: no crop aperture
        # can be the cause of the latter losing default styling.
        cv.rectangle(donor,(20,35),(45,65),0,-1)
        cv.rectangle(donor,(155,70),(187,110),0,-1)
        cv.rectangle(donor,(164,80),(178,96),(255,255,255),-1)
        # Large thin static border should not be treated as an orphan letter.
        cv.rectangle(donor,(10,140),(305,245),0,2)
        region=dict(id='known',export_kind='tight_text',bbox_xyxy=[12,25,53,75])
        result=prepare(plate,donor,[region],[])
        white=white_pixels(result)
        self.assertTrue(white[69,170])
        self.assertTrue(white[80,171])
        self.assertFalse(white[139,100])
        self.assertFalse(white[142,100])

    def test_uniform_outlined_punctuation_gets_white_face(self):
        p=np.full((90,100,3),70,np.uint8)
        d=np.full_like(p,255)
        cv.ellipse(d,(50,45),(17,15),0,0,360,0,-1)
        cv.ellipse(d,(50,45),(12,11),0,0,360,(255,255,255),-1)
        region=dict(id='mark',export_kind='tight_sfx',bbox_xyxy=[25,20,75,70])
        result=prepare(p,d,[region],[])
        self.assertTrue(white_pixels(result)[45,50])
        self.assertFalse(white_pixels(result)[45,33])

    def test_narrow_black_counters_get_inner_separation_despite_matte(self):
        p=np.full((100,120,3),62,np.uint8)
        d=np.full_like(p,255)
        cv.rectangle(d,(20,20),(90,80),(0,0,0),-1)
        # Two fine counters have weak dark JPEG/AA edges; only the center
        # is close to white. A weak-alpha topology would swallow them.
        d[38:41,35:73]=170
        d[39,36:72]=248
        d[52:55,35:73]=170
        d[53,36:72]=248
        region=dict(id='dense',export_kind='tight_sfx',bbox_xyxy=[14,15,96,86])
        on=prepare(p,d,[region],[])
        off=prepare(p,d,[region],[dict(id='dense',white_outline_px=0)])
        # No solid counters are filled; only white edges beneath AA pixels.
        self.assertFalse(on['direct_fill_pixels'].get('dense'))
        self.assertGreater(on['direct_alpha'][38,50],off['direct_alpha'][38,50])
        self.assertGreater(on['direct_rgb'][38,50].min(),off['direct_rgb'][38,50].min())
        self.assertTrue(np.all(on['direct_rgb'][45,50]==0))
        self.assertEqual(on['direct_alpha'][45,50],1.)

    def test_weak_bridge_does_not_hide_an_open_internal_edge(self):
        p=np.full((100,120,3),70,np.uint8)
        d=np.full_like(p,255)
        cv.rectangle(d,(25,20),(90,80),(0,0,0),-1)
        # Open slot through the right of the glyph; a faint matte strip
        # bridges the mouth without forming an actual black stroke.
        d[46:52,48:100]=255
        d[46:52,87:89]=185
        region=dict(id='slot',export_kind='tight_sfx',bbox_xyxy=[15,15,100,85])
        result=prepare(p,d,[region],[])
        self.assertFalse(result['direct_fill_pixels'].get('slot'))
        self.assertTrue(white_pixels(result)[46,68])
        self.assertTrue(white_pixels(result)[51,68])
        self.assertTrue(np.all(result['direct_rgb'][44,68]==0))

    def test_parent_container_does_not_swallow_external_unrelated_glyph(self):
        gray=np.full((300,370),255,np.uint8)
        cv.rectangle(gray,(50,40),(218,264),0,4)
        gray[36:45,101:103]=255
        # Long appendage obscures the source paper's outer contour.
        cv.line(gray,(218,180),(280,180),0,2)
        cv.rectangle(gray,(280,163),(332,204),0,-1)
        for x,y in ((75,80),(150,85),(94,136),(160,163),(104,223)):
            cv.rectangle(gray,(x,y),(x+21,y+20),0,-1)
        m=automatic_outline_paper(gray,(255-gray).astype(np.float32)/255,[],None)
        self.assertTrue(m[169,168])
        self.assertFalse(m[177,317])


if __name__=='__main__':
    unittest.main()
