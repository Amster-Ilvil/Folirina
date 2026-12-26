"""Source-backed donor container subtraction preserves complete lettering."""
import unittest
import cv2 as cv
import numpy as np
from manga_hd_transfer.roundtrip_full_sheet import prepare
from manga_hd_transfer.roundtrip_lettering_topology import text_only_donor
from manga_hd_transfer.roundtrip_direct_white import render


class DonorContainersTest(unittest.TestCase):
    def fixture(self, *, broken=False, ellipse=False):
        d=np.full((300,400,3),255,np.uint8)
        boundary=np.zeros(d.shape[:2],np.uint8)
        if ellipse:
            poly=cv.ellipse2Poly((192,140),(104,110),0,0,360,4)
            cv.polylines(boundary,[poly],True,255,3)
        else:
            poly=np.array([[75,30],[280,30],[280,250],[75,250]],np.int32)
            cv.polylines(boundary,[poly],True,255,3)
        if broken:boundary[115:130,:]=0
        d[boundary>0]=0
        strokes=np.zeros_like(boundary)
        for y in (55,83,115,147,177,207):
            cv.rectangle(strokes,(157,y),(181,y+9),255,-1)
        # Large outlined SFX outside container, touches the old text scope
        # without ever being part of the corresponding frame.
        cv.rectangle(strokes,(315,75),(385,145),255,5)
        cv.line(strokes,(315,111),(385,111),255,5)
        d[strokes>0]=0
        r=dict(id='container',bbox_xyxy=[140,45,195,231],
               export_outline=poly.tolist(),export_kind='koharu_bubble')
        return d,boundary>0,strokes>0,r

    def test_known_closed_and_open_boundary_and_detached_fill(self):
        for broken,ellipse in ((False,False),(True,False),(False,True),(True,True)):
            d,frame,glyphs,r=self.fixture(broken=broken,ellipse=ellipse)
            with self.subTest(broken=broken,ellipse=ellipse):
                plate=np.full_like(d,63)
                p=prepare(plate,d,[r],[])
                final,*_=render(plate,p)
                self.assertLess(np.count_nonzero(p['direct_alpha'][frame]>.14),.02*frame.sum())
                self.assertTrue((p['direct_alpha'][glyphs]>=.99).all())
                self.assertEqual(int(final[100,350].min()),255)
                self.assertEqual(int(final[130,230].min()),63)
                cleaned=text_only_donor(d,[r])
                self.assertTrue((cleaned[glyphs]==d[glyphs]).all())
                self.assertGreater(np.mean(cleaned[frame]==255),.98)
                np.testing.assert_array_equal(p['cleaned'],plate)
                self.assertTrue(np.all(d[frame]==0))

    def test_unmarked_container_requires_several_separate_ink_masses(self):
        d,frame,glyphs,r=self.fixture()
        r.pop('export_outline')
        p=prepare(np.full_like(d,63),d,[r],[])
        self.assertLess(np.count_nonzero(p['direct_alpha'][frame]>.14),.03*frame.sum())
        self.assertTrue((p['direct_alpha'][glyphs]>=.99).all())

    def test_real_rgba_paper_background_removed(self):
        d,frame,glyphs,r=self.fixture()
        a=np.zeros(d.shape[:2],np.uint8)
        cv.fillPoly(a,[np.asarray(r['export_outline'],np.int32)],255)
        a[frame|glyphs]=255
        rgba=np.dstack((d,a))
        p=prepare(np.full_like(d,63),rgba,[r],[])
        self.assertLess(np.count_nonzero(p['direct_alpha'][frame]>.14),.02*frame.sum())
        self.assertTrue((p['direct_alpha'][glyphs]>=.99).all())
        self.assertEqual(float(p['direct_alpha'][130,230]),0.)

    def test_new_frame_around_source_open_text_is_removed_not_text(self):
        d=np.full((220,230,3),255,np.uint8)
        cv.rectangle(d,(51,40),(178,170),0,2)
        cv.rectangle(d,(95,87),(133,120),0,3)
        cv.line(d,(95,102),(133,102),0,3)
        base=np.full_like(d,185)
        # Source detector describes only original open text, not new frame.
        r=dict(id='open', bbox_xyxy=[85,75,145,133], export_kind='tight_sfx')
        p=prepare(base,d,[r],[],source=base)
        self.assertEqual(float(p['direct_alpha'][40,110]),0.)
        self.assertEqual(float(p['direct_alpha'][102,110]),1.)
        self.assertEqual(int(p['direct_rgb'][102,110].max()),0)
        cleaned=text_only_donor(d,[r],source=base)
        self.assertTrue((cleaned[40,110]==255).all())
        self.assertTrue((cleaned[102,110]==0).all())

    def test_ordinary_direct_and_reviewed_render_skip_donor_borders(self):
        from manga_hd_transfer.roundtrip_direct_white import masks_and_matte
        from manga_hd_transfer.roundtrip_white_layer import prepare_white_layer,render_white_layer
        d,frame,glyphs,r=self.fixture()
        b=r['bbox_xyxy']
        r.update(shape=b,gemini_context_bbox_xyxy=[60,20,290,265],label='text',origin='koharu')
        plate=np.full_like(d,240)
        source=plate.copy()
        source[frame]=0
        for y in (65,95,125,155,185,215):
            cv.rectangle(source,(151,y),(158,y+8),(0,0,0),-1)
        cov=np.ones(d.shape[:2],bool)
        direct=masks_and_matte(source,d,cov,[r],[],existing_plate=plate)
        direct_final,*_=render(source,direct)
        self.assertEqual(float(direct['direct_alpha'][40,75]),0.)
        self.assertLess(int(direct_final[55,165].max()),35)
        row=dict(id='container',origin='manual',kind='layered_ink',approved=True,
                 clear=b,donor=[60,20,290,265],ink_fill='hollow',white_outline_px=0)
        prep=prepare_white_layer(source,d,cov,[r],[row],{},automatic=True,imported=plate)
        self.assertEqual(len(prep['plans']),1)
        final,*_=render_white_layer(source,d,prep)
        self.assertTrue((final[40,75]==240).all())
        self.assertLess(int(final[55,165].max()),35)
