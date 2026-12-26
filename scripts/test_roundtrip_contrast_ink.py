"""Opt-in readability preset: variable width, transparent counters, exact ink."""
import unittest
import cv2 as cv
import numpy as np
from manga_hd_transfer.roundtrip_ink_palette import contrast_ring,connected_text_backing,validated_palette,style_rgba
from manga_hd_transfer.roundtrip_full_sheet import prepare

class ContrastInkTest(unittest.TestCase):
    def test_local_width_preserve_pigment_and_hole(self):
        solid=np.zeros((220,310),bool)
        solid[30:70,30:65]=True
        solid[40:60,40:55]=False
        solid[100:105,100:104]=True
        solid[20:170,170:270]=True
        solid[40:150,190:250]=False
        permitted=np.ones_like(solid)
        permitted[:,280:]=False
        ring=contrast_ring(solid,permitted,8)
        self.assertGreater(ring[24,47],.6)
        self.assertLess(ring[95,101],.01)
        self.assertGreater(ring[98,101],.5)
        self.assertGreater(ring[12,220],.35)
        self.assertEqual(ring[10,220],0)
        self.assertEqual(ring[50,47],0) # deepest counter stays transparent
        self.assertEqual(ring[75,220],0)
        self.assertFalse(ring[:,280:].any())
        self.assertFalse(contrast_ring(solid,permitted,0).any())
        alpha=solid.astype(np.float32)
        rgb=np.full((*solid.shape,3),255,np.uint8);rgb[solid]=[25,50,75]
        palette=validated_palette(dict(sides='both',outline='#FFFFFF',contrast='adaptive'))
        styled,color=style_rgba(rgb,alpha,rgb,palette,8,permitted)
        np.testing.assert_array_equal(color[solid],rgb[solid])
        np.testing.assert_array_equal(styled[solid],alpha[solid])
        with self.assertRaises(ValueError):validated_palette({'contrast':'bad'})
    def test_compact_terminal_symbols_do_not_create_large_blobs_or_bridge(self):
        glyph=np.zeros((120,120),np.uint8)
        cv.rectangle(glyph,(30,10),(63,45),1,-1)
        cv.ellipse(glyph,(47,64),(14,11),0,0,360,1,1)
        cv.rectangle(glyph,(82,64),(88,76),1,-1)
        solid=glyph>0
        ring=contrast_ring(solid,np.ones_like(solid),8)
        # Tiny terminal punctuation stays smaller than the lettering rim.
        self.assertEqual(ring[70,93],0)
        self.assertEqual(ring[70,78],0)
        self.assertGreater(ring[70,89],0)
        self.assertLess(ring[49,47],.95)
        self.assertEqual(ring[80,47],0)

    def test_thin_parallel_strokes_are_not_dots_and_open_channels_stay_open(self):
        glyph=np.zeros((88,94),bool)
        glyph[15:18,26:57]=True
        glyph[25:28,29:54]=True
        glyph[36:39,24:59]=True
        glyph[49:53,39:43]=True  # independent terminal dot
        permit=np.ones_like(glyph)
        r=contrast_ring(glyph,permit,8)
        # A 3px horizontal stroke gets visible white along both edges,
        # not the old dot-like 1.5px halo. Keep its genuine channel open.
        self.assertGreaterEqual(r[19,40],.95)
        self.assertGreaterEqual(r[23,40],.95)
        self.assertEqual(r[21,40],0)
        self.assertGreaterEqual(r[30,40],.95)
        self.assertGreaterEqual(r[34,40],.95)
        self.assertEqual(r[31,40],0)
        self.assertEqual(r[32,40],0)
        self.assertEqual(r[47,32],0)
        self.assertEqual(r[55,41],0)
        rgb=np.zeros((*glyph.shape,3),np.uint8)
        a,c=style_rgba(rgb,glyph.astype(np.float32),rgb,
                       {'contrast':'adaptive','sides':'both'},8,permit)
        np.testing.assert_array_equal(c[glyph],0)
        self.assertTrue((a[glyph]==1).all())
        self.assertEqual(a[21,40],0)
        self.assertEqual(a[19,40],1)
        self.assertTrue(np.all(c[19,40]==255))

    def test_adjacent_punctuation_does_not_reduce_entire_dense_glyph(self):
        glyph=np.zeros((90,94),bool)
        glyph[15:45,20:50]=True
        glyph[20:27,25:32]=False
        glyph[20:39,38:45]=False
        glyph[32:40,25:32]=False
        dot=glyph.copy()
        dot[51:55,33:37]=True
        permitted=np.ones_like(glyph)
        plain=contrast_ring(glyph,permitted,8)
        adjacent=contrast_ring(dot,permitted,8)
        # A dot beneath the dense body must not globally shrink the
        # top/left white keyline. Only the actual facing gap is protected.
        np.testing.assert_array_equal(plain[:45,:],adjacent[:45,:])
        self.assertGreater(adjacent[12,35],.95)
        self.assertEqual(adjacent[48,35],0)
        self.assertEqual(adjacent[57,35],0)
        # A wide genuine counter still has an open middle.
        self.assertEqual(adjacent[29,41],0)

    def test_block_connects_glyphs_within_ink_envelope_only(self):
        solid=np.zeros((100,100),bool)
        solid[16:28,20:32]=True
        solid[34:46,20:32]=True
        solid[16:28,38:50]=True
        solid[34:46,38:50]=True
        permit=np.ones_like(solid);permit[30:32,41:43]=False
        plate=connected_text_backing(solid,permit,8)
        self.assertEqual(plate[24,35],1)
        self.assertEqual(plate[30,41],0)
        self.assertFalse(plate[:16].any());self.assertFalse(plate[46:].any())
        self.assertFalse(plate[:,:20].any());self.assertFalse(plate[:,50:].any())
        self.assertFalse(connected_text_backing(solid,permit,0).any())
        rgb=np.full((100,100,3),255,np.uint8);rgb[solid]=[5,7,9]
        a,c=style_rgba(rgb,solid.astype(np.float32),rgb,{'contrast':'block','sides':'both'},8,permit)
        np.testing.assert_array_equal(c[solid],rgb[solid]);self.assertEqual(a[24,35],1)

    def test_single_irregular_glyph_does_not_fill_empty_bottom_corners(self):
        # A tilted sound effect with one connected bold body and a detached
        # mark. A bounding rectangle would repaint a large triangular area.
        g=np.zeros((140,180),np.uint8)
        cv.line(g,(30,30),(115,48),1,7,cv.LINE_8)
        cv.line(g,(75,37),(56,115),1,7,cv.LINE_8)
        cv.line(g,(58,80),(95,82),1,7,cv.LINE_8)
        g[125:127,148:150]=1
        m=g>0;out=connected_text_backing(m,np.ones_like(m),8)
        self.assertEqual(out[108,110],0);self.assertEqual(out[110,32],0)
        self.assertEqual(out[120,140],0)
        self.assertTrue(out[m].all())
        self.assertLess(int(out.sum()),.45*(120-25)*(150-25))

    def test_staggered_vertical_columns_leave_short_column_bottom_clear(self):
        m=np.zeros((110,100),bool)
        for x,ys in ((18,(10,30,50,70)),(40,(10,30)),(62,(10,30,50))):
            for y in ys:m[y:y+14,x:x+14]=True
        out=connected_text_backing(m,np.ones_like(m),8)
        self.assertEqual(out[17,38],1)
        self.assertEqual(out[75,47],0);self.assertEqual(out[75,68],0)
        self.assertTrue(out[m].all())

    def test_rgb_matte_cleanup_preserves_true_ink_and_small_inner_spaces(self):
        donor=np.full((100,130,3),255,np.uint8)
        # A compact letter with a narrow counter, and a neighboring symbol.
        cv.rectangle(donor,(12,12),(42,46),(0,0,0),-1)
        cv.rectangle(donor,(25,17),(27,41),(255,255,255),-1)
        cv.rectangle(donor,(60,15),(86,46),(0,0,0),-1)
        donor[20:40,48:56]=237  # separated pale paper/JPEG contamination
        donor[34:40,102:108]=[230,240,250]  # genuinely colored, keep
        from manga_hd_transfer.roundtrip_full_sheet import white_matte
        rgb,alpha=white_matte(donor)
        permit=np.ones_like(alpha,bool)
        a,c=style_rgba(donor,alpha,rgb,{'contrast':'adaptive','sides':'both'},8,permit,clean_matte=True)
        from manga_hd_transfer.roundtrip_ink_palette import contrast_clean_matte
        self.assertEqual(contrast_clean_matte(donor,alpha)[30,52],0)
        if a[30,52]>0:np.testing.assert_array_equal(c[30,52],[255.]*3)
        self.assertEqual(a[28,26],1)
        np.testing.assert_array_equal(c[donor.max(2)==0],0)
        self.assertGreater(a[36,104],0)  # colored light pigment unchanged

    def test_connected_white_backing_masks_busy_plate_without_old_frame_cropping(self):
        yy,xx=np.indices((160,230));base=np.repeat(np.uint8(65+(xx%6<3)*115)[...,None],3,axis=2)
        donor=np.full_like(base,255)
        for x in (30,63,96):
            cv.rectangle(donor,(x,30),(x+25,56),(0,0,0),-1)
            cv.rectangle(donor,(x,65),(x+25,92),(0,0,0),-1)
        # Another region's real ink remains separate, plus white-matte noise
        cv.rectangle(donor,(180,36),(193,60),(0,0,0),-1)
        donor[65:69,51:57]=241
        regs=[dict(id='a',bbox_xyxy=[24,24,115,109],export_kind='tight_text'),
              dict(id='b',bbox_xyxy=[174,30,200,65],export_kind='tight_text')]
        p=prepare(base,donor,regs,[dict(id='a',ink_palette=dict(contrast='block',sides='both',outline='#FFFFFF'),white_outline_px=8)])
        # Every interior pixel between the text lines is opaque white, even
        # when the old box is narrower than the translated right column.
        a=p['direct_alpha'];rgb=p['direct_rgb']
        self.assertEqual(a[42,91],1);np.testing.assert_array_equal(rgb[42,91],[255]*3)
        self.assertEqual(a[60,119],1);np.testing.assert_array_equal(rgb[60,119],[255]*3)
        self.assertEqual(a[60,128],0)
        self.assertEqual(a[42,185],1);np.testing.assert_array_equal(rgb[42,185],0)
        np.testing.assert_array_equal(p['cleaned'],base)

    def test_explicit_black_recolor_never_promotes_near_white_dots(self):
        base=np.full((110,180,3),100,np.uint8)
        donor=np.full_like(base,255)
        for x in (20,70,120):
            cv.rectangle(donor,(x,25),(x+19,67),(0,0,0),-1)
        dots=[(46,20),(48,50),(97,43),(105,56),(145,70)]
        for x,y in dots:donor[y,x]=234
        regs=[dict(id='a',bbox_xyxy=[10,12,158,78],export_kind='tight_text')]
        for mode in (None,'adaptive','block'):
            pal={'face':'#000000'}
            if mode:pal.update(contrast=mode,sides='both',outline='#FFFFFF')
            p=prepare(base,donor,regs,[dict(id='a',ink_palette=pal,ink_fill='hollow',white_outline_px=8 if mode else 0)])
            a=p['direct_alpha'];c=p['direct_rgb']
            for x,y in dots:
                self.assertFalse(a[y,x]>.8 and c[y,x].max()<90,(mode,x,y))
            self.assertEqual(a[35,25],1);np.testing.assert_array_equal(c[35,25],0)
            # Raw archives remain available for non-destructive recovery.
            self.assertIn('a',p['base_ink_layers'])

    def test_opt_in_does_not_restyle_other_glyph_or_change_plate(self):
        page=np.full((180,300,3),80,np.uint8)
        donor=np.full_like(page,255)
        cv.rectangle(donor,(25,30),(75,80),(0,0,0),7)
        cv.rectangle(donor,(110,30),(135,65),(0,0,0),-1)
        cv.rectangle(donor,(230,35),(260,65),(0,0,0),-1)
        regions=[dict(id='a',bbox_xyxy=[18,20,84,90],export_kind='tight_sfx'),
                 dict(id='b',bbox_xyxy=[103,23,144,76],export_kind='tight_text',
                      export_outline=[[102,22],[144,22],[144,76],[102,76]]),
                 dict(id='c',bbox_xyxy=[222,25,270,75],export_kind='tight_text')]
        old=prepare(page,donor,regions,[])
        new=prepare(page,donor,regions,[dict(id='b',ink_palette=dict(contrast='adaptive',sides='both',outline='#FFFFFF'),white_outline_px=8)])
        np.testing.assert_array_equal(new['cleaned'],page)
        self.assertGreater(new['direct_outline_pixels']['b'],0)
        for key in ('a','c'):
            for field in ('alpha','rgb'):
                np.testing.assert_array_equal(old['styled_ink_layers'][key][field],new['styled_ink_layers'][key][field])
        # Transparent layer only; all original dark glyph pixels preserved.
        self.assertTrue(np.all(new['direct_rgb'][40:55,115:130]==0))
        disabled=prepare(page,donor,regions,[dict(id='b',ink_palette=dict(contrast='adaptive',sides='both'),white_outline_px=0)])
        self.assertEqual(disabled['direct_outline_pixels'].get('b',0),0)
if __name__=='__main__':unittest.main()
