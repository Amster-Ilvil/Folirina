"""Generic compound white-face, aperture and source-rim regressions."""
import unittest
import cv2 as cv
import numpy as np
from manga_hd_transfer.roundtrip_full_sheet import prepare
from manga_hd_transfer.roundtrip_lettering_defaults import opaque_white_faces
from manga_hd_transfer.roundtrip_ink_palette import outlined_face_inner_stroke
from manga_hd_transfer.roundtrip_lettering_topology import _residual_frame_strokes

class CompoundShellTest(unittest.TestCase):
    def test_concave_compound_white_body_with_three_true_counters(self):
        d=np.full((260,280,3),255,np.uint8)
        outer=np.array([[30,35],[90,35],[90,18],[140,18],[140,43],[214,43],
                        [214,91],[170,91],[170,151],[240,151],[240,184],
                        [161,184],[161,217],[105,217],[105,171],[30,171]],np.int32)
        m=cv.fillPoly(np.zeros(d.shape[:2],np.uint8),[outer],1)
        d[m>0]=0
        inside=cv.erode(m,cv.getStructuringElement(cv.MORPH_ELLIPSE,(11,11)))>0
        d[inside]=255
        # Three independent nested dark counter islands, including one
        # triangular shape. They are not dialogue printed inside a balloon.
        for a,b in (((48,51),(68,126)),((113,53),(145,82)),((117,122),(148,153))):
            cv.rectangle(d,a,b,0,5)
        # Additional sibling chamber supports the thick outline family.
        cv.rectangle(d,(178,104),(225,137),0,5)
        f=opaque_white_faces(d)
        self.assertTrue(f[94,99])
        self.assertFalse(f[90,58])
        r={'id':'word','bbox_xyxy':[20,12,250,230],'export_kind':'tight_sfx'}
        for mode in ('auto','white','solid_white'):
            p=prepare(np.full_like(d,135),d,[r],[{'id':'word','ink_fill':mode}])
            self.assertEqual(float(p['direct_alpha'][94,99]),1.)
            self.assertLess(p['direct_rgb'][51,55].max(),25)

    def test_auto_thin_nested_aperture_does_not_grow_extra_rim(self):
        a=np.zeros((200,220),np.float32)
        cv.rectangle(a,(15,15),(205,185),1,4)
        cv.rectangle(a,(62,57),(158,143),1,4)
        face=np.zeros(a.shape,np.uint8)
        cv.rectangle(face,(17,17),(203,183),1,-1)
        cv.rectangle(face,(60,55),(160,145),0,-1)
        rgb=np.zeros((*a.shape,3),np.uint8)
        m=outlined_face_inner_stroke(a,rgb,face>0,np.ones_like(a,bool))
        self.assertEqual(float(m.sum()),0.)
        # Manual explicit inner-rim command stays available.
        m=outlined_face_inner_stroke(a,rgb,face>0,np.ones_like(a,bool),width=3)
        self.assertGreater(float(m.sum()),0.)
        self.assertFalse(np.any(m[a>=.52]))

    def test_source_backed_straight_frame_spur_is_removed_not_glyph(self):
        strong=np.zeros((170,170),np.uint8)
        cv.rectangle(strong,(20,10),(140,150),1,2)
        cv.ellipse(strong,(47,75),(30,23),0,0,360,1,5)
        face=np.zeros_like(strong);cv.ellipse(face,(47,75),(27,20),0,0,360,1,-1)
        # Already verified frame pixels outside selected boundary stretch.
        removed=np.zeros_like(strong)
        removed[:45]=strong[:45];removed[126:]=strong[126:]
        removed[:,139:]=strong[:,139:]
        _,lab,stats,_=cv.connectedComponentsWithStats(strong,connectivity=8)
        guide=np.array([[20,10],[140,10],[140,150],[20,150]],np.int32)
        out=_residual_frame_strokes(strong>0,lab,stats,removed>0,[(guide,cv.boundingRect(guide))],face>0)
        self.assertTrue(out[114,20])
        self.assertFalse(out[75,75])
        self.assertFalse(np.any(out&(face>0)))

    def test_empty_parent_routes_white_fill_to_unique_outlined_child(self):
        from manga_hd_transfer.roundtrip_editable_ownership import redundant_empty_outline_aliases
        a=np.zeros((140,240),np.float32);owners=np.zeros(a.shape,np.int32);f=np.zeros(a.shape,np.uint8)
        cv.rectangle(a,(140,38),(213,99),1,5)
        cv.rectangle(f,(143,41),(210,96),1,-1)
        owners[a>.3]=2
        # A tiny left independent dialogue layer may be inside the broader
        # source SFX envelope; it is not authorized to merge.
        a[45:60,20:28]=1;owners[45:60,20:28]=3
        regions=[dict(id='wide',bbox_xyxy=[10,15,230,120],export_kind='tight_sfx'),
                 dict(id='actual',bbox_xyxy=[130,25,225,110],export_kind='tight_sfx'),
                 dict(id='dialogue',bbox_xyxy=[10,30,40,70],export_kind='koharu_bubble')]
        edits={'wide':{'id':'wide','ink_fill':'white'},'actual':{'id':'actual'},'dialogue':{'id':'dialogue'}}
        alias,style=redundant_empty_outline_aliases(owners,{'wide':1,'actual':2,'dialogue':3,'unassigned':4},a,
                    f>0,f.astype(np.int32),regions,edits,{})
        self.assertEqual(alias,{'wide':'actual'})
        self.assertEqual(style['actual']['ink_fill'],'white')
        self.assertNotIn('dialogue',style)
        self.assertNotIn('ink_fill',edits['actual'])
        self.assertTrue((owners[45:60,20:28]==3).all())

if __name__=='__main__':unittest.main()
