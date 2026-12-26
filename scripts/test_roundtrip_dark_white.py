"""Uniform-white preset: real Qt action, atomic selection, exact cancellation,
and topology-sensitive recovery without painting open gaps."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import json, tempfile,time,unittest
from pathlib import Path
from unittest.mock import patch
import cv2 as cv
import numpy as np
from PIL import Image
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt,QPointF
from PySide6.QtTest import QTest
from manga_hd_transfer.gui_qt import StudioWindow
from manga_hd_transfer import roundtrip_workspace as ws,roundtrip_service as service
from manga_hd_transfer.roundtrip_layer_archive import archive_path
from manga_hd_transfer.roundtrip_free_layers import mark_placement
from manga_hd_transfer.roundtrip_dark_white import render
from manga_hd_transfer.roundtrip_white_body_recovery import restore
from manga_hd_transfer.roundtrip_ink_palette import validated_palette,without_dark_white
import test_roundtrip_style_batch as fixtures

class DarkWhiteTest(unittest.TestCase):
    def test_raw_white_core_and_no_foreign_pixels(self):
        a=np.zeros((64,120),np.float32)
        # Two disjoint groups on opposite background tones.
        cv.rectangle(a,(10,8),(27,52),1,-1)
        cv.rectangle(a,(75,12),(96,48),1,-1)
        raw=np.zeros((*a.shape,3),np.uint8)
        donor=np.uint8(np.rint(255*(1-a[...,None])+raw*a[...,None]))
        plate=np.full_like(raw,15);plate[:,60:]=235;permit=np.ones(a.shape,bool)
        permit[:,99:]=False
        result,color,m=render(donor,a,raw,plate,permit,a,raw,None)
        self.assertTrue(np.all(color[a==1]==255))
        self.assertTrue(np.all(result[a==1]==1))
        self.assertFalse(np.any(result[:,99:]))
        self.assertFalse(np.any(result[0,:]))
        self.assertFalse(m['outlined'])
        self.assertTrue(m['outline_pixels']>0)
        again,col2,m2=render(donor,a,raw,plate,permit,a,raw,None)
        self.assertTrue(np.array_equal(result,again))
        self.assertTrue(np.array_equal(color,col2))
    def test_closed_thin_stroke_and_open_hole(self):
        # A verified large white chamber plus missed narrow enclosed strip.
        # The area at the outside is explicitly open and must not be filled.
        h,w=62,80;raw=np.full((h,w,3),255,np.uint8)
        cv.rectangle(raw,(7,7),(60,52),(0,0,0),-1)
        raw[11:38,11:55]=255
        raw[40:43,16:32]=255
        raw[49:54,49:54]=255 # white cut open to external background
        gray=cv.cvtColor(raw,cv.COLOR_RGB2GRAY);a=(gray<170).astype(np.float32)
        face=np.zeros((h,w),bool);face[11:38,11:55]=True
        C=raw.copy();A=a.copy();A[face]=1
        layer=([0,0,w,h],A,C,[w/2,h/2])
        new,info=restore(layer,raw,face,a)
        self.assertTrue(np.all(new[1][40:43,16:32]==1))
        self.assertTrue(np.all(new[2][40:43,16:32]==255))
        self.assertTrue(np.all(new[1][49:54,49:54]==0))
        self.assertEqual(info['repair_pixels'],48)
        permit=np.ones((h,w),bool);permit[40:43,16:32]=False
        blocked,_=restore(layer,raw,face,a,permit=permit)
        self.assertTrue(np.array_equal(blocked[1],A))
    def test_mixed_outlined_and_independent_solid(self):
        a=np.zeros((70,160),np.float32)
        for x in (8,48):
            cv.rectangle(a,(x,8),(x+30,53),1,-1)
            a[12:50,x+4:x+27]=0
        cv.rectangle(a,(110,15),(130,45),1,-1)
        raw=np.zeros((*a.shape,3),np.uint8);donor=np.uint8(np.rint(255*(1-a[...,None])))
        donor=np.repeat(donor,3,axis=2) if donor.shape[-1]==1 else donor
        plate=np.full_like(raw,20);permit=np.ones(a.shape,bool)
        evidence=np.zeros(a.shape,bool)
        for x in (8,48):evidence[12:50,x+4:x+27]=True
        auto=a.copy();auto[evidence]=1.;rgb=raw.copy();rgb[evidence]=255
        A,C,m=render(donor,a,raw,plate,permit,auto,rgb,evidence)
        self.assertTrue(m['outlined'])
        self.assertTrue(np.all(C[15:46,110:131]==255))
        self.assertTrue(np.all(C[8:11,8:39]==0))
        self.assertTrue(np.all(A[evidence]==1))
    def test_restore_marker(self):
        p=validated_palette({'contrast':'dark_white','before_dark_contrast':'adaptive','outline':'#FFFFFF','sides':'both'})
        self.assertEqual(without_dark_white(p),{'contrast':'adaptive','outline':'#FFFFFF','sides':'both'})
        with self.assertRaises(ValueError):validated_palette({'contrast':'adaptive','before_dark_contrast':'none'})
    def test_qt_real_button_batch_toggle_and_cancel(self):
        with tempfile.TemporaryDirectory() as tm,patch.dict(os.environ,{'XDG_CONFIG_HOME':tm}):
            staging=Path(tm);root=ws.create(staging/'workspaces','dark-white')
            fixture=fixtures.StyleBatchTest();src=fixture.fixture(root,staging,'one');other=fixture.fixture(root,staging,'two')
            ws.write_queue(root,[src,other])
            app=QApplication.instance() or QApplication([])
            win=StudioWindow();win.resize(1180,800);win.show();win.show_page_key('roundtrip');app.processEvents()
            page=win.loaded_page('roundtrip')
            def idle():
                until=time.monotonic()+30
                while time.monotonic()<until:
                    app.processEvents()
                    if page._task is None:app.processEvents();return
                    time.sleep(.01)
                self.fail(page.status.text())
            def click(button):
                self.assertTrue(button.isEnabled(),button.text())
                QTest.mouseClick(button,Qt.MouseButton.LeftButton);app.processEvents();idle()
            def layers(arc):
                with np.load(arc,allow_pickle=False) as a:
                    m=json.loads(a['m'].tobytes())
                    return {x[0]:(x[1],a[f'a{i}'].copy(),a[f'c{i}'].copy(),x[2]) for i,x in enumerate(m['layers'])}
            def same(a,b):
                return a[0]==b[0] and np.array_equal(a[1],b[1]) and np.array_equal(a[2],b[2]) and a[3]==b[3]
            def canvas(x,y):
                pos=page.canvas.mapFromScene(QPointF(x,y));self.assertTrue(page.canvas.viewport().rect().contains(pos))
                QTest.mouseClick(page.canvas.viewport(),Qt.MouseButton.LeftButton,pos=pos);app.processEvents()
            try:
                page.open_portable_workspace(root);idle()
                page.book.setCurrentItem(page.pages['one']['item']);app.processEvents()
                page.view.setCurrentIndex(2);page.inspector_tabs.setCurrentIndex(page.clean_tools_tab);app.processEvents()
                review=page.review_path(page.current())
                page.start_direct_finish();idle()
                row=page.current();output=row['direct_output'];arc=archive_path(root,output);receipt=service.workspace_sidecar(root,output)
                orig=np.asarray(Image.open(output).convert('RGB'));old=layers(arc)
                old_rec=json.loads(receipt.read_text());old_review=json.loads(review.read_text())
                page.view.setCurrentIndex(3);click(page.style_multi_check);canvas(30,50);canvas(110,50)
                self.assertEqual({e['id'] for e in page._style_batch_members()},{'a','b'})
                click(page.dark_white_preset)
                new=layers(arc);updated=json.loads(receipt.read_text());saved=json.loads(review.read_text())
                self.assertEqual({k for k in old if not same(old[k],new[k])},{'a','b'})
                self.assertEqual([e.get('ink_palette',{}).get('contrast') for e in saved['edits']],['dark_white','dark_white',None])
                self.assertEqual(page.dark_white_preset.text(),'取消深底白字')
                affected=np.zeros(orig.shape[:2],bool)
                for k in ('a','b'):
                    mark_placement(affected,old[k],next(e for e in old_rec['regions'] if e['id']==k))
                    mark_placement(affected,new[k],next(e for e in updated['regions'] if e['id']==k))
                    A,C=new[k][1:3]
                    self.assertTrue(np.any((A>=.99)&(C.min(2)==255)))
                self.assertFalse(np.any(np.any(orig!=np.asarray(Image.open(output).convert('RGB')),axis=2)[~affected]))
                click(page.dark_white_preset)
                cancelled=layers(arc)
                self.assertTrue(all(same(old[k],cancelled[k]) for k in old))
                self.assertTrue(np.array_equal(orig,np.asarray(Image.open(output).convert('RGB'))))
                self.assertEqual([e.get('ink_palette',{}) for e in json.loads(review.read_text())['edits']],
                                 [e.get('ink_palette',{}) for e in old_review['edits']])
                click(page.contrast_ink_preset)
                adaptive=layers(arc);adaptive_image=np.asarray(Image.open(output).convert('RGB'))
                click(page.dark_white_preset)
                self.assertEqual([e.get('ink_palette',{}).get('before_dark_contrast') for e in json.loads(review.read_text())['edits']],['adaptive','adaptive',None])
                click(page.dark_white_preset)
                self.assertTrue(all(same(adaptive[k],layers(arc)[k]) for k in adaptive))
                self.assertTrue(np.array_equal(adaptive_image,np.asarray(Image.open(output).convert('RGB'))))
                page.book.setCurrentItem(page.pages['two']['item']);app.processEvents()
                self.assertFalse(page._style_batch_members())
            finally:win.close();app.processEvents()
if __name__=='__main__':unittest.main()
