"""Temporary multi-box selection followed by atomic independent styling."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
import uuid
import cv2 as cv
import numpy as np
from PIL import Image
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt,QPointF
from PySide6.QtTest import QTest
from manga_hd_transfer.gui_qt import StudioWindow
from manga_hd_transfer import roundtrip_workspace as ws,roundtrip_service as service
from manga_hd_transfer import roundtrip_imported_clean as imported
from manga_hd_transfer.roundtrip_restore import RestoreState
from manga_hd_transfer.roundtrip_layer_archive import archive_path
from manga_hd_transfer.roundtrip_free_layers import mark_placement

class StyleBatchTest(unittest.TestCase):
    def fixture(self,root,staging,name):
        src=root/'00_原图'/f'{name}.png'
        plate=np.full((120,245,3),95,np.uint8);original=plate.copy()
        donor=np.full_like(plate,255);regions=[]
        for key,x in [('a',20),('b',95),('c',170)]:
            cv.rectangle(original,(x,35),(x+35,75),(0,0,0),-1)
            cv.rectangle(donor,(x+2,38),(x+32,72),(0,0,0),-1)
            box=[x-3,29,x+39,79]
            regions.append(dict(id=key,label='sfx',origin='manual',bbox_xyxy=box,shape=box,
                gemini_context_bbox_xyxy=box,export_kind='tight_reviewed',export_margin=4))
        Image.fromarray(original).save(src)
        clean=staging/f'clean-{name}.png';Image.fromarray(plate).save(clean);imported.import_page(src,clean,root)
        meta=dict(service.manual_meta(src),regions=regions,export_revision=uuid.uuid4().hex,detection_attempted=True)
        ex=service.write_export(original,meta,src,root);meta=json.loads(service.workspace_sidecar(root,ex).read_text())
        ret=service.workspace_path(root,Path('02_导入回传')/src.name);aligned=service.workspace_path(root,Path('02_配准预览')/src.name)
        service.save_png(ret,donor);service.save_png(aligned,donor)
        reg=dict(path=aligned,return_sha256=service.sha(ret),aligned_sha256=service.sha(aligned),
                 metrics=dict(origin='verified_white_text_layer',matte=255))
        edits=RestoreState.edit_rows(meta)
        for e in edits:e['kind']='layered_ink'
        review=dict(source_sha256=meta['source_sha256'],return_rel=ret.relative_to(root).as_posix(),
                    aligned_sha256=reg['aligned_sha256'],return_sha256=reg['return_sha256'],metrics=reg['metrics'],
                    edits=edits,regions=meta['regions'],direct_unchecked=True,direct_excluded=[],export_revision=meta['export_revision'])
        service.save_document(service.workspace_path(root,Path('复核记录')/f'{name}.json'),review)
        return src
    def test_real_controls_stage_then_apply_exact_targets(self):
        with tempfile.TemporaryDirectory() as tm,patch.dict(os.environ,{'XDG_CONFIG_HOME':tm}):
            staging=Path(tm);root=ws.create(staging/'workspaces','style-batch')
            src=self.fixture(root,staging,'one');other=self.fixture(root,staging,'two')
            ws.write_queue(root,[src,other])
            app=QApplication.instance() or QApplication([])
            win=StudioWindow();win.resize(1180,800);win.show();win.show_page_key('roundtrip');app.processEvents()
            page=win.loaded_page('roundtrip')
            def idle():
                until=time.monotonic()+25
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
                # Pre-paste selection and staged controls must not save anything.
                page.book.setCurrentItem(page.pages['one']['item']);app.processEvents()
                page.view.setCurrentIndex(2);page.inspector_tabs.setCurrentIndex(page.clean_tools_tab);app.processEvents()
                review=page.review_path(page.current());raw=review.read_bytes()
                click(page.style_multi_check)
                canvas(30,50);canvas(110,50)
                self.assertEqual({e['id'] for e in page._style_batch_members()},{'a','b'})
                self.assertEqual(review.read_bytes(),raw)
                page.ink_outline_px.setValue(2);app.processEvents();self.assertEqual(review.read_bytes(),raw)
                click(page.apply_ink_style_btn)
                saved=json.loads(review.read_text());self.assertFalse(saved['direct_excluded'])
                self.assertEqual([e.get('white_outline_px') for e in saved['edits']],[2,2,None])
                self.assertTrue(all(not e.get('ink_style_group') for e in saved['edits']))
                click(page.style_multi_check)
                page.start_direct_finish();idle()
                row=page.current();output=row['direct_output'];arc=archive_path(root,output);receipt=service.workspace_sidecar(root,output)
                old=layers(arc);orig=np.asarray(Image.open(output).convert('RGB'))
                before={p:service.sha(p) for p in (output,arc,review,receipt)}
                old_rec=json.loads(receipt.read_text())
                page.view.setCurrentIndex(3);click(page.style_multi_check)
                canvas(30,50)
                page.table.scrollToItem(page.table.item(1,1));app.processEvents()
                QTest.mouseClick(page.table.viewport(),Qt.MouseButton.LeftButton,pos=page.table.visualItemRect(page.table.item(1,1)).center());app.processEvents()
                self.assertEqual({e['id'] for e in page._style_batch_members()},{'a','b'})
                # Selection and width staging leave output and approval untouched.
                page.ink_outline_px.setValue(5);app.processEvents()
                self.assertEqual(before,{p:service.sha(p) for p in before})
                click(page.apply_ink_style_btn)
                new=layers(arc);self.assertEqual({k for k in old if not same(old[k],new[k])},{'a','b'})
                updated=json.loads(receipt.read_text());affected=np.zeros(orig.shape[:2],bool)
                for k in ('a','b'):
                    mark_placement(affected,old[k],next(e for e in old_rec['regions'] if e['id']==k))
                    mark_placement(affected,new[k],next(e for e in updated['regions'] if e['id']==k))
                self.assertFalse(np.any(np.any(orig!=np.asarray(Image.open(output).convert('RGB')),axis=2)[~affected]))
                click(page.block_ink_preset)
                new2=layers(arc);self.assertEqual({k for k in new if not same(new[k],new2[k])},{'a','b'})
                saved=json.loads(review.read_text());self.assertTrue(all(not e.get('ink_style_group') for e in saved['edits']))
                self.assertEqual([e.get('ink_palette',{}).get('contrast') for e in saved['edits']],['block','block',None])
                # Page switch clears transient selection, cannot affect next page.
                page.book.setCurrentItem(page.pages['two']['item']);app.processEvents()
                self.assertFalse(page._style_batch_members());self.assertFalse(page._style_batch_ids)
                click(page.style_multi_check);self.assertFalse(page.style_multi_check.isChecked())
            finally:win.close();app.processEvents()

if __name__=='__main__': unittest.main()
