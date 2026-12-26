"""All-page direct action: run the actual Qt button and compositor."""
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
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from manga_hd_transfer.gui_qt import StudioWindow
from manga_hd_transfer import roundtrip_workspace as ws, roundtrip_service as service
from manga_hd_transfer import roundtrip_imported_clean as imported, roundtrip_clean_preview as clean
from manga_hd_transfer.roundtrip_restore import RestoreState
from manga_hd_transfer.roundtrip_style_preferences import LETTERING_STYLE_REVISION


class BatchDirectTest(unittest.TestCase):
    @staticmethod
    def _fixture(root,staging,name,tint):
        src=root/'00_原图'/f'{name}.png'
        plate=np.full((140,180,3),tint,np.uint8)
        original=plate.copy()
        cv.rectangle(original,(24,32),(60,70),(0,0,0),-1)
        cv.rectangle(original,(95,32),(130,70),(0,0,0),-1)
        Image.fromarray(original).save(src)
        pending=staging/f'clean-{name}.png'
        Image.fromarray(plate).save(pending)
        imported.import_page(src,pending,root)
        regions=[]
        for key,box in (('a',[22,30,68,78]),('b',[90,30,138,78])):
            regions.append(dict(id=key,label='sfx',origin='manual',
                                bbox_xyxy=box,shape=box,gemini_context_bbox_xyxy=box,
                                export_kind='tight_reviewed',export_margin=4))
        meta=dict(service.manual_meta(src),regions=regions,export_revision=uuid.uuid4().hex,
                  detection_attempted=True)
        ex=service.write_export(original,meta,src,root)
        meta=json.loads(service.workspace_sidecar(root,ex).read_text())
        donor=np.full_like(plate,255)
        cv.rectangle(donor,(25,35),(59,68),(0,0,0),-1)
        cv.rectangle(donor,(95,35),(129,68),(0,0,0),-1)
        ret=service.workspace_path(root,Path('02_导入回传')/src.name)
        aligned=service.workspace_path(root,Path('02_配准预览')/src.name)
        service.save_png(ret,donor)
        service.save_png(aligned,donor)
        reg=dict(path=aligned,return_sha256=service.sha(ret),aligned_sha256=service.sha(aligned),
                 metrics=dict(origin='verified_white_text_layer',matte=255))
        edits=RestoreState.edit_rows(meta)
        for e in edits:e['kind']='layered_ink'
        review=dict(source_sha256=meta['source_sha256'],
                    return_rel=ret.relative_to(root).as_posix(),aligned_sha256=reg['aligned_sha256'],
                    return_sha256=reg['return_sha256'],metrics=reg['metrics'],regions=meta['regions'],
                    edits=edits,direct_unchecked=False,direct_excluded=['b'],
                    export_revision=meta['export_revision'])
        service.save_document(service.workspace_path(root,Path('复核记录')/f'{name}.json'),review)
        return src

    def test_button_updates_all_pages_and_preserves_failed_old_output(self):
        with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,{'XDG_CONFIG_HOME':tmp}):
            staging=Path(tmp)
            root=ws.create(staging/'workspaces','batch')
            sources=[self._fixture(root,staging,'a',80),self._fixture(root,staging,'b',100)]
            missing=root/'00_原图'/'missing.png'
            Image.new('RGB',(140,180),(66,66,66)).save(missing)
            ws.write_queue(root,[*sources,missing])
            app=QApplication.instance() or QApplication([])
            win=StudioWindow();win.show();win.show_page_key('roundtrip')
            app.processEvents()
            page=win.loaded_page('roundtrip')
            def idle():
                deadline=time.monotonic()+20
                while time.monotonic()<deadline:
                    app.processEvents()
                    if page._task is None:return
                    time.sleep(.01)
                self.fail('batch timed out')
            def press():
                page.configure_buttons()
                app.processEvents()
                self.assertTrue(page.batch_direct_finish_btn.isVisible())
                self.assertTrue(page.batch_direct_finish_btn.isEnabled())
                self.assertIn('2/3',page.batch_direct_finish_btn.text())
                QTest.mouseClick(page.batch_direct_finish_btn,Qt.MouseButton.LeftButton)
                app.processEvents()
                self.assertIsNotNone(page._task)
                idle()
            try:
                page.open_portable_workspace(root);idle()
                self.assertFalse(page.pages['a']['direct_unchecked'])
                self.assertFalse(page.pages['b']['direct_unchecked'])
                # Button must still be available with a non-ready page selected.
                page.book.setCurrentItem(page.pages['missing']['item']);page.page_changed()
                inputs={p:service.sha(p) for p in root.rglob('*') if p.is_file()
                        and (p.parent.name in ('00_原图','02_导入回传','02_配准预览','08_手动清底图'))}
                press()
                report=page._last_direct_batch_report
                self.assertEqual(report['succeeded'],['a','b'])
                self.assertEqual(set(report['skipped']),{'missing'})
                self.assertFalse(report['failed'])
                self.assertTrue(page.pages['a']['direct_unchecked'])
                self.assertTrue(page.pages['b']['direct_unchecked'])
                self.assertEqual(page.current()['source'].stem,'a')
                for key in ('a','b'):
                    row=page.pages[key]
                    output=row['direct_output']
                    receipt=json.loads(service.workspace_sidecar(root,output).read_text())
                    self.assertEqual(receipt['excluded_regions'],['b'])
                    self.assertEqual(receipt['lettering_style_revision'],LETTERING_STYLE_REVISION)
                    self.assertEqual(receipt['output_sha256'],service.sha(output))
                    rendered=np.array(Image.open(output))
                    self.assertTrue(np.all(rendered[45,45]<10))
                    self.assertTrue(np.all(rendered[45,110]==(80 if key=='a' else 100)))
                # Save a true free-layer move/scale, then reload it from
                # disk before the batch. It must survive result refresh.
                from manga_hd_transfer import roundtrip_live_layout as layout
                arow=page.pages['a']
                state=layout.open_edit(arow['source'],arow['return'],arow['registered'],arow['meta'],
                                       root,arow['direct_output'],'a')
                moved=layout.apply_edit(state,(7,5),115)
                self.assertIsNotNone(moved)
                page.open_portable_workspace(root);idle()
                # Change the explicit style on one old result. An ordinary
                # "pending reviewed" batch would skip an already written page.
                arow=page.pages['a'];next(e for e in arow['edits'] if e['id']=='a')['white_outline_px']=0
                press()
                receipt=json.loads(service.workspace_sidecar(root,arow['direct_output']).read_text())
                entry=next(v for v in receipt['regions'] if v['id']=='a')
                self.assertEqual(entry['white_outline_pixels'],0)
                self.assertEqual(entry['paste_offset'],[7,5])
                self.assertEqual(entry['paste_scale'],115)
                # Independent failure: an input changed after restoration.
                old=Path(arow['direct_output']);old_hash=service.sha(old)
                aligned=arow['registered']['path'];saved=aligned.read_bytes()
                aligned.write_bytes(saved+b'change')
                try:
                    press()
                    report=page._last_direct_batch_report
                    self.assertEqual(set(report['failed']),{'a'})
                    self.assertEqual(report['succeeded'],['b'])
                    self.assertEqual(service.sha(old),old_hash)
                finally:aligned.write_bytes(saved)
                self.assertTrue(all(service.sha(p)==digest for p,digest in inputs.items()))

                # Stop the writer while the second page is preparing; the
                # first has committed, and the second must retain its result.
                old_b=service.sha(page.pages['b']['direct_output'])
                original_prepare=clean.prepare
                gate=[]
                def delayed_prepare(source,*args,**kwargs):
                    if Path(source).stem=='b':
                        gate.append(True)
                        deadline=time.monotonic()+8
                        while not kwargs['stopped']() and time.monotonic()<deadline:time.sleep(.01)
                        if kwargs['stopped']():return None
                    return original_prepare(source,*args,**kwargs)
                with patch.object(clean,'prepare',delayed_prepare):
                    QTest.mouseClick(page.batch_direct_finish_btn,Qt.MouseButton.LeftButton)
                    end=time.monotonic()+10
                    while not gate and time.monotonic()<end:app.processEvents();time.sleep(.01)
                    self.assertTrue(gate)
                    page.stop();idle()
                report=page._last_direct_batch_report
                self.assertTrue(report['cancelled'])
                self.assertEqual(report['succeeded'],['a'])
                self.assertEqual(report['pending'],['b'])
                self.assertEqual(service.sha(page.pages['b']['direct_output']),old_b)
                self.assertTrue(all(service.sha(p)==digest for p,digest in inputs.items()))
                page.open_portable_workspace(root);idle()
                for key in ('a','b'):
                    self.assertTrue(page.pages[key]['direct_unchecked'])
                    self.assertEqual(page.pages[key]['direct_excluded'],{'b'})
                    self.assertTrue(page.pages[key]['direct_output'].is_file())
            finally:
                if page._task:
                    page._task.requestInterruption();page._task.wait(3000);app.processEvents()
                win.close()


if __name__=='__main__':
    unittest.main()
