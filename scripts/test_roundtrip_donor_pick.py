"""Independent donor-only scope: actual offscreen Qt operation plus persistence."""
from pathlib import Path
import os,json,tempfile,time,unittest
import cv2 as cv
import numpy as np
from PIL import Image
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from unittest.mock import patch
from test_roundtrip_batch_direct import BatchDirectTest
from manga_hd_transfer.gui_qt import StudioWindow
from manga_hd_transfer import roundtrip_workspace as ws, roundtrip_service as service
from manga_hd_transfer.roundtrip_whole_area import verify_export
from manga_hd_transfer import roundtrip_live_layout as layout

class DonorPickTest(unittest.TestCase):
    def test_select(self):
        with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,{'XDG_CONFIG_HOME':tmp}):
            staging=Path(tmp);root=ws.create(staging/'workspaces','pick')
            src=BatchDirectTest._fixture(root,staging,'p',80)
            p=service.workspace_path(root,Path('复核记录/p.json'))
            review=json.loads(p.read_text())
            donor_files=[root/review['return_rel'],service.workspace_path(root,Path('02_配准预览/p.png'))]
            for f in donor_files:
                image=np.array(Image.open(f).convert('RGB'))
                cv.rectangle(image,(35,95),(63,122),(0,0,0),3)
                cv.line(image,(50,103),(50,112),(0,0,0),2)
                service.save_png(f,image)
            review['return_sha256'],review['aligned_sha256']=map(service.sha,donor_files)
            service.save_document(p,review);ws.write_queue(root,[src])
            inputs={q:service.sha(q) for q in root.rglob('*') if q.is_file() and q.parent.name in
                    ('00_原图','01_透明导出','02_导入回传','02_配准预览','08_手动清底图')}
            app=QApplication.instance() or QApplication([])
            win=StudioWindow();win.show();win.show_page_key('roundtrip');app.processEvents()
            page=win.loaded_page('roundtrip')
            def idle():
                end=time.monotonic()+25
                while time.monotonic()<end:
                    app.processEvents()
                    if page._task is None:return
                    time.sleep(.01)
                self.fail('operation timed out')
            try:
                page.open_portable_workspace(root);idle()
                QTest.mouseClick(page.batch_direct_finish_btn,Qt.MouseButton.LeftButton);idle()
                row=page.pages['p'];self.assertTrue(row['direct_output'].is_file())
                actions=page.add_box_btn.menu().actions()
                next(a for a in actions if a.text()=='框选未检测译字（不改清底）').trigger()
                self.assertEqual(page._draw_kind,'add_donor_only')
                # Real draw-complete slot; exactly same signal path as rectangle release.
                page.finish_draw([30,90,68,128]);idle()
                self.assertEqual([e['id'] for e in row['edits']],['a','b','d1'],str(row.get('message')))
                self.assertTrue(row['edits'][-1]['donor_only'])
                manifest=service.workspace_path(root,Path('01_透明导出/p.json'))
                exp=service.workspace_path(root,Path('01_透明导出/p.png'))
                with self.assertRaises(ValueError):
                    verify_export(np.array(Image.open(src)),row['meta'],exp,manifest)
                verify_export(np.array(Image.open(src)),row['meta'],exp,manifest,allow_donor_only=True)
                receipt=json.loads(service.workspace_sidecar(root,row['direct_output']).read_text())
                self.assertIn('d1',[e['id'] for e in receipt['regions']])
                # Exercise an actual style mutation, then removing fill. Neither
                # affects immutable inputs or a neighboring independent group.
                page.table.selectRow(len(row['edits'])-1)
                page._apply_ink_appearance(row,row['edits'][-1],{'ink_fill':'solid_white'})
                idle()
                self.assertEqual(row['edits'][-1].get('ink_fill'),'solid_white')
                page._apply_ink_appearance(row,row['edits'][-1],{'ink_fill':'hollow'})
                idle()
                self.assertEqual(row['edits'][-1].get('ink_fill'),'hollow')
                editable=layout.open_edit(src,row['return'],row['registered'],row['meta'],root,row['direct_output'],'d1')
                self.assertIsNotNone(layout.apply_edit(editable,(6,3),110))
                page.open_portable_workspace(root);idle();row=page.pages['p']
                self.assertEqual([e['id'] for e in row['edits']],['a','b','d1'])
                self.assertTrue(row['edits'][-1]['donor_only'])
                self.assertTrue(row['direct_output'].is_file())
                self.assertTrue(all(service.sha(q)==v for q,v in inputs.items()))
            finally:
                if page._task:
                    page._task.requestInterruption();page._task.wait(3000);app.processEvents()
                win.close()

if __name__=='__main__':unittest.main()
