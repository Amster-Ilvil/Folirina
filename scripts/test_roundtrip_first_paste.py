"""First-paste snapshots and restore/undo through the actual Qt controls."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from PIL import Image
from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import QApplication
from PySide6.QtTest import QTest

from manga_hd_transfer.gui_qt import StudioWindow
from manga_hd_transfer import roundtrip_workspace as ws, roundtrip_service as service
from manga_hd_transfer import roundtrip_first_paste as first
from manga_hd_transfer.roundtrip_layer_archive import archive_path
import test_roundtrip_batch_direct as fixtures


class FirstPasteRestoreTest(unittest.TestCase):
    def test_gui_checkpoint_restore_undo_reopen_and_legacy(self):
        with tempfile.TemporaryDirectory() as tm,patch.dict(os.environ,{'XDG_CONFIG_HOME':tm}):
            staging=Path(tm)
            root=ws.create(staging/'workspaces','restore')
            sources=[fixtures.BatchDirectTest._fixture(root,staging,name,tint)
                     for name,tint in (('a',80),('b',100))]
            ws.write_queue(root,sources)
            src=sources[0]
            output=first.output_path(root,src)
            receipt=service.workspace_sidecar(root,output)
            review=service.workspace_path(root,Path('复核记录')/'a.json')
            targets=(output,receipt,archive_path(root,output),review,
                     service.workspace_path(root,Path('07_清底预览')/'a-直接.png'))
            def hashes():return {p:p.read_bytes() if p.is_file() else None for p in targets}
            protected={p:service.sha(p) for p in root.rglob('*') if p.is_file()
                       and p.parent.name in ('00_原图','01_透明导出','02_导入回传','02_配准预览','08_手动清底图')}
            other=service.workspace_path(root,Path('复核记录')/'b.json')
            other_hash=service.sha(other)
            app=QApplication.instance() or QApplication([])
            win=None;page=None
            def open_gui():
                nonlocal win,page
                win=StudioWindow();win.show();win.show_page_key('roundtrip');app.processEvents()
                page=win.loaded_page('roundtrip');page.open_portable_workspace(root);idle()
                page.book.setCurrentItem(page.pages['a']['item']);page.page_changed()
                page.table.selectRow(0);page.inspector_tabs.setCurrentIndex(page.clean_tools_tab)
                app.processEvents()
            def close_gui():
                nonlocal win
                if page and page._task:
                    page._task.requestInterruption();page._task.wait(3000);app.processEvents()
                if win:win.close();app.processEvents();win=None
            def idle():
                deadline=time.monotonic()+20
                while time.monotonic()<deadline:
                    app.processEvents()
                    if page._task is None:return
                    time.sleep(.01)
                self.fail('operation timed out: '+page.status.text())
            def click(button):
                self.assertTrue(button.isEnabled(),button.text()+': '+page.status.text())
                QTest.mouseClick(button,Qt.MouseButton.LeftButton);app.processEvents();idle()
            def stroke(x,y,width,result=False):
                (page.result_brush_width if result else page.translation_brush_width).setValue(width)
                app.processEvents()
                pos=page.canvas.mapFromScene(QPointF(x,y))
                self.assertTrue(page.canvas.viewport().rect().contains(pos))
                QTest.mouseClick(page.canvas.viewport(),Qt.MouseButton.LeftButton,pos=pos)
                app.processEvents();idle()
            def rectangle(a,b):
                pos=page.canvas.mapFromScene(QPointF(*a));end=page.canvas.mapFromScene(QPointF(*b))
                self.assertTrue(page.canvas.viewport().rect().contains(pos))
                self.assertTrue(page.canvas.viewport().rect().contains(end))
                QTest.mousePress(page.canvas.viewport(),Qt.MouseButton.LeftButton,pos=pos)
                QTest.mouseMove(page.canvas.viewport(),end,delay=10)
                QTest.mouseRelease(page.canvas.viewport(),Qt.MouseButton.LeftButton,pos=end)
                app.processEvents();idle()
            def restore():
                with patch('manga_hd_transfer.gui_dialogs.confirm_action',return_value=True):
                    click(page.restore_first_paste_btn)
            def undo():
                with patch('manga_hd_transfer.gui_dialogs.confirm_action',return_value=True):
                    click(page.undo_first_paste_btn)
            try:
                open_gui()
                page.start_direct_finish();idle()
                self.assertTrue(output.is_file(),page.status.text())
                self.assertTrue(first.has_initial(root,src),page.current()['message'])
                original=hashes()

                # Subsequent edits are real front-end operations.
                click(page.full_white_preset)
                page.move_clean_ink();idle()
                self.assertIsNotNone(page._live_ink,page.status.text())
                page._set_live_controls(6,4,115)
                page.apply_live_ink();idle();page.leave_live_ink()
                pose=json.loads(receipt.read_text())['regions']
                self.assertTrue(any(e.get('paste_offset')==[6,4] for e in pose))
                click(page.translation_erase_btn)
                stroke(30,42,7)
                self.assertIn('translation_brush',json.loads(review.read_text()))
                click(page.translation_apply_btn)
                click(page.result_white_btn)
                stroke(160,120,9,result=True)
                self.assertIn('result_brush',json.loads(review.read_text()))
                page.draw_original_restore('rectangle');rectangle((24,32),(35,46))
                self.assertTrue(json.loads(receipt.read_text()).get('original_restore_history'))
                edited=hashes()
                self.assertNotEqual(edited,original)

                # Declining the confirmation cannot change any artifact.
                with patch('manga_hd_transfer.gui_dialogs.confirm_action',return_value=False):
                    click(page.restore_first_paste_btn)
                self.assertEqual(hashes(),edited)
                restore()
                self.assertIn('精确恢复',page.status.text())
                self.assertEqual(hashes(),original)
                self.assertNotIn('translation_brush',page.current())
                self.assertNotIn('result_brush',page.current())
                self.assertTrue(first.has_undo(root,src))
                # Restore/undo must survive program restart.
                close_gui();open_gui()
                undo()
                self.assertIn('已撤销恢复',page.status.text())
                self.assertEqual(hashes(),edited)
                self.assertTrue(page.current().get('result_brush'))
                self.assertTrue(page.current().get('translation_brush'))
                self.assertFalse(first.has_undo(root,src))

                restore()
                click(page.pure_black_preset)
                latest=hashes()
                self.assertNotEqual(latest,original)
                undo()
                self.assertIn('已有新修改',page.status.text())
                self.assertEqual(hashes(),latest)

                # Simulated I/O failure cannot leave a half-restored result.
                # Fail once during the third target replacement.
                original_replace=os.replace
                failures=[]
                def fault(source,dest):
                    if Path(dest)==archive_path(root,output) and not failures:
                        failures.append(True);raise OSError('synthetic write failure')
                    return original_replace(source,dest)
                row=page.current()
                with patch.object(first.os,'replace',side_effect=fault):
                    with self.assertRaises(OSError):
                        first.restore(root,src,row['return'],row['registered'])
                self.assertTrue(failures)
                self.assertEqual(hashes(),latest)

                # A project from before the feature has no trustworthy
                # baseline; the button calls the isolated default rebuild.
                folder=first._page_folder(root,src)
                folder.rename(folder.with_name('test-old-checkpoints'))
                close_gui();open_gui()
                legacy=hashes()
                restore()
                self.assertIn('旧项目无匹配首次快照',page.status.text())
                self.assertNotIn('ink_palette',page.active_edit())
                self.assertFalse(page.current().get('translation_brush'))
                self.assertFalse(page.current().get('result_brush'))
                self.assertFalse(json.loads(receipt.read_text()).get('original_restore_history'))
                undo()
                self.assertEqual(hashes(),legacy)
                self.assertTrue(all(p.is_file() and service.sha(p)==digest for p,digest in protected.items()))
                self.assertEqual(service.sha(other),other_hash)
                self.assertFalse(first.output_path(root,sources[1]).exists())

                # A different imported clean plate starts a new input
                # revision even while the former output filename exists.
                from manga_hd_transfer import roundtrip_imported_clean
                close_gui()
                new_plate=staging/'new-clean.png'
                Image.new('RGB',(180,140),(120,121,122)).save(new_plate)
                roundtrip_imported_clean.import_page(src,new_plate,root)
                self.assertTrue(output.exists())
                open_gui()
                page.start_direct_finish();idle()
                self.assertTrue(first.has_initial(root,src),page.current()['message'])
                new_initial=hashes()
                click(page.full_white_preset)
                self.assertNotEqual(hashes(),new_initial)
                restore()
                self.assertIn('精确恢复',page.status.text())
                self.assertEqual(hashes(),new_initial)
            finally:close_gui()


if __name__=='__main__':unittest.main()
