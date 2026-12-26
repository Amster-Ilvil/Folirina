"""End-to-end Qt workflow from raw input, not pre-created receipts.

File pickers/confirmation dialogs substitute deterministic test paths;
actual GUI slots, worker, image files, compositing and persistence run.
"""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from pathlib import Path
import tempfile
import json
import time
import unittest
from unittest.mock import patch
import cv2 as cv
import numpy as np
from PIL import Image
from PySide6.QtCore import QPointF, Qt, QTimer
from PySide6.QtWidgets import QApplication, QFileDialog, QDialog, QInputDialog, QListWidget, QDialogButtonBox
from PySide6.QtTest import QTest
from PySide6.QtGui import QDesktopServices
from manga_hd_transfer.gui_qt import StudioWindow
from manga_hd_transfer import roundtrip_service as service

BUTTON=Qt.MouseButton.LeftButton

class EndToEndRoundtripTest(unittest.TestCase):
    def test_raw_import_manual_export_guides_register_clean_layer_style_and_reset(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            inputs=base/'originals';returns=base/'returns';plates=base/'plates'
            for folder in (inputs,returns,plates):folder.mkdir()
            w,h=320,420
            expected={}
            for j in (1,2):
                name=f'p{j:03}.png'
                plate=np.full((h,w,3),[104+j*8,126,146],np.uint8)
                cv.rectangle(plate,(15,20),(145,145),(235,235,235),-1)
                cv.rectangle(plate,(165,180),(302,310),(245,245,245),-1)
                original=plate.copy()
                cv.putText(original,'JP',(32,90),cv.FONT_HERSHEY_DUPLEX,1.3,(0,0,0),3,cv.LINE_AA)
                cv.putText(original,'OLD',(180,245),cv.FONT_HERSHEY_DUPLEX,1.1,(0,0,0),3,cv.LINE_AA)
                donor=np.full((h,w,3),255,np.uint8)
                cv.putText(donor,'CN',(30,90),cv.FONT_HERSHEY_DUPLEX,1.4,(0,0,0),3,cv.LINE_AA)
                cv.putText(donor,'NEW',(180,245),cv.FONT_HERSHEY_DUPLEX,1.1,(0,0,0),3,cv.LINE_AA)
                # A disconnected glyph outside both detected scopes.
                cv.putText(donor,'!', (220,380),cv.FONT_HERSHEY_DUPLEX,1.7,(0,0,0),4,cv.LINE_AA)
                for folder,img in ((inputs,original),(returns,donor),(plates,plate)):
                    Image.fromarray(img).save(folder/name)
                expected[name]=plate
            pinned={p:service.sha(p) for folder in [inputs,returns,plates] for p in folder.iterdir()}
            app=QApplication.instance() or QApplication([])
            win=StudioWindow();win.resize(1450,940);win.show();win.show_page_key('roundtrip');app.processEvents()
            page=win.loaded_page('roundtrip')
            exercised=[]
            def idle():
                deadline=time.monotonic()+35
                while time.monotonic()<deadline:
                    app.processEvents()
                    if page._task is None:return
                    time.sleep(.008)
                self.fail('worker timeout: '+page.status.text())
            def click(button):
                self.assertTrue(button.isEnabled(),button.text()+': '+page.status.text())
                button.click();app.processEvents();idle();exercised.append(button.text())
            def action(item):
                self.assertTrue(item.isEnabled(),item.text()+': '+page.status.text())
                item.trigger();app.processEvents();idle();exercised.append(item.text())
            def menu(button,starts):
                return next(x for x in button.menu().actions() if x.text().startswith(starts))
            def draw(rect):
                a,b,c,d=rect
                start=page.canvas.mapFromScene(QPointF(a,b));end=page.canvas.mapFromScene(QPointF(c,d))
                self.assertTrue(page.canvas.viewport().rect().contains(start))
                self.assertTrue(page.canvas.viewport().rect().contains(end))
                QTest.mousePress(page.canvas.viewport(),BUTTON,pos=start)
                QTest.mouseMove(page.canvas.viewport(),end,delay=15)
                QTest.mouseRelease(page.canvas.viewport(),BUTTON,pos=end)
                app.processEvents();idle()
            def result():
                p=page.current().get('direct_output')
                self.assertTrue(p and p.is_file(),page.status.text())
                return np.asarray(Image.open(p).convert('RGB'))
            def open_review():
                row=page.current()
                return json.loads(service.workspace_path(page.dest,Path('复核记录')/(row['source'].stem+'.json')).read_text())
            try:
                with patch.object(page,'_workspace_root',return_value=base/'workspaces'),patch.object(QInputDialog,'getText',return_value=('QA',True)):
                    click(page.new_workspace_btn)
                root=page.dest
                with patch.object(QFileDialog,'getOpenFileName',return_value=(str(inputs/'p001.png'),'')):
                    action(page.add_action)
                with patch.object(QFileDialog,'getExistingDirectory',return_value=str(inputs)):
                    action(page.folder_action)
                self.assertEqual(page.book.count(),2)
                for i in (0,1):
                    page.book.setCurrentRow(i);app.processEvents()
                    self.assertFalse(page.export_btn.isEnabled())
                    click(page.canvas_tools['rectangle']);draw((22,48,128,116))
                    action(menu(page.add_box_btn,'画矩形'));draw((170,201,299,273))
                    self.assertEqual(len(page.current()['edits']),2)
                    self.assertTrue(page.export_btn.isEnabled())
                page.book.setCurrentRow(0);app.processEvents()
                click(page.canvas_tools['rectangle']);draw((205,323,255,392))
                self.assertEqual(len(page.current()['edits']),3)
                click(page.del_box_btn);self.assertEqual(len(page.current()['edits']),2)
                click(page.undo_btn);self.assertEqual(len(page.current()['edits']),3);page.table.selectRow(2);app.processEvents()
                click(page.del_box_btn);self.assertEqual(len(page.current()['edits']),2)
                # Fit buttons and sidebars (no pixel edits).
                for b in page.zoom_controls:click(b)
                for b in page._side_controls:click(b);click(b)
                click(page.export_btn)
                self.assertTrue(page.current()['export'].is_file(),page.status.text())
                click(page.batch_export_btn)
                self.assertTrue(all(r.get('export') and r['export'].is_file() for r in page.pages.values()))
                action(page.guide_export_action)
                action(page.guide_batch_action)
                for r in page.pages.values():
                    name=r['source'].stem
                    self.assertTrue(service.workspace_path(root,Path('09_白底翻译图')/(name+'.png')).is_file())
                    self.assertTrue(service.workspace_path(root,Path('09_白底翻译图')/(name+'-翻译说明.txt')).is_file())
                ex_hashes={r['export']:service.sha(r['export']) for r in page.pages.values()}
                action(page.guide_all_action)
                self.assertTrue(all(service.sha(k)==v for k,v in ex_hashes.items()))
                with patch.object(QFileDialog,'getOpenFileName',return_value=(str(returns/'p001.png'),'')):
                    click(page.single_return_btn)
                self.assertTrue(page.current().get('registered'),page.status.text())
                with patch.object(QFileDialog,'getExistingDirectory',return_value=str(returns)):
                    action(page.return_folder_action)
                self.assertTrue(all(r.get('registered') for r in page.pages.values()),page.status.text())
                with patch.object(QFileDialog,'getOpenFileNames',return_value=([str(returns/'p001.png'),str(returns/'p002.png')],'')):
                    action(page.return_files_action)
                manifest=returns/'mapping.json'
                manifest.write_text(json.dumps({'p001.png':'p001.png','p002.png':'p002.png'}))
                with patch.object(QFileDialog,'getOpenFileName',return_value=(str(manifest),'')):
                    action(page.return_manifest_action)
                self.assertTrue(all(r.get('registered') for r in page.pages.values()))
                with patch.object(QFileDialog,'getOpenFileName',return_value=(str(plates/'p001.png'),'')):
                    action(menu(page.import_clean_btn,'当前页'))
                self.assertTrue(page.current().get('imported_clean'),page.status.text())
                with patch.object(QFileDialog,'getExistingDirectory',return_value=str(plates)):
                    action(menu(page.import_clean_btn,'批量 · 选择文件夹'))
                self.assertTrue(all(r.get('imported_clean') for r in page.pages.values()),page.status.text())
                with patch.object(QFileDialog,'getOpenFileNames',return_value=([str(plates/'p001.png'),str(plates/'p002.png')],'')):
                    action(menu(page.import_clean_btn,'批量 · 选择多个文件'))
                click(page.ink_btn)
                self.assertTrue(page._ink_current(page.current()),page.status.text())
                click(page.direct_pick_btn)
                self.assertEqual(page.view.currentIndex(),2)
                first_key=page.current()['edits'][0]['id']
                page.table.item(0,0).setCheckState(Qt.CheckState.Unchecked);app.processEvents()
                self.assertIn(first_key,page.current()['direct_excluded'])
                page.table.item(0,0).setCheckState(Qt.CheckState.Checked);app.processEvents()
                self.assertNotIn(first_key,page.current()['direct_excluded'])
                click(page.clean_prepare_btn)
                self.assertTrue(page._current_clean(page.current()),page.status.text())
                # Actual clean-repair view and no-op undo guard are checked;
                # quick-heal brush targets the clean layer rather than lettering.
                click(page.quick_clean_btn)
                self.assertTrue(page.clean_repair_active(),page.status.text())
                draw((18,25,23,30))
                if page.clean_undo_btn.isEnabled():click(page.clean_undo_btn)
                click(page.clean_repair_done)
                self.assertFalse(page.clean_repair_active())
                click(page.clean_finish_btn)
                out=result()
                self.assertEqual(out.shape,(h,w,3))
                self.assertGreater(np.count_nonzero(out[340:400]!=expected['p001.png'][340:400]),20)
                action(menu(page.result_restore_btn,'恢复原图 · 矩形'))
                draw((25,52,125,115))
                restored=result();self.assertFalse(np.array_equal(restored,out))
                action(page.restore_undo_action)
                np.testing.assert_array_equal(result(),out)
                page.inspector_tabs.setCurrentIndex(page.clean_tools_tab);page.table.selectRow(0);app.processEvents()
                for btn,field,value in [(page.pure_black_preset,'ink_face','original'),
                    (page.full_white_preset,'ink_fill','solid_white'),
                    (page.remove_ink_fill_btn,'ink_fill','hollow'),
                    (page.inner_edge_preset,'white_outline_px',3),
                    (page.remove_ink_outline_btn,'white_outline_px',0),
                    (page.white_face_preset,'ink_face','white_rim')]:
                    click(btn)
                    self.assertEqual(page.active_edit().get(field),value,page.status.text())
                    self.assertTrue(page._shown_direct_result(page.current()),page.status.text())
                # Explicit style grouping is not geometric merging.
                original_scopes=[e['donor'] for e in page.current()['edits']]
                def accept_choices(dialog):
                    choices=dialog.findChild(QListWidget)
                    for idx in range(min(2,choices.count())):choices.item(idx).setCheckState(Qt.CheckState.Checked)
                    dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok).click()
                    return dialog.result()
                with patch.object(QDialog,'exec',accept_choices):click(page.ink_style_group_btn)
                self.assertEqual(len({e.get('ink_style_group') for e in page.current()['edits']}),1)
                page.ink_style_sync_checkbox.setChecked(False);app.processEvents()
                click(page.ink_style_group_btn)
                self.assertTrue(all(not e.get('ink_style_group') for e in page.current()['edits']))
                self.assertEqual([e['donor'] for e in page.current()['edits']],original_scopes)
                def apply_palette(dialog):
                    dialog.fields['face'].setText('#345678')
                    dialog.width.setValue(2)
                    dialog.apply_button.click()
                    return dialog.result()
                with patch.object(QDialog,'exec',apply_palette):click(page.ink_palette_btn)
                self.assertEqual(page.active_edit()['ink_palette']['face'].lower(),'#345678')
                # move/scale through actual controls, then restore pose.
                click(page.result_move_btn)
                self.assertIsNotNone(page._live_ink,page.status.text())
                page.live_x.setValue(11);page.live_y.setValue(8);page.live_scale.setValue(115)
                QTest.qWait(300);idle()
                self.assertEqual(list(page._live_ink['offset']),[11,8],page.status.text())
                click(page.live_undo_btn)
                # Verify a deliberately overlapping and partially cropped
                # placement still exports a complete transparent layer canvas.
                page.live_x.setValue(155);page.live_y.setValue(155)
                QTest.qWait(300);idle()
                self.assertEqual(list(page._live_ink['offset']),[155,155],page.status.text())
                click(page.ink_btn)
                self.assertTrue(page._ink_current(page.current()),page.status.text())
                self.assertTrue(page.current()['ink_preview'].is_file())
                page.view.setCurrentIndex(3);app.processEvents()
                click(page.result_move_btn)
                page.live_x.setValue(275);page.live_y.setValue(0);QTest.qWait(300);idle()
                self.assertEqual(list(page._live_ink['offset']),[275,0],page.status.text())
                click(page.ink_btn)
                self.assertTrue(page._ink_current(page.current()),page.status.text())
                page.view.setCurrentIndex(3);app.processEvents()
                click(page.result_move_btn)
                click(page.live_reset_btn);QTest.qWait(300);idle()
                click(page.live_done_btn)
                page.view.setCurrentIndex(3);app.processEvents()
                with patch.object(QDialog,'exec',accept_choices):click(page.result_group_btn)
                self.assertTrue(page._live_ink.get('members'),page.status.text())
                self.assertFalse(page.live_scale.isEnabled())
                page.live_x.setValue(14);page.live_y.setValue(9);QTest.qWait(300);idle()
                self.assertEqual(list(page._live_ink['offset']),[14,9],page.status.text())
                click(page.live_reset_btn);QTest.qWait(300);idle();click(page.live_done_btn)
                page.table.selectRow(0);app.processEvents()
                n=len(page.current()['edits'])
                action(page.result_independent_action)
                self.assertTrue(page.active_edit().get('independent_donor'),page.status.text())
                with patch.object(QInputDialog,'getItem',return_value=('纵向切（左右）',True)),patch.object(QInputDialog,'getInt',return_value=(45,True)):
                    action(menu(page.result_split_btn,'把当前框拆成两个'))
                self.assertEqual(len(page.current()['edits']),n+1,page.status.text())
                click(page.undo_btn)
                self.assertEqual(len(page.current()['edits']),n,page.status.text())
                # Explicitly select an unboxed glyph; don't modify original stencil.
                page.view.setCurrentIndex(2);app.processEvents()
                action(menu(page.add_box_btn,'框选未检测译字'));draw((206,329,255,397))
                self.assertTrue(any(e.get('donor_only') for e in page.current()['edits']),page.status.text())
                self.assertEqual(service.sha(page.current()['export']),ex_hashes[page.current()['export']])
                # Direct-only layer must prevent accidental toggle to ordinary mode.
                page.direct_unchecked.setChecked(False);app.processEvents()
                self.assertTrue(page.current()['direct_unchecked'])
                self.assertTrue(page.direct_unchecked.isChecked())
                click(page.batch_direct_finish_btn)
                # Open-directory buttons: verify intended local URL without
                # launching an external file manager on the test computer.
                with patch.object(QDesktopServices,'openUrl',return_value=True) as opened:
                    click(page.open_btn);click(page.open_ink_btn);action(page.guide_open_action);click(page.setup_label)
                    self.assertEqual(opened.call_count,4)
                    self.assertTrue(all(call.args[0].isLocalFile() for call in opened.call_args_list))
                self.assertTrue(all(r.get('direct_output') and r['direct_output'].is_file() for r in page.pages.values()))
                # Select reader, page navigation, change zoom and re-read.
                click(page.focus_btn);self.assertTrue(page.canvas.reading_mode)
                click(page.next_page_btn);self.assertEqual(page.book.currentRow(),1)
                click(page.previous_page_btn);self.assertEqual(page.book.currentRow(),0)
                click(page.focus_btn);self.assertFalse(page.canvas.reading_mode)
                p0=page.current()['direct_output'];digest=service.sha(p0)
                with patch('manga_hd_transfer.gui_dialogs.confirm_action',return_value=True):
                    click(page.reset_page_btn)
                self.assertFalse(p0.exists())
                click(page.undo_reset_page_btn)
                self.assertTrue(p0.exists())
                self.assertEqual(service.sha(p0),digest)
                click(page.reopen_btn)
                self.assertTrue(page._shown_direct_result(page.current()))
                page.book.setCurrentRow(1);app.processEvents()
                click(page.clear_imported_clean_btn)
                self.assertFalse(page.current().get('imported_clean'))
                click(page.remove_btn)
                self.assertEqual(page.book.count(),1)
                self.assertTrue(all(service.sha(k)==v for k,v in pinned.items()))
                print('E2E Qt actions:',len(exercised),','.join(exercised),flush=True)
            finally:
                if page._task:
                    page._task.requestInterruption();page._task.wait(3000);app.processEvents()
                win.close();app.processEvents()

if __name__=='__main__':unittest.main()
