"""Single-box initialization is disjoint from page reset and brush editing."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication,QDialog,QDialogButtonBox,QListWidget

from manga_hd_transfer.gui_qt import StudioWindow
from manga_hd_transfer import roundtrip_service as service, roundtrip_workspace as ws
from manga_hd_transfer import roundtrip_translation_brush as brush
from manga_hd_transfer.roundtrip_layer_archive import load, same_core
from manga_hd_transfer.roundtrip_free_layers import mark_placement
import test_roundtrip_style_batch

class FrameResetTest(unittest.TestCase):
    def test_one_box_reset_real_ui(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,{'XDG_CONFIG_HOME':tmp}):
            staging=Path(tmp)
            root=ws.create(staging/'workspaces','frame-reset')
            src=test_roundtrip_style_batch.StyleBatchTest.fixture(self,root,staging,'one')
            other=test_roundtrip_style_batch.StyleBatchTest.fixture(self,root,staging,'two')
            ws.write_queue(root,[src,other])
            app=QApplication.instance() or QApplication([])
            win=StudioWindow();win.resize(1220,810);win.show()
            win.show_page_key('roundtrip');app.processEvents()
            page=win.loaded_page('roundtrip')
            def idle():
                end=time.monotonic()+30
                while time.monotonic()<end:
                    app.processEvents()
                    if page._task is None:
                        app.processEvents();return
                    time.sleep(.01)
                self.fail(page.status.text())
            def click(button):
                self.assertTrue(button.isEnabled(),button.text()+':'+page.status.text())
                button.click();app.processEvents();idle()
            def section(name):
                page.inspector_tabs.setCurrentIndex(page.clean_tools_tab)
                QTest.mouseClick(page.repair_section_buttons[name],Qt.MouseButton.LeftButton);app.processEvents()
                self.assertEqual(page.repair_section_key,name)
            def select(i):
                page.table.selectRow(i);app.processEvents()
                self.assertEqual(page.active_edit()['id'],'abc'[i])
            def layer_same(a,b):
                return a[0]==b[0] and a[3]==b[3] and np.array_equal(a[1],b[1]) and np.array_equal(a[2],b[2])
            def archived():
                receipt=json.loads(service.workspace_sidecar(root,output).read_text())
                _,archive=load(root,output,receipt,(120,245))
                return receipt,archive
            def pose(rec,key):
                entry=next(x for x in rec['regions'] if x['id']==key)
                return tuple(entry.get('paste_offset',[0,0])),entry.get('paste_scale',100)
            def move(i,x,y,scale):
                select(i);section('placement');click(page.result_move_btn)
                self.assertIsNotNone(page._live_ink,page.status.text())
                page.live_x.setValue(x);page.live_y.setValue(y);page.live_scale.setValue(scale)
                QTest.qWait(300);idle()
                self.assertEqual((page._live_ink['offset'],page._live_ink['scale']),([x,y],scale),page.status.text())
                click(page.live_done_btn)
            try:
                page.open_portable_workspace(root);idle()
                page.book.setCurrentItem(page.pages['one']['item']);app.processEvents()
                section('glyph');select(0)
                review=page.review_path(page.current())
                # Before first paste the reset action does not require a result.
                click(page.pure_black_preset)
                click(page.reset_frame_btn)
                self.assertEqual(page.active_edit()['ink_fill'],'auto')
                self.assertEqual(page.active_edit()['ink_palette'],{})
                page.start_direct_finish();idle()
                row=page.current();output=row['direct_output']
                _,first=archived()
                self.assertIs(page.result_move_btn,page.clean_move_btn)
                section('placement')
                content=page.repair_scroll.widget()
                for button in (page.result_move_btn,page.result_group_btn,page.result_split_btn):
                    self.assertTrue(content.isAncestorOf(button))
                    self.assertTrue(button.isVisible())
                move(1,11,4,110)
                section('glyph');select(0)
                click(page.full_white_preset)
                move(0,13,-6,125)
                # Reuse real group-move controls for a subsequent shift.
                # Initialization must reset A even after this shared move,
                # without resetting the B partner's already moved pose.
                section('placement');select(0)
                def accept_group(dialog):
                    choices=dialog.findChild(QListWidget)
                    for i in range(2):choices.item(i).setCheckState(Qt.CheckState.Checked)
                    dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok).click()
                    return dialog.result()
                with patch.object(QDialog,'exec',accept_group):click(page.result_group_btn)
                self.assertTrue(page._live_ink.get('members'),page.status.text())
                page.live_x.setValue(5);page.live_y.setValue(7)
                QTest.qWait(300);idle();click(page.live_done_btn)
                # Paint away from the selected frame. The result-only
                # overlay must survive frame initialization and restart.
                row=page.current()
                p=brush.add(row.get('result_brush'),row['registered'],245,120,'solid',[(235,105)],8,[255,255,255],white_is_erase=False)
                self.assertTrue(page._store_result_brush(row,p),page.status.text())
                row=page.current()
                before_rec,before=archived()
                old=np.asarray(Image.open(output).convert('RGB'))
                untouched={path:service.sha(path) for path in (row['source'],row['return'],row['registered']['path'],row['export'])}
                plate=service.workspace_path(root,before_rec['clean_preview_rel'])
                untouched[plate]=service.sha(plate)
                preserved_page=page.review_path(page.pages['two'])
                untouched[preserved_page]=service.sha(preserved_page)
                self.assertEqual(pose(before_rec,'a'),((18,1),125))
                self.assertEqual(pose(before_rec,'b'),((16,11),110))
                section('glyph');select(0)
                click(page.reset_frame_btn)
                self.assertIn('初始化本框',page.status.text())
                after_rec,after=archived()
                self.assertEqual(pose(after_rec,'a'),((0,0),100))
                self.assertEqual(pose(after_rec,'b'),pose(before_rec,'b'))
                self.assertTrue(layer_same(first['layers']['a'],after['layers']['a']))
                for key in ('b','c'):
                    self.assertTrue(layer_same(before['layers'][key],after['layers'][key]))
                    self.assertTrue(same_core(before['base'][key],after['base'][key]))
                    self.assertEqual(next(e for e in before_rec['regions'] if e['id']==key),
                                     next(e for e in after_rec['regions'] if e['id']==key))
                self.assertEqual({k:service.sha(k) for k in untouched},untouched)
                self.assertEqual(before_rec['result_brush'],after_rec['result_brush'])
                restored=np.asarray(Image.open(output).convert('RGB'))
                self.assertTrue(np.array_equal(restored[105,235],np.array([255,255,255])))
                mask=np.zeros(old.shape[:2],bool)
                for rec,arc in ((before_rec,before),(after_rec,after)):
                    mark_placement(mask,arc['layers']['a'],next(e for e in rec['regions'] if e['id']=='a'))
                np.testing.assert_array_equal(restored[~mask],old[~mask])
                saved=json.loads(review.read_text())
                self.assertEqual(saved['edits'][0]['ink_palette'],{})
                self.assertEqual(saved['edits'][0]['ink_fill'],'auto')
                self.assertEqual(saved['edits'][0]['paste_offset'],[0,0])
                self.assertEqual(saved['edits'][0]['paste_scale'],100)
                # Re-open from disk; reset and unrelated moved layer are
                # preserved and the position controls remain functional.
                page.open_portable_workspace(root);idle()
                page.book.setCurrentItem(page.pages['one']['item']);app.processEvents()
                page.view.setCurrentIndex(3);app.processEvents()
                select(0);section('placement');click(page.result_move_btn)
                self.assertEqual((page._live_ink['offset'],page._live_ink['scale']),([0,0],100))
                click(page.live_done_btn)
                self.assertEqual(pose(archived()[0],'b'),((16,11),110))
            finally:
                win.close();app.processEvents()

if __name__=='__main__':unittest.main()
