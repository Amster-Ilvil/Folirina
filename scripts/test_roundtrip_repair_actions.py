"""Click real repair controls and verify their effect on persisted glyphs."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import json,time,tempfile,unittest
from pathlib import Path
from unittest.mock import patch,call
import numpy as np
from PIL import Image
from PySide6.QtCore import Qt,QTimer
from PySide6.QtWidgets import QApplication,QDialog,QListWidget,QDialogButtonBox
from PySide6.QtTest import QTest
from manga_hd_transfer.gui_qt import StudioWindow
from manga_hd_transfer.roundtrip_palette_dialog import InkPaletteDialog
from manga_hd_transfer import roundtrip_workspace as ws,roundtrip_service as service
from manga_hd_transfer.roundtrip_layer_archive import archive_path
import test_roundtrip_style_batch as batch_fixture

class RepairActionsTest(unittest.TestCase):
    def test_clean_menu_dispatch(self):
        # Engine dependent operations are tested separately with synthetic
        # masks and model mocks. Here verify every menu action's actual route.
        from manga_hd_transfer.studio_roundtrip_page import RoundtripPage
        app=QApplication.instance() or QApplication([])
        with patch.object(RoundtripPage,'start_native_clean',autospec=True) as native:
            win=StudioWindow();win.show();win.show_page_key('roundtrip');app.processEvents()
            page=win.loaded_page('roundtrip')
            try:
                page.inspector_tabs.setCurrentIndex(page.clean_tools_tab)
                page._show_repair_section('clean')
                actions=[a for a in page.clean_repair_btn.menu().actions() if not a.isSeparator()]
                with patch.object(page,'start_clean_draw') as draw:
                    for action in actions:action.trigger()
                    self.assertEqual(draw.call_args_list,[
                        call('lama','brush'),call('lama','rectangle'),call('lama','polygon'),
                        call('paper','brush'),call('paper','rectangle'),call('paper','polygon'),
                        call('solid','rectangle'),call('solid','brush'),
                        call('koharu_native','brush',free=True),call('lama_ctx','brush',free=True),
                        call('lama','brush',free=True),call('lama','polygon',free=True),
                        call('lama','rectangle',free=True),call('paper','polygon',free=True),
                        call('solid','brush',free=True)])
                    native.assert_called_once()
                    print('CLEAN_MENU_ACTIONS',len(actions),flush=True)
            finally:win.close();app.processEvents()

    def test_glyph_buttons_and_sections(self):
        with tempfile.TemporaryDirectory() as tm,patch.dict(os.environ,{'XDG_CONFIG_HOME':tm}):
            staging=Path(tm);root=ws.create(staging/'workspaces','repair')
            src=batch_fixture.StyleBatchTest().fixture(root,staging,'one');ws.write_queue(root,[src])
            app=QApplication.instance() or QApplication([])
            win=StudioWindow();win.resize(1400,950);win.show();win.show_page_key('roundtrip');app.processEvents()
            page=win.loaded_page('roundtrip')
            def idle():
                until=time.monotonic()+25
                while time.monotonic()<until:
                    app.processEvents()
                    if page._task is None and not page._ink_combo_timer.isActive():app.processEvents();return
                    time.sleep(.01)
                self.fail(page.status.text())
            def click(button):
                print("CLICK",button.text(),flush=True)
                self.assertTrue(button.isEnabled(),button.text())
                if button not in page.repair_section_buttons.values():
                    page.repair_scroll.ensureWidgetVisible(button);app.processEvents()
                self.assertTrue(button.isVisible(),button.text())
                QTest.mouseClick(button,Qt.MouseButton.LeftButton);app.processEvents();idle()
            def edit():return page.current()['edits'][0]
            def layer():
                with np.load(arc,allow_pickle=False) as data:
                    meta=json.loads(data['m'].tobytes())
                    return {x[0]:(data[f'a{i}'].copy(),data[f'c{i}'].copy()) for i,x in enumerate(meta['layers'])}
            try:
                page.open_portable_workspace(root);idle()
                page.start_direct_finish();idle()
                page.view.setCurrentIndex(3);page.table.selectRow(0)
                page.inspector_tabs.setCurrentIndex(page.clean_tools_tab)
                click(page.repair_section_buttons['glyph'])
                row=page.current();output=row['direct_output'];arc=archive_path(root,output)
                original=service.sha(src);other=layer();review=page.review_path(row)
                untouched={p:service.sha(p) for p in (review,output,arc)}
                for key,button in page.repair_section_buttons.items():
                    click(button);self.assertEqual(key,page.repair_section_key)
                self.assertEqual(untouched,{p:service.sha(p) for p in untouched})
                click(page.repair_section_buttons['glyph'])
                for button,field,value in (
                    (page.white_face_preset,'ink_face','white_rim'),
                    (page.full_white_preset,'ink_face','white'),
                    (page.pure_black_preset,'white_outline_px',0),
                    (page.inner_edge_preset,'white_outline_px',3),
                    (page.remove_ink_fill_btn,'ink_fill','hollow'),
                    (page.remove_ink_outline_btn,'white_outline_px',0),
                ):
                    click(button);self.assertEqual(edit().get(field),value,button.text())
                    self.assertEqual(service.sha(src),original)
                    for k in ('b','c'):
                        for x,y in zip(other[k],layer()[k]):np.testing.assert_array_equal(x,y)
                for button,mode in ((page.contrast_ink_preset,'adaptive'),(page.block_ink_preset,'block')):
                    click(button);self.assertEqual(edit()['ink_palette']['contrast'],mode)
                    click(button);self.assertNotIn('contrast',edit().get('ink_palette',{}))
                # The actual modal palette dialog, not a mocked return.
                def palette():
                    d=next((w for w in app.topLevelWidgets() if isinstance(w,InkPaletteDialog) and w.isVisible()),None)
                    if d is None:
                        QTimer.singleShot(30,palette);return
                    d.fields['face'].setText('#B32040')
                    d.fields['outline'].setText('#FFFFFF');d.width.setValue(2)
                    QTest.mouseClick(d.apply_button,Qt.MouseButton.LeftButton)
                QTimer.singleShot(30,palette);click(page.ink_palette_btn)
                self.assertEqual(edit()['ink_palette']['face'],'#B32040')
                ink=layer()['a'][1]
                self.assertTrue(np.any(np.all(ink==[179,32,64],axis=-1)))
                # Explicit style group selection and splitting do not join
                # any geometry or alter the composed image.
                before=service.sha(output)
                def group():
                    d=next((w for w in app.topLevelWidgets() if isinstance(w,QDialog) and w.isVisible() and w.windowTitle()=='合并字形样式'),None)
                    if d is None:
                        QTimer.singleShot(30,group);return
                    li=d.findChild(QListWidget);li.item(1).setCheckState(Qt.CheckState.Checked)
                    QTest.mouseClick(d.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok),Qt.MouseButton.LeftButton)
                QTimer.singleShot(30,group);click(page.ink_style_group_btn)
                self.assertTrue(edit().get('ink_style_group'))
                click(page.ink_style_sync_checkbox);self.assertFalse(edit().get('ink_style_sync'))
                click(page.ink_style_group_btn);self.assertFalse(edit().get('ink_style_group'))
                self.assertEqual(service.sha(output),before)
                self.assertEqual(service.sha(src),original)
            finally:win.close();app.processEvents()

if __name__=='__main__':unittest.main()
