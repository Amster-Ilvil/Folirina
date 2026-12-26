"""Real widget navigation and visibility for the layer-specific repair panel."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import unittest

from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication,QAbstractButton,QComboBox,QSlider,QSpinBox,QWidget
from manga_hd_transfer.gui_qt import StudioWindow

class RoundtripRepairPanelLayoutTest(unittest.TestCase):
    def test_repair_controls_wrap_and_scroll(self):
        app=QApplication.instance() or QApplication([])
        win=StudioWindow();win.show();win.show_page_key('roundtrip');app.processEvents()
        page=win.loaded_page('roundtrip')
        try:
            page.inspector_tabs.setCurrentIndex(page.clean_tools_tab)
            page.repair_stack.setFixedHeight(500)
            page.clean_bar.show();page.live_bar.show()
            for name in ('clear_imported_clean_btn','clean_selected','clean_move_btn','clean_finish_btn',
                         'clean_repair_done','clean_repair_expand','clean_repair_label',
                         'result_donor_btn','donor_extension_btn'):
                getattr(page,name).show()
            page.clean_repair_label.setText('修复中 · 当前选区 · 请确认笔刷修改后回贴')
            all_controls=set()
            required={'glyph':(page.contrast_ink_preset,page.block_ink_preset,page.dark_white_preset,page.inner_edge_preset,page.ink_palette_btn),
                      'placement':(page.clean_move_btn,page.donor_extension_btn,page.live_done_btn),
                      'clean':(page.clean_repair_done,page.clean_brush_width,page.clean_brush_slider),
                      'translation':(page.translation_apply_btn,page.translation_erase_btn),
                      'result':(page.result_undo_btn,page.restore_first_paste_btn)}
            for width in (245,280,355,245):
                win.resize(1250,850);page.main_split.setSizes([220,600,width]);app.processEvents()
                for key,button in page.repair_section_buttons.items():
                    QTest.mouseClick(button,Qt.MouseButton.LeftButton);app.processEvents()
                    self.assertEqual(page.repair_section_key,key)
                    self.assertTrue(button.isChecked())
                    self.assertEqual(sum(b.isChecked() for b in page.repair_section_buttons.values()),1)
                    scroll=page.repair_scroll;content=scroll.widget()
                    controls=[w for w in content.findChildren(QWidget)
                              if isinstance(w,(QAbstractButton,QSpinBox,QComboBox,QSlider)) and w.isVisible()]
                    all_controls.update(controls)
                    for control in required[key]:self.assertIn(control,controls)
                    self.assertLessEqual(scroll.width(),width)
                    self.assertEqual(scroll.horizontalScrollBar().maximum(),0,(key,width))
                    self.assertEqual(content.width(),scroll.viewport().width())
                    for control in controls:
                        scroll.verticalScrollBar().setValue(control.mapTo(content,QPoint()).y()-20);app.processEvents()
                        rect=QRect(control.mapTo(scroll.viewport(),QPoint()),control.size())
                        self.assertTrue(scroll.viewport().rect().contains(rect),(key,width,control.accessibleName(),getattr(control,'text',lambda:'' )(),rect,scroll.viewport().rect()))
                        self.assertGreaterEqual(control.width(),control.minimumSizeHint().width())
                    for other,(other_scroll,_) in page.repair_sections.items():
                        self.assertEqual(other_scroll.isVisible(),other==key)
            self.assertGreaterEqual(len(all_controls),40)
            print('REPAIR_VISIBLE_CONTROL_COUNT',len(all_controls),flush=True)
        finally:
            win.close();app.processEvents()

if __name__=='__main__':unittest.main()
