"""Physical Qt/graphics-proxy shortcut regression; no model inference."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import tempfile,time,unittest
from pathlib import Path
from PySide6.QtCore import Qt,QPointF
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication,QLineEdit
from manga_hd_transfer.gui_qt import StudioWindow
from manga_hd_transfer import roundtrip_workspace as ws
from test_roundtrip_scale_controls import fixture

class PhysicalShortcutTest(unittest.TestCase):
    def test_proxy_guard(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);project=ws.create(root/'workspaces','shortcuts')
            originals=[fixture(project,root,f'p{i}') for i in (1,2)]
            ws.write_queue(project,originals)
            app=QApplication.instance() or QApplication([])
            win=StudioWindow();win.resize(1440,940);win.show();win.show_page_key('roundtrip');QTest.qWait(350)
            p=win.loaded_page('roundtrip');f=win._responsive_scaler
            def idle():
                deadline=time.monotonic()+45
                while p._task and time.monotonic()<deadline:QTest.qWait(20)
                self.assertIsNone(p._task,p.status.text());QTest.qWait(60)
            def outer_click(widget):
                self.assertTrue(widget.isVisible(),widget.objectName())
                local=widget.mapTo(f.content_root,widget.rect().center())
                screen=f.mapFromScene(f._proxy.mapToScene(QPointF(local)))
                self.assertTrue(f.viewport().rect().contains(screen),(widget.objectName(),screen))
                QTest.mouseClick(f.viewport(),Qt.MouseButton.LeftButton,pos=screen);QTest.qWait(80)
            def alt(key):
                QTest.keyClick(f.viewport(),key,Qt.KeyboardModifier.AltModifier);QTest.qWait(100);idle()
            try:
                p.open_portable_workspace(project);idle()
                self.assertEqual(p.book.currentRow(),0)
                outer_click(p.canvas.viewport())
                self.assertTrue(p.canvas.hasFocus(),'actual outer click did not focus embedded canvas')
                alt(Qt.Key.Key_Right)
                self.assertEqual(p.book.currentRow(),1,'physical Alt+Right must navigate from embedded canvas')
                alt(Qt.Key.Key_Left)
                self.assertEqual(p.book.currentRow(),0,'physical Alt+Left must navigate back')
                # The fixture has an existing imported clean plate; no model
                # inference is triggered by this button.
                self.assertTrue(p.direct_finish_btn.isEnabled())
                p.direct_finish_btn.click();idle()
                outer_click(p.canvas.viewport())
                for key,index in zip((Qt.Key.Key_1,Qt.Key.Key_2,Qt.Key.Key_3,Qt.Key.Key_4,Qt.Key.Key_5),(0,6,1,2,3)):
                    self.assertTrue(p.view_buttons[index].isEnabled(),('fixture layer unavailable',index))
                    outer_click(p.canvas.viewport())
                    alt(key)
                    self.assertEqual(p.view.currentIndex(),index,('physical layer shortcut',index))
                # The actual embedded filename input must not call the page
                # or layer shortcut, while canvas focus remains supported.
                search=p.queue_filter.search
                outer_click(search)
                focused=f.content_root.focusWidget()
                self.assertIsInstance(focused,QLineEdit,'outer text click did not focus input')
                old_page=p.book.currentRow();old_layer=p.view.currentIndex()
                alt(Qt.Key.Key_Right);alt(Qt.Key.Key_1)
                self.assertEqual(p.book.currentRow(),old_page,'text-field Alt must not navigate')
                self.assertEqual(p.view.currentIndex(),old_layer,'text-field Alt must not change layer')
                outer_click(p.canvas.viewport());alt(Qt.Key.Key_Right)
                self.assertEqual(p.book.currentRow(),1,'canvas must recover shortcut after input focus')
                old_page=p.book.currentRow();old_layer=p.view.currentIndex()
                win.show_page_key('workbench');QTest.qWait(260)
                self.assertIsNot(win.stack.currentWidget(),p)
                alt(Qt.Key.Key_Left);alt(Qt.Key.Key_1)
                self.assertEqual(p.book.currentRow(),old_page,'hidden Roundtrip must not navigate')
                self.assertEqual(p.view.currentIndex(),old_layer,'hidden Roundtrip must not change layer')
                print('PASS actual outer graphics proxy physical Alt navigation/layers, input focus guard and hidden workspace guard',flush=True)
            finally:
                win.close();app.processEvents()
if __name__=='__main__':unittest.main()

