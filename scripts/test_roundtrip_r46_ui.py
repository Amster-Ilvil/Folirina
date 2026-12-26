"""R46 UI regression: retained geometry, progress, pinned actions, scoped shortcuts."""
import os,tempfile,time,unittest
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from pathlib import Path
from PySide6.QtWidgets import QApplication,QLineEdit
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from manga_hd_transfer.gui_qt import StudioWindow
from manga_hd_transfer import roundtrip_workspace as ws
from test_roundtrip_scale_controls import fixture
class R46UI(unittest.TestCase):
 def test_actual_controls(self):
  with tempfile.TemporaryDirectory() as t:
   root=Path(t);work=ws.create(root/'work','r46-ui')
   first=fixture(work,root,'p1');second=fixture(work,root,'p2');ws.write_queue(work,[first,second])
   app=QApplication.instance() or QApplication([]);win=StudioWindow();win.resize(1360,900);win.show();win.show_page_key('roundtrip');app.processEvents();p=win.loaded_page('roundtrip')
   try:
    p.open_portable_workspace(work);deadline=time.monotonic()+30
    while p._task is not None and time.monotonic()<deadline:QTest.qWait(15)
    self.assertIsNone(p._task);self.assertIs(p.current(),p.pages['p1'])
    self.assertTrue(p.quick_action_panel.isAncestorOf(p.direct_finish_btn))
    p.tick(3,4,'test');self.assertEqual(p.bar.maximum(),4);self.assertEqual(p.bar.value(),3)
    p.canvas.load(first)
    rows=[dict(id='a',clear=[10,10,30,30],direct=[10,10,30,30],checked=True),dict(id='b',clear=[50,50,90,90],direct=[50,50,90,90],checked=False)]
    p.canvas.boxes(rows,0,pick_key='direct');items=list(p.canvas._overlays)
    p.canvas.boxes(rows,1,pick_key='direct');self.assertEqual(items,p.canvas._overlays);self.assertEqual(p.canvas._active_pick_index,1)
    rows[0]['checked']=False;p.canvas.boxes(rows,1,pick_key='direct');self.assertNotEqual(items,p.canvas._overlays)
    # The independent physical-key regression exercises real proxy focus.
    self.assertTrue(p._review_focus_allowed(p.table))
    editor=QLineEdit(p);self.assertFalse(p._review_focus_allowed(editor));editor.deleteLater()
   finally:win.close();app.processEvents()
if __name__=='__main__':unittest.main()
