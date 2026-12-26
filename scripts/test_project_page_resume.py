"""Project-specific page resume through real Qt workspace and reader entry points."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import json
from pathlib import Path
import tempfile
import time
import unittest
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from manga_hd_transfer.gui_qt import StudioWindow
from manga_hd_transfer import roundtrip_workspace as ws
from manga_hd_transfer.project_workspace import ProjectWorkspaceManager, SESSION_FILE
from manga_hd_transfer.models import PagePair
from manga_hd_transfer.io_utils import save_json
from manga_hd_transfer.studio_state import TEXT_LAYER_REPLACE

class ProjectPageResumeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QApplication.instance() or QApplication([])

    def window(self, root):
        win=StudioWindow()
        win.project_workspace_manager.workspace_root=root
        win.show();self.app.processEvents()
        return win

    def choose(self, win, path):
        win.show_page_key('workspace')
        panel=win.workspace
        panel.set_kind(1);panel.refresh();self.app.processEvents()
        item=next(panel.rt_list.item(i) for i in range(panel.rt_list.count())
                  if panel.rt_list.item(i).data(Qt.ItemDataRole.UserRole)==str(path))
        pos=panel.rt_list.visualItemRect(item).center()
        QTest.mouseClick(panel.rt_list.viewport(),Qt.MouseButton.LeftButton,pos=pos)
        QTest.mouseDClick(panel.rt_list.viewport(),Qt.MouseButton.LeftButton,pos=pos)
        page=win.loaded_page('roundtrip')
        deadline=time.monotonic()+10
        while page._task is not None and time.monotonic()<deadline:
            self.app.processEvents();time.sleep(.01)
        self.assertIsNone(page._task)
        self.assertEqual(page.dest,path)
        return page

    def test_roundtrip_per_project_restart_reorder_and_removed_page(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            a,b=(ws.create(root,name) for name in ('A','B'))
            for i,project in enumerate((a,b)):
                files=[]
                for n in range(4):
                    path=project/'00_原图'/f'{n:03}.png'
                    Image.new('RGB',(80,110),(50*i,50*n,70)).save(path)
                    files.append(path)
                ws.write_queue(project,files)
            win=self.window(root)
            try:
                p=self.choose(win,a)
                self.assertEqual(p.book.currentRow(),0)
                p.book.setCurrentRow(2)
                self.assertEqual(ws.require_manifest(a)['last_page'],'002.png')
                QTest.mouseClick(p.focus_btn,Qt.MouseButton.LeftButton)
                QTest.mouseClick(p.next_page_btn,Qt.MouseButton.LeftButton)
                self.assertEqual(ws.require_manifest(a)['last_page'],'003.png')
                p=self.choose(win,b)
                self.assertEqual(p.book.currentRow(),0)
                p.book.setCurrentRow(1)
                self.assertEqual(ws.require_manifest(b)['last_page'],'001.png')
                p=self.choose(win,a)
                self.assertEqual(p.current()['source'].name,'003.png')
            finally:
                win.close();self.app.processEvents()
            # New window and durable metadata, not in-memory selection.
            # Same filename at a new row: filename wins over the saved index.
            queue=ws.read_queue(a)
            ws.write_queue(a,[queue[3],*queue[:3]])
            win=self.window(root)
            try:
                p=self.choose(win,a)
                self.assertEqual(p.current()['source'].name,'003.png')
                self.assertEqual(p.book.currentRow(),0)
                p=self.choose(win,b)
                self.assertEqual(p.current()['source'].name,'001.png')
                p=self.choose(win,a)
                p.book.setCurrentRow(3)
                self.assertEqual(p.current()['source'].name,'002.png')
            finally:
                win.close();self.app.processEvents()
            queue=ws.read_queue(a)
            ws.write_queue(a,queue[:-1])
            win=self.window(root)
            try:
                p=self.choose(win,a)
                self.assertEqual(p.book.currentRow(),2)
                self.assertEqual(p.current()['source'].name,'001.png')
            finally:
                win.close();self.app.processEvents()

    def _paired_project(self,manager,name):
        info=manager.create_project(name)
        pairs=[]
        for i in range(4):
            source=manager.source_dir/f'{i:03}.png'
            target=manager.target_dir/f'{i:03}.png'
            Image.new('RGB',(80,110),(0,100,50*i)).save(source)
            Image.new('RGB',(80,110),(100,0,50*i)).save(target)
            pairs.append(PagePair(source_path=str(source),target_path=str(target),
                                  source_index=i,target_index=i,confidence=1.,score=1.))
        manager.save_session(source_dir=str(manager.source_dir),target_dir=str(manager.target_dir),
                             pairs=pairs,book_pairing_ready=True)
        return Path(info.path),pairs

    def test_paired_reader_and_review_restore(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);manager=ProjectWorkspaceManager(root)
            a,pairs=self._paired_project(manager,'CN-A')
            b,_=self._paired_project(manager,'CN-B')
            win=self.window(root)
            try:
                win.workspace_activate_project(str(a))
                win.show_page_key('workbench');self.app.processEvents()
                win.set_selected_page(1)
                self.assertEqual(json.loads((a/SESSION_FILE).read_text())['selected_index'],1)
                QTest.mouseClick(win.workbench.reading_mode,Qt.MouseButton.LeftButton)
                self.app.processEvents()
                dialog=win.workbench._reading_dialog
                self.assertIsNotNone(dialog)
                QTest.mouseClick(dialog.next_button,Qt.MouseButton.LeftButton)
                self.assertEqual(dialog.page_index,2)
                self.assertEqual(json.loads((a/SESSION_FILE).read_text())['selected_index'],2)
                dialog.reject();self.app.processEvents()
                self.assertEqual(win.state.selected_index,2)
                review_root=win.project_workspace_manager.output_dir/TEXT_LAYER_REPLACE
                win.show_page_key('roundtrip')
                page=win.loaded_page('roundtrip')
                page.open_project_pairs(pairs,review_root,focus_target=pairs[2].target_path)
                page.book.setCurrentRow(3)
                self.assertEqual(win.state.selected_index,3)
                self.assertEqual(json.loads((a/SESSION_FILE).read_text())['selected_index'],3)
                win.workspace_activate_project(str(b))
                self.assertEqual(win.state.selected_index,0)
                win.set_selected_page(1)
                win.workspace_activate_project(str(a))
                self.assertEqual(win.state.selected_index,3)
            finally:
                win.close();self.app.processEvents()
            raw=json.loads((a/SESSION_FILE).read_text())
            raw['pairs'].insert(0,raw['pairs'].pop(3))
            save_json(a/SESSION_FILE,raw)
            win=self.window(root)
            try:
                win.workspace_activate_project(str(a))
                self.assertEqual(win.state.selected_index,0)
                self.assertEqual(Path(win.current_pair().target_path).name,'003.png')
                win.workspace_activate_project(str(b))
                self.assertEqual(win.state.selected_index,1)
            finally:
                win.close();self.app.processEvents()

if __name__=='__main__':
    unittest.main()
