"""Exercise the actual double-click entry point with disposable GUI workspaces."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton, QMessageBox

from manga_hd_transfer import roundtrip_workspace as ws
from manga_hd_transfer.gui_qt import StudioWindow
from manga_hd_transfer.roundtrip_restore import RestoreState


class WorkspaceSwitchTest(unittest.TestCase):
    def test_switch_existing_project_and_switch_during_read(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"XDG_CONFIG_HOME":tmp}):
            app=QApplication.instance() or QApplication([])
            win=StudioWindow()
            win.show()
            try:
                # Use unique disposable project names for this run, rather
                # than scanning or modifying any existing user workspaces.
                win.project_workspace_manager.workspace_root=Path(tmp)/"workspaces"
                root=win.project_workspace_manager.workspace_root
                projects=[ws.create(root,name) for name in ("A","B","C")]
                for i,path in enumerate(projects):
                    images=[]
                    for j in range(3):
                        img=path/"00_原图"/f"{j:03}.png"
                        Image.new("RGB",(64,48),(40+i*70,j*50,25)).save(img)
                        images.append(img)
                    ws.write_queue(path,images)
                workspace=win.workspace

                def wait_idle():
                    deadline=time.monotonic()+6
                    while time.monotonic()<deadline:
                        app.processEvents()
                        page=win.loaded_page("roundtrip")
                        if page and page._task is None:return page
                        time.sleep(.015)
                    self.fail("workspace restore timeout")

                def choose(path):
                    win.show_page_key("workspace")
                    workspace.set_kind(1)
                    app.processEvents()
                    item=next(workspace.rt_list.item(i) for i in range(workspace.rt_list.count())
                              if workspace.rt_list.item(i).data(Qt.ItemDataRole.UserRole)==str(path))
                    pos=workspace.rt_list.visualItemRect(item).center()
                    viewport=workspace.rt_list.viewport()
                    QTest.mouseClick(viewport, Qt.MouseButton.LeftButton, pos=pos)
                    QTest.mouseDClick(viewport, Qt.MouseButton.LeftButton, pos=pos)
                    app.processEvents()
                    self.assertEqual(win.stack.currentIndex(),win.page_index("roundtrip"))

                with patch.object(QMessageBox,"question",side_effect=AssertionError("unexpected modal")):
                    choose(projects[0])
                    page=wait_idle()
                    self.assertEqual(page.dest,projects[0])
                    labels=[w.text() for w in page.findChildren(QPushButton)]
                    self.assertNotIn("打开工作区",labels)
                    self.assertNotIn("项目",labels)
                    choose(projects[1])
                    page=wait_idle()
                    self.assertEqual(page.dest,projects[1])
                    self.assertTrue(all(r["source"].parent==projects[1]/"00_原图" for r in page.pages.values()))
                    original_restore=RestoreState.restore_page
                    def slow_read(self,key,row):
                        time.sleep(.18)
                        return original_restore(self,key,row)
                    with patch.object(RestoreState,"restore_page",slow_read):
                        choose(projects[0])
                        self.assertIsNotNone(page._task)
                        choose(projects[2])
                        page=wait_idle()
                        self.assertEqual(page.dest,projects[2])
                        self.assertTrue(all(r["source"].parent==projects[2]/"00_原图" for r in page.pages.values()))
                    # Re-entering the current project does not replace its
                    # already loaded in-memory page/review state.
                    saved=page.pages
                    choose(projects[2])
                    self.assertIs(page.pages,saved)
            finally:
                page=win.loaded_page("roundtrip")
                if page and page._task:
                    page._task.requestInterruption()
                    page._task.wait(3000)
                    app.processEvents()
                win.close()


if __name__=="__main__":
    unittest.main()
