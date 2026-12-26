"""Selected marker modal and overwrite/skip behavior through actual guide controls."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import tempfile,time,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import cv2 as cv
from PIL import Image
from PySide6.QtCore import Qt,QTimer
from PySide6.QtWidgets import QApplication,QDialog,QDialogButtonBox,QListWidget
from manga_hd_transfer.gui_qt import StudioWindow
from manga_hd_transfer import roundtrip_workspace as ws,roundtrip_service as service

class GuideControlsTest(unittest.TestCase):
    def test_selected_guide_marks_preserve_text_and_refresh_all(self):
        with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,{'XDG_CONFIG_HOME':tmp}):
            root=ws.create(Path(tmp)/'workspaces','guide-control')
            sources=[]
            for name in ('page1','page2'):
                src=root/'00_原图'/f'{name}.png'
                pixels=np.full((420,320,3),255,np.uint8)
                boxes=[[36,36,105,112],[190,250,270,345]]
                cv.putText(pixels,'A',(52,80),cv.FONT_HERSHEY_SIMPLEX,1.2,0,3)
                cv.putText(pixels,'B',(210,310),cv.FONT_HERSHEY_SIMPLEX,1.2,0,3)
                Image.fromarray(pixels).save(src)
                regions=[dict(id=f'r{i}',label='sfx',origin='detection',bbox_xyxy=b,shape=b,
                      gemini_context_bbox_xyxy=b,export_kind='tight_sfx',export_margin=4)
                         for i,b in enumerate(boxes)]
                meta=service.manual_meta(src);meta.update(regions=regions,detection_attempted=True)
                export=service.write_export(pixels,meta,src,root)
                sources.append(src)
            ws.write_queue(root,sources)
            app=QApplication.instance() or QApplication([])
            win=StudioWindow();win.resize(1450,940);win.show();win.show_page_key('roundtrip');app.processEvents()
            p=win.loaded_page('roundtrip')
            def idle():
                deadline=time.monotonic()+20
                while time.monotonic()<deadline:
                    app.processEvents()
                    if p._task is None:return
                    time.sleep(.01)
                self.fail('guide worker timeout: '+p.status.text())
            def action(a):
                self.assertTrue(a.isEnabled(),a.text())
                a.trigger();app.processEvents();idle()
            def show_mark_dialog(choose):
                # Drive the real modal and verify initial disabled state; timer
                # callback cannot loop forever if dialog never opens.
                state=[]
                def complete():
                    d=next((w for w in app.topLevelWidgets() if isinstance(w,QDialog) and w.isVisible() and w.windowTitle()=='选择要加角标的开放字'),None)
                    if not d:return
                    choices=d.findChild(QListWidget); buttons=d.findChild(QDialogButtonBox)
                    ok=buttons.button(QDialogButtonBox.StandardButton.Ok)
                    state.append((choices.count(),ok.isEnabled()))
                    if choose:
                        choices.item(0).setCheckState(Qt.CheckState.Checked)
                        state.append(ok.isEnabled());ok.click()
                    else:buttons.button(QDialogButtonBox.StandardButton.Cancel).click()
                QTimer.singleShot(100,complete)
                action(p.guide_select_action)
                self.assertEqual(state[0],(2,False))
                if choose:self.assertTrue(state[1])
            try:
                p.open_portable_workspace(root);idle()
                p.book.setCurrentRow(0);app.processEvents()
                row=p.current();source_hashes={s:service.sha(s) for s in sources}
                export_hashes={r['export']:service.sha(r['export']) for r in p.pages.values()}
                guia=lambda stem: service.workspace_path(root,Path('09_白底翻译图')/(stem+'.png'))
                first=guia('page1');second=guia('page2')
                show_mark_dialog(False)
                self.assertFalse(first.exists())
                show_mark_dialog(True)
                marked=np.asarray(Image.open(first).convert('RGB'))
                red=(marked[:,:,0]>200)&(marked[:,:,1]<100)&(marked[:,:,2]<100)
                self.assertGreater(np.count_nonzero(red[:180]),0)
                self.assertEqual(np.count_nonzero(red[180:]),0)
                # Both original glyphs are still in the guide.
                self.assertGreater(np.count_nonzero(marked[:180].mean(axis=2)<50),0)
                self.assertGreater(np.count_nonzero(marked[180:].mean(axis=2)<50),0)
                chosen_hash=service.sha(first)
                action(p.guide_batch_action)
                self.assertEqual(service.sha(first),chosen_hash)
                self.assertTrue(second.exists())
                # Corrupt only generated guide; batch refresh ALL must replace
                # it while preserving immutable source and transparent export.
                Image.new('RGB',(320,420),(10,150,30)).save(first)
                action(p.guide_all_action)
                refreshed=np.asarray(Image.open(first).convert('RGB'))
                red=(refreshed[:,:,0]>200)&(refreshed[:,:,1]<100)&(refreshed[:,:,2]<100)
                self.assertGreater(np.count_nonzero(red[:180]),0)
                self.assertGreater(np.count_nonzero(red[180:]),0)
                self.assertTrue(all(service.sha(k)==v for k,v in source_hashes.items()))
                self.assertTrue(all(service.sha(k)==v for k,v in export_hashes.items()))
                print('GUIDE_CONTROLS: modal cancel/choose, selected-only red marks, preserve other text, batch skip existing, refresh all overwrite generated only')
            finally:
                if p._task:p._task.requestInterruption();p._task.wait(3000)
                win.close();app.processEvents()

if __name__=='__main__':unittest.main()
