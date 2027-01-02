"""Run: QT_QPA_PLATFORM=offscreen PYTHONPATH=src python -m unittest discover -s tests."""
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
from PySide6.QtCore import QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from manga_hd_transfer import roundtrip_service as svc
from manga_hd_transfer import roundtrip_workspace as workspace
from manga_hd_transfer.roundtrip_composite import read
from manga_hd_transfer.roundtrip_direct_white import masks_and_matte, render
from manga_hd_transfer.roundtrip_registration import _support, LAYERED_RETURN
from manga_hd_transfer.studio_roundtrip_page import RoundtripPage


def regions():
    return [dict(id=f'q00{i}',label='text',bbox_xyxy=b,gemini_context_bbox_xyxy=b,
                 export_kind='white')
            for i,b in enumerate([[20,24,98,105],[85,44,147,132],[135,150,200,215]],1)]


def pump(ms):
    # QTest.qWait() can stall a first-time import inside QThread on Windows
    # PySide6. Pump the same GUI events without that nested wait.
    app=QApplication.instance()
    deadline=time.monotonic()+max(0, ms)/1000
    while time.monotonic()<deadline:
        app.processEvents()
        time.sleep(0.001)


class SelectionTests(unittest.TestCase):
    def test_excluded_box_wins_on_overlap_and_manual_plate_cannot_erase_it(self):
        source=np.full((260,220,3),205,np.uint8)
        donor=np.full_like(source,255)
        donor[50:76,30:190]=0
        coverage=_support(source,regions())>0
        imported=np.full_like(source,245)
        prep=masks_and_matte(source,donor,coverage,regions(),[{'id':'q002','direct_excluded':True}],
                            imported=imported)
        result,changed,entries,_=render(source,prep)
        self.assertTrue(np.array_equal(result[44:132,85:147],source[44:132,85:147]))
        self.assertFalse(changed[44:132,85:147].any())
        self.assertEqual(result[53,42,0],0)
        self.assertEqual([e['id'] for e in entries],['q001'])

    def test_click_boxes_full_height_and_render(self):
        app=QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            p=RoundtripPage(SimpleNamespace(state=SimpleNamespace(config=SimpleNamespace(bubbles=SimpleNamespace(model_copy=lambda **_:None))),_busy_running=lambda:False))
            design_w, design_h = 1280, 850
            # Request the design size. Offscreen CI can show it even when the
            # virtual screen is smaller; a real Windows screen may clamp it.
            p.resize(design_w, design_h);p.show()
            p.dest=workspace.create(root,'selection-test')
            src=p.dest/'00_原图'/'p.png'
            exp=svc.workspace_path(p.dest,Path('01_透明导出')/'p.png')
            aligned=svc.workspace_path(p.dest,Path('02_配准预览')/'p.png')
            ret=svc.workspace_path(p.dest,Path('02_导入回传')/'p.png')
            for path in (src,exp,aligned,ret):path.parent.mkdir(exist_ok=True)
            source=np.full((260,220,3),205,np.uint8)
            donor=np.full_like(source,255)
            donor[66:85,34:45]=0;donor[72:94,85:121]=0;donor[162:188,146:164]=0
            svc.save_png(src,source);svc.save_png(aligned,donor);svc.save_png(ret,donor)
            r=regions()
            Image.fromarray(np.dstack((source,_support(source,r)))).save(exp)
            meta=dict(width=220,height=260,regions=r,source_sha256=svc.sha(src),
                      export_sha256=svc.sha(exp),export_revision='sample-1')
            svc.save_document(svc.workspace_sidecar(p.dest,exp),meta)
            # Populate from the app's workspace path/indexing code, without running registration.
            if not p.pages:
                from PySide6.QtWidgets import QListWidgetItem
                item=QListWidgetItem('p');item.setData(Qt.ItemDataRole.UserRole,'p')
                p.pages['p']={'source':src,'item':item,'edits':[]}
                p.book.addItem(item)
            p.install_export('p',meta,exp)
            row=p.pages['p']
            row.update(registered=dict(path=aligned,return_sha256=svc.sha(ret),
                                       aligned_sha256=svc.sha(aligned),metrics={'origin':LAYERED_RETURN}),
                       **{'return':ret})
            p.book.setCurrentRow(0);p.page_changed()
            app.processEvents()
            # Keep the original canvas contract when the window reached the
            # design size. A smaller screen clamps the window, so then require
            # the canvas to fill the shown page instead of the desktop minimums.
            if p.width() >= design_w and p.height() >= design_h:
                self.assertGreaterEqual(p.canvas.viewport().height(),825)
                self.assertGreater(p.canvas.viewport().width(),550)
            else:
                self.assertGreaterEqual(p.canvas.viewport().height(), p.height() - 40)
                self.assertGreater(p.canvas.viewport().width(), 300)
            self.assertTrue(p.direct_pick_btn.isEnabled())
            p.direct_pick_btn.click();app.processEvents()
            self.assertEqual(p.view.currentIndex(),2)
            self.assertTrue(all(p.table.item(i,0).checkState()==Qt.CheckState.Checked for i in range(3)))
            self.assertFalse(any(e['approved'] for e in row['edits']))
            # Click the visible badge, then use the side checkbox to re-enable.
            badge=p.canvas._pick_chips[1][1]
            pt=badge.deviceTransform(p.canvas.viewportTransform()).map(QPointF(8,8))
            QTest.mouseClick(p.canvas.viewport(),Qt.MouseButton.LeftButton,pos=pt.toPoint());app.processEvents()
            self.assertEqual(row['direct_excluded'],{'q002'})
            self.assertEqual(p.table.item(1,0).checkState(),Qt.CheckState.Unchecked)
            p.table.item(1,0).setCheckState(Qt.CheckState.Checked)
            self.assertEqual(row['direct_excluded'],set())
            pt=p.canvas.mapFromScene(QPointF(115,82))
            QTest.mouseClick(p.canvas.viewport(),Qt.MouseButton.LeftButton,pos=pt);app.processEvents()
            self.assertEqual(row['direct_excluded'],{'q002'})
            p.direct_finish_btn.click()
            for _ in range(1500):
                if p._task is None:break
                pump(20)
            self.assertIsNone(p._task)
            self.assertIn('direct_output',row,getattr(p,'_last_error',''))
            img=read(row['direct_output'])
            self.assertEqual(img[73,39,0],0)
            self.assertEqual(img[85,100,0],205)
            self.assertEqual(img[175,151,0],0)
            self.assertEqual(p.view.currentIndex(),3)
            # Existing merged direct result is editable without another paste.
            from manga_hd_transfer.roundtrip_live_layout import open_edit
            clean=svc.workspace_path(p.dest,Path('07_清底预览')/'p-直接.png')
            original_clean_sha=svc.sha(clean)
            direct_path=row['direct_output']
            tile=next(r['placement'] for r in p.canvas._pick_rows if r['id']=='q001')
            a,b,c,d=tile
            QTest.mouseDClick(p.canvas.viewport(),Qt.MouseButton.LeftButton,
                             pos=p.canvas.mapFromScene(QPointF((a+c)/2,(b+d)/2)))
            def wait_edit():
                for _ in range(1500):
                    if p._task is None:break
                    pump(16)
                self.assertIsNone(p._task)
            wait_edit()
            self.assertTrue(p._live_ink and p.live_bar.isVisible(),getattr(p,'_last_error',''))
            # Drag the actual result frame, then scale through the numeric control.
            a,b,c,d=p.canvas._selected['placement']
            cx,cy=(a+c)/2,(b+d)/2
            QTest.mousePress(p.canvas.viewport(),Qt.MouseButton.LeftButton,
                             pos=p.canvas.mapFromScene(QPointF(cx,cy)))
            QTest.mouseMove(p.canvas.viewport(),p.canvas.mapFromScene(QPointF(cx+8,cy+1)))
            QTest.mouseRelease(p.canvas.viewport(),Qt.MouseButton.LeftButton,
                               pos=p.canvas.mapFromScene(QPointF(cx+8,cy+1)))
            wait_edit()
            self.assertEqual(p._live_ink['offset'],[8,1])
            p.live_scale.setValue(80);pump(270);wait_edit()
            self.assertEqual(p._live_ink['scale'],80)
            moved=read(direct_path)
            self.assertFalse(np.array_equal(moved,img))
            self.assertTrue(np.array_equal(moved[44:132,85:147],img[44:132,85:147]))
            self.assertTrue(np.array_equal(moved[150:215,135:200],img[150:215,135:200]))
            self.assertEqual(svc.sha(clean),original_clean_sha)
            self.assertFalse(any(e.get('paste_offset') for e in row['edits']))
            again=open_edit(src,ret,row['registered'],meta,p.dest,direct_path,'q001')
            self.assertEqual((again['offset'],again['scale']),([8,1],80))
            # Restore original position and size via the GUI; other areas remain intact.
            p.live_reset_btn.click();pump(270);wait_edit()
            self.assertTrue(np.array_equal(read(direct_path),img))
            p.leave_live_ink()
            p.load_review_state(row)
            self.assertEqual(row['direct_excluded'],{'q002'})
            p.uncheck()
            self.assertFalse(p.direct_finish_btn.isEnabled())
            p.approve_all_current()
            self.assertTrue(p.direct_finish_btn.isEnabled())
            p.focus_btn.click(); app.processEvents()
            if p.width() >= design_w:
                self.assertGreater(p.canvas.viewport().width(),1000)
            else:
                self.assertGreater(p.canvas.viewport().width(), int(p.width() * 0.7))
            self.assertTrue(p.reader_header.isVisible())
            self.assertTrue(p._reading_mode)
            self.assertGreaterEqual(p.canvas.viewport().height(),p.height()-p.reader_header.height()-18)
            p.focus_btn.click()
            p.resize(980,650);app.processEvents()
            p.inspector_tabs.setCurrentIndex(p.clean_tools_tab)
            app.processEvents()
            self.assertGreaterEqual(p.canvas.viewport().height(),p.height()-18)
            for button in (p.direct_pick_btn,p.direct_finish_btn,p.clean_prepare_btn,p.clean_move_btn,
                           p.detect_btn,p.guide_export_btn,p.single_return_btn):
                self.assertGreaterEqual(button.width(),button.fontMetrics().horizontalAdvance(button.text())+12,button.text())
            p.close()
