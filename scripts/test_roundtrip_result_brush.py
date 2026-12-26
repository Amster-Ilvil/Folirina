"""Regression through the actual Qt result and donor brush controls."""
import json
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication, QColorDialog
from PySide6.QtTest import QTest

import test_roundtrip_batch_direct as batch
from manga_hd_transfer.gui_qt import StudioWindow
from manga_hd_transfer import roundtrip_workspace as ws, roundtrip_service as service
from manga_hd_transfer import roundtrip_imported_clean as imported
from manga_hd_transfer import roundtrip_translation_brush as brush
from manga_hd_transfer import roundtrip_live_layout as layout
from manga_hd_transfer import roundtrip_clean_preview as clean

class ResultBrushGuiTest(unittest.TestCase):
    def test_white_donor_erases_result_white_paints_and_undo_persists(self):
        with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,{'XDG_CONFIG_HOME':tmp}):
            stage=Path(tmp)
            root=ws.create(stage/'workspaces','brush')
            src=batch.BatchDirectTest._fixture(root,stage,'page',75)
            yy,xx=np.indices((140,180))
            plate=np.stack((xx%100+31,yy%103+61,(xx+yy)%133+43),axis=2).astype(np.uint8)
            png=stage/'texture.png';Image.fromarray(plate).save(png)
            imported.import_page(src,png,root)
            ws.write_queue(root,[src])
            app=QApplication.instance() or QApplication([])
            win=StudioWindow();win.show();win.show_page_key('roundtrip');app.processEvents()
            page=win.loaded_page('roundtrip')
            def idle():
                deadline=time.monotonic()+30
                while time.monotonic()<deadline:
                    app.processEvents()
                    if page._task is None:return
                    time.sleep(.01)
                self.fail('Qt job timed out')
            def click(button):
                self.assertTrue(button.isEnabled(),button.text())
                QTest.mouseClick(button,Qt.MouseButton.LeftButton)
                app.processEvents()
            def stroke(x,y,width):
                (page.result_brush_width if getattr(page,'_brush_on_result',False) else page.translation_brush_width).setValue(width);app.processEvents()
                pos=page.canvas.mapFromScene(QPointF(x,y))
                self.assertTrue(page.canvas.viewport().rect().contains(pos))
                QTest.mouseClick(page.canvas.viewport(),Qt.MouseButton.LeftButton,pos=pos)
                app.processEvents()
            def result():
                path=page.current()['direct_output']
                return np.array(Image.open(path).convert('RGB'))
            def review():
                return json.loads(service.workspace_path(root,Path('复核记录')/'page.json').read_text())
            try:
                page.open_portable_workspace(root);idle()
                inputs={p:service.sha(p) for p in root.rglob('*') if p.is_file()
                        and p.parent.name in ('00_原图','02_导入回传','02_配准预览','08_手动清底图')}
                # Legacy white paint record was actually opaque in v10.
                row=page.current();reg=row['registered']
                old=brush.empty(reg,180,140)
                old['actions']=[dict(kind='solid',color=[255]*3,width=18,points=[[42,50]])]
                page._store_translation_brush(row,old)
                original_planes=brush.planes
                with patch.object(brush,'planes',side_effect=lambda payload,**kw:original_planes(payload,white_is_erase=False)):
                    click(page.translation_apply_btn);idle()
                self.assertTrue(np.all(result()[50,42]==255))
                legacy=result()
                # New engine must repair saved white strokes without drawing again.
                click(page.translation_apply_btn);idle()
                np.testing.assert_array_equal(result()[50,42],plate[50,42])
                repaired=result()
                self.assertEqual(review()['translation_brush'],old)
                # White selected through the actual color-dialog path becomes erase.
                page.inspector_tabs.setCurrentIndex(page.clean_tools_tab)
                with patch.object(QColorDialog,'getColor',return_value=QColor('#ffffff')):
                    click(page.translation_brush_color_btn)
                with patch.object(QColorDialog,'getColor',side_effect=AssertionError('paint must not prompt')):
                    click(page.translation_paint_btn)
                self.assertTrue(page.translation_brush_width.isVisible())
                self.assertTrue(page.translation_brush_slider.isVisible())
                page.translation_brush_slider.setValue(23);app.processEvents()
                self.assertEqual(page.translation_brush_width.value(),23)
                self.assertEqual(page.canvas.brush_width,23)
                QTest.mouseMove(page.canvas.viewport(),page.canvas.mapFromScene(QPointF(54,59)))
                app.processEvents()
                self.assertIsNotNone(page.canvas._brush_cursor)
                self.assertEqual(page.canvas._brush_cursor.rect().width(),23)
                # The pen is still in registered-page coordinates at another zoom.
                page.canvas.scale(1.25,1.25);page.canvas.centerOn(54,59)
                stroke(54,59,16)
                self.assertEqual(review()['translation_brush']['actions'][-1]['kind'],'erase')
                self.assertEqual(review()['translation_brush']['actions'][-1]['width'],16)
                self.assertIsNotNone(page._brush_preview_ram)
                pix_item=page.canvas._pix
                from manga_hd_transfer import roundtrip_clean_preview
                with patch.object(service,'save_png',side_effect=AssertionError('RAM preview must not encode PNG')):
                    stroke(51,54,9)
                self.assertIs(page.canvas._pix,pix_item)
                self.assertEqual(review()['translation_brush']['actions'][-1]['width'],9)
                page.translation_brush_width.setValue(16)
                click(page.translation_apply_btn);idle()
                np.testing.assert_array_equal(result()[59,54],plate[59,54])
                row=page.current()
                # Move the ink before painting. Result brush addresses final coordinates.
                state=layout.open_edit(row['source'],row['return'],row['registered'],row['meta'],
                                       root,row['direct_output'],'a')
                self.assertIsNotNone(layout.apply_edit(state,(24,6),100))
                page.open_portable_workspace(root);idle()
                before=result()
                click(page.result_white_btn)
                pix_item=page.canvas._pix
                stroke(60,45,18)
                self.assertIs(page.canvas._pix,pix_item)
                self.assertIn('normal',page._result_brush_cache)
                white=result()
                self.assertTrue(np.all(white[45,60]==255),page.status.text())
                self.assertEqual(review()['result_brush']['actions'][0]['kind'],'solid')
                self.assertEqual(review()['result_brush']['actions'][0]['color'],[255]*3)
                _,paint,_=brush.planes(review()['result_brush'],white_is_erase=False)
                np.testing.assert_array_equal(white[~paint],before[~paint])
                # Colored result pen also writes immediately without re-extraction.
                with patch.object(QColorDialog,'getColor',return_value=QColor(26,173,202)):
                    click(page.result_brush_color_btn)
                with patch.object(QColorDialog,'getColor',side_effect=AssertionError('paint must not prompt')):
                    click(page.result_paint_btn)
                stroke(139,98,14)
                colored=result()
                np.testing.assert_array_equal(colored[98,139],[26,173,202])
                self.assertEqual(review()['result_brush']['actions'][-1]['width'],14)
                self.assertEqual(page._brush_color(False).name(),'#ffffff')
                self.assertEqual(page._brush_color(True).name(),'#1aadcA'.lower())
                self.assertEqual(page.settings.value('translationBrushColor'),'#ffffff')
                self.assertEqual(page.settings.value('resultBrushColor'),'#1aadca')
                self.assertEqual(int(page.settings.value('translationBrushWidth')),16)
                self.assertEqual(int(page.settings.value('resultBrushWidth')),14)
                page.settings.sync()
                click(page.result_erase_btn);stroke(139,98,6)
                np.testing.assert_array_equal(result()[98,139],before[98,139])
                click(page.result_undo_btn)
                np.testing.assert_array_equal(result(),colored)
                # Reopen project and run whole-page rebuild. Both result and donor
                # edits, including the user move, must be preserved.
                page.end_draw()
                page.open_portable_workspace(root);idle()
                click(page.batch_direct_finish_btn);idle()
                np.testing.assert_array_equal(result(),colored)
                # Another free move must leave the result overlay in final canvas
                # coordinates. Return to the prior pose to confirm exact recovery.
                row=page.current()
                state=layout.open_edit(row['source'],row['return'],row['registered'],row['meta'],
                                       root,row['direct_output'],'a')
                moved=layout.apply_edit(state,(30,9),115)
                self.assertIsNotNone(moved)
                np.testing.assert_array_equal(result()[45,60],[255]*3)
                np.testing.assert_array_equal(result()[98,139],[26,173,202])
                self.assertIsNotNone(layout.apply_edit(moved,(24,6),100))
                page.open_portable_workspace(root);idle()
                np.testing.assert_array_equal(result(),colored)
                click(page.result_undo_btn)
                np.testing.assert_array_equal(result(),white)
                click(page.result_undo_btn)
                np.testing.assert_array_equal(result(),before)
                self.assertNotIn('result_brush',review())
                # Optional neutral QA contact sheet; no private fixtures.
                if os.environ.get('FOLIRINA_BRUSH_QA_PREVIEW'):
                    from PIL import ImageDraw,ImageFont
                    boards=[('OLD - white patch',legacy),('DONOR - transparent erase',repaired),
                            ('RESULT - opaque white',white),('UNDO - previous result',result())]
                    card=Image.new('RGB',(776,214),(243,245,248))
                    draw=ImageDraw.Draw(card)
                    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',12)
                    for i,(caption,pixels) in enumerate(boards):
                        x=i*194+7
                        draw.text((x,12),caption,fill=(15,23,42),font=font)
                        card.paste(Image.fromarray(pixels).resize((180,140),Image.Resampling.NEAREST),(x,48))
                    card.save(os.environ['FOLIRINA_BRUSH_QA_PREVIEW'])
                self.assertTrue(all(service.sha(p)==v for p,v in inputs.items()))
            finally:
                win.close();app.processEvents()

if __name__=='__main__':unittest.main()
