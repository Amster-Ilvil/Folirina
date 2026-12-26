"""Real Qt scale/move/style/reopen controls on synthetic anti-aliased glyphs."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import json,tempfile,time,unittest,uuid
from pathlib import Path
from unittest.mock import patch
import cv2 as cv
import numpy as np
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from manga_hd_transfer.gui_qt import StudioWindow
from manga_hd_transfer import roundtrip_workspace as ws,roundtrip_service as service
from manga_hd_transfer.roundtrip_imported_clean import import_page
from manga_hd_transfer.roundtrip_restore import RestoreState
from manga_hd_transfer.roundtrip_layer_archive import archive_path,load
from manga_hd_transfer.roundtrip_free_layers import mark_placement

def fixture(root,staging,name):
    """Two distinct synthetic outlined / slanted glyphs, clean background pattern."""
    src=root/'00_原图'/f'{name}.png'
    h,w=240,380
    yy,xx=np.indices((h,w))
    plate=np.stack((85+xx%21,102+yy%24,122+(xx+yy)%19),axis=-1).astype(np.uint8)
    original=plate.copy();donor=np.full_like(plate,255)
    regions=[]
    for key,cx,cy,angle,symbol in [('a',95,92,31,'U'),('b',276,110,-17,'A')]:
        cv.rectangle(original,(cx-46,cy-38),(cx+46,cy+43),(15,15,15),-1)
        tile=np.full((100,100,3),255,np.uint8)
        cv.putText(tile,symbol,(20,77),cv.FONT_HERSHEY_DUPLEX,2.45,(12,18,30),5,cv.LINE_AA)
        rot=cv.getRotationMatrix2D((50,50),angle,1)
        tile=cv.warpAffine(tile,rot,(100,100),flags=cv.INTER_LINEAR,borderValue=(255,255,255))
        donor[cy-50:cy+50,cx-50:cx+50]=tile
        box=[cx-51,cy-51,cx+51,cy+51]
        regions.append(dict(id=key,label='sfx',origin='manual',bbox_xyxy=box,shape=box,gemini_context_bbox_xyxy=box,export_kind='tight_reviewed',export_margin=4))
    Image.fromarray(original).save(src)
    clean=staging/f'clean-{name}.png';Image.fromarray(plate).save(clean);import_page(src,clean,root)
    meta=dict(service.manual_meta(src),regions=regions,export_revision=uuid.uuid4().hex,detection_attempted=True)
    ex=service.write_export(original,meta,src,root);meta=json.loads(service.workspace_sidecar(root,ex).read_text())
    ret=service.workspace_path(root,Path('02_导入回传')/src.name);aligned=service.workspace_path(root,Path('02_配准预览')/src.name)
    service.save_png(ret,donor);service.save_png(aligned,donor)
    reg=dict(path=aligned,return_sha256=service.sha(ret),aligned_sha256=service.sha(aligned),metrics=dict(origin='verified_white_text_layer',matte=255))
    edits=RestoreState.edit_rows(meta)
    for e in edits:e['kind']='layered_ink'
    review=dict(source_sha256=meta['source_sha256'],return_rel=ret.relative_to(root).as_posix(),
        aligned_sha256=reg['aligned_sha256'],return_sha256=reg['return_sha256'],metrics=reg['metrics'],edits=edits,
        regions=meta['regions'],direct_unchecked=True,direct_excluded=[],export_revision=meta['export_revision'])
    service.save_document(service.workspace_path(root,Path('复核记录')/f'{name}.json'),review)
    return src

class ScaleControlsTest(unittest.TestCase):
    def test_real_scale_move_fill_undo_restart_and_original_resolution(self):
        with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,{'XDG_CONFIG_HOME':tmp}):
            staging=Path(tmp);root=ws.create(staging/'workspaces','scale-control')
            first=fixture(root,staging,'p1');second=fixture(root,staging,'p2')
            ws.write_queue(root,[first,second])
            app=QApplication.instance() or QApplication([])
            win=StudioWindow();win.resize(1450,940);win.show();win.show_page_key('roundtrip');app.processEvents()
            p=win.loaded_page('roundtrip')
            def idle():
                until=time.monotonic()+30
                while time.monotonic()<until:
                    app.processEvents()
                    if p._task is None:app.processEvents();return
                    time.sleep(.01)
                self.fail('Qt worker: '+p.status.text())
            def click(b):
                self.assertTrue(b.isEnabled(),b.text()+': '+p.status.text())
                b.click();app.processEvents();idle()
            def section(key):
                p.inspector_tabs.setCurrentIndex(p.clean_tools_tab)
                click(p.repair_section_buttons[key])
            def select():
                p.view.setCurrentIndex(3);p.table.selectRow(0);app.processEvents()
                self.assertEqual(p.active_edit()['id'],'a')
            def record():
                receipt=json.loads(service.workspace_sidecar(root,out).read_text())
                self.assertEqual(receipt['output_sha256'],service.sha(out))
                return receipt
            def state(rec,key='a'):
                return next(e for e in rec['regions'] if e['id']==key)
            def pixels():return np.asarray(Image.open(out).convert('RGB'))
            def begin():
                select();section('placement');click(p.result_move_btn);self.assertIsNotNone(p._live_ink,p.status.text())
            def pose(x,y,sc):
                p.live_x.setValue(x);p.live_y.setValue(y);p.live_scale.setValue(sc)
                QTest.qWait(350);idle()
                self.assertEqual((p._live_ink['offset'],p._live_ink['scale']),([x,y],sc),p.status.text())
            try:
                p.open_portable_workspace(root);idle();p.book.setCurrentItem(p.pages['p1']['item']);app.processEvents()
                self.assertTrue(p.direct_finish_btn.isEnabled())
                click(p.direct_finish_btn);row=p.current();out=row['direct_output']
                orig=pixels().copy();rec0=record();arc=archive_path(root,out);arc0=service.sha(arc)
                pinned={f:service.sha(f) for f in (row['source'],row['return'],row['registered']['path'],row['export'],p.review_path(p.pages['p2']))}
                plate=service.workspace_path(root,rec0['clean_preview_rel']);pinned[plate]=service.sha(plate)
                _,archive0=load(root,out,rec0,orig.shape[:2])
                base=archive0['layers']['a']
                begin()
                # Shrink to minimum and raise to maximum; both are snapshots
                # of the original archived glyph, never repeated resampling.
                low=p.live_scale.minimum();high=p.live_scale.maximum()
                pose(0,0,low);small=pixels().copy();small_rec=record();self.assertEqual(state(small_rec)['paste_scale'],low);self.assertEqual(state(small_rec).get('resample_revision'),1)
                pose(30,-18,high);large=pixels().copy();large_rec=record()
                self.assertEqual(state(large_rec)['paste_scale'],high);self.assertEqual(state(large_rec).get('resample_revision'),1)
                self.assertGreater(np.count_nonzero(large!=small),100)
                self.assertEqual(service.sha(arc),arc0)
                # Only the old/new support may change. Other glyph and page
                # artwork remain exact even after negative-offset movement.
                mask=np.zeros(orig.shape[:2],bool)
                mark_placement(mask,base,state(rec0));mark_placement(mask,base,state(large_rec))
                np.testing.assert_array_equal(large[~mask],orig[~mask])
                click(p.live_undo_btn);np.testing.assert_array_equal(pixels(),small)
                self.assertEqual(state(record())['paste_scale'],low)
                pose(30,-18,high);np.testing.assert_array_equal(pixels(),large)
                click(p.live_done_btn)
                self.assertEqual(service.sha(arc),arc0)
                # Reopening and previewing transparent lettering should not
                # alter the saved RGB composite or any immutable inputs.
                p.open_portable_workspace(root);idle();p.book.setCurrentItem(p.pages['p1']['item']);app.processEvents()
                p.view.setCurrentIndex(3);app.processEvents()
                self.assertEqual(state(record())['paste_scale'],high)
                click(p.ink_btn);self.assertTrue(p.current()['ink_preview'].is_file(),p.status.text())
                np.testing.assert_array_equal(pixels(),large)
                rgba=np.asarray(Image.open(p.current()['ink_preview']).convert('RGBA'))
                self.assertEqual(rgba.shape,(*orig.shape[:2],4))
                self.assertGreater(np.count_nonzero(rgba[...,3]),100)
                self.assertEqual(int(rgba[0,0,3]),0)
                clean=np.asarray(Image.open(plate).convert('RGB'))
                alpha=rgba[...,3:4].astype(np.float32)/255.
                recomposed=np.rint(clean*(1-alpha)+rgba[...,:3]*alpha).astype(np.uint8)
                self.assertLessEqual(int(np.abs(recomposed.astype(np.int16)-large.astype(np.int16)).max()),1)
                # Apply a real fill style while scaled; validate only chosen
                # canonical layer changes, scale persists, source unaffected.
                select();section('glyph');click(p.full_white_preset)
                fill_rec=record();self.assertEqual(state(fill_rec)['paste_scale'],high)
                _,filled=load(root,out,fill_rec,orig.shape[:2])
                for i in (1,2):np.testing.assert_array_equal(filled['layers']['b'][i],archive0['layers']['b'][i])
                # Reset the selected box only, back to original donor style,
                # native 100% resolution and original location.
                click(p.reset_frame_btn)
                rec=record();self.assertEqual(state(rec).get('paste_offset',[0,0]),[0,0])
                self.assertEqual(state(rec)['paste_scale'],100)
                np.testing.assert_array_equal(pixels(),orig)
                self.assertEqual({f:service.sha(f) for f in pinned},pinned)
                print('SCALE_CONTROLS: min/max, move, exact undo and repeat, restart, transparent preview, scaled fill, 100% reset, protected source/peer/plate')
            finally:
                if p._task:p._task.requestInterruption();p._task.wait(3000)
                win.close();app.processEvents()
if __name__=='__main__':unittest.main()
