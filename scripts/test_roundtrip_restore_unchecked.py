"""Verify deselect/reselect against the source via the real direct-paste UI."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import json,tempfile,time,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image,ImageDraw
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt,QPointF
from PySide6.QtTest import QTest
from manga_hd_transfer.gui_qt import StudioWindow
from manga_hd_transfer import roundtrip_workspace as ws,roundtrip_service as service
from manga_hd_transfer.roundtrip_layer_archive import load
from manga_hd_transfer.roundtrip_composite import mask_for
from manga_hd_transfer.roundtrip_exclusion_restore import masks
from manga_hd_transfer.roundtrip_full_sheet import prepare
from manga_hd_transfer.roundtrip_free_layers import mark_placement
import test_roundtrip_style_batch as fixture


class RestoreUncheckedTest(unittest.TestCase):
    def test_overlap_preserves_selected_and_donor_only_has_no_source_authority(self):
        base=np.full((80,130,3),120,np.uint8)
        original=base.copy();original[18:40,12:46]=17;original[18:40,45:70]=31
        donor=np.full_like(base,255);donor[23:35,15:42]=0;donor[23:35,55:67]=0
        regions=[dict(id='a',bbox_xyxy=[9,12,50,50],shape=[9,12,50,50],export_kind='tight_sfx'),
                 dict(id='b',bbox_xyxy=[44,12,75,50],shape=[44,12,75,50],export_kind='tight_sfx'),
                 dict(id='donor',bbox_xyxy=[80,12,110,50],shape=[80,12,110,50],export_kind='tight_sfx',donor_only=True)]
        rows=[dict(id='a',direct_excluded=True,restore_excluded_original=True),
              dict(id='b'),dict(id='donor',direct_excluded=True,restore_excluded_original=True,donor_only=True)]
        sm,dm,keys=masks(base.shape,regions,rows)
        self.assertTrue(sm[23,15]);self.assertFalse(sm[23,46]);self.assertFalse(sm[23,85])
        self.assertTrue(dm[23,85])
        p=prepare(base,donor,regions,rows,source=original)
        np.testing.assert_array_equal(p['cleaned'][sm],original[sm])
        np.testing.assert_array_equal(p['cleaned'][~sm],base[~sm])
        self.assertNotIn('a',p['styled_ink_layers'])
        self.assertIn('b',p['styled_ink_layers'])
        self.assertTrue(np.all(base==120))
        self.assertEqual(set(p['restored_original_ids']),{'a','donor'})

    def test_original_only_without_imported_clean(self):
        from manga_hd_transfer import roundtrip_imported_clean as imported,roundtrip_clean_preview as worker
        with tempfile.TemporaryDirectory() as tmp:
            stage=Path(tmp);root=ws.create(stage/'workspaces','all-off')
            src=fixture.StyleBatchTest().fixture(root,stage,'one')
            imported.clear(src,root)
            meta=json.loads(service.workspace_sidecar(root,service.workspace_path(root,Path('01_透明导出')/src.name)).read_text())
            ret=service.workspace_path(root,Path('02_导入回传')/src.name)
            aligned=service.workspace_path(root,Path('02_配准预览')/src.name)
            reg=dict(path=aligned,return_sha256=service.sha(ret),aligned_sha256=service.sha(aligned),
                     metrics=dict(origin='verified_white_text_layer',matte=255))
            edits=[dict(id=r['id'],direct_excluded=True,restore_excluded_original=True) for r in meta['regions']]
            p=worker.prepare(src,ret,reg,meta,edits,root,direct=True)
            self.assertTrue(p['prepared']['restored_original_ids'])
            result=worker.finish(p)
            np.testing.assert_array_equal(np.array(Image.open(result)),np.array(Image.open(src)))

    def test_actual_qt_restore_toggle_recheck_moved_layer_restart(self):
        with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,{'XDG_CONFIG_HOME':tmp}):
            stage=Path(tmp);root=ws.create(stage/'workspaces','unchecked-restore')
            src=fixture.StyleBatchTest().fixture(root,stage,'one')
            other=fixture.StyleBatchTest().fixture(root,stage,'two')
            ws.write_queue(root,[src,other])
            app=QApplication.instance() or QApplication([])
            win=StudioWindow();win.resize(1400,950);win.show();win.show_page_key('roundtrip');app.processEvents()
            page=win.loaded_page('roundtrip')
            def idle():
                until=time.monotonic()+40
                while time.monotonic()<until:
                    app.processEvents()
                    if page._task is None:app.processEvents();return
                    time.sleep(.01)
                self.fail(page.status.text())
            def click(button):
                self.assertTrue(button.isEnabled(),button.text())
                QTest.mouseClick(button,Qt.MouseButton.LeftButton);app.processEvents();idle()
            def check(i,yes):
                page.table.item(i,0).setCheckState(Qt.CheckState.Checked if yes else Qt.CheckState.Unchecked)
                app.processEvents();idle()
            def output():
                return np.array(Image.open(page.current()['direct_output']).convert('RGB'))
            def archived():
                out=page.current()['direct_output'];rec=json.loads(service.workspace_sidecar(root,out).read_text())
                _,archive=load(root,out,rec,(120,245));self.assertIsNotNone(archive)
                return rec,archive
            def pose(rec,key):
                e=next(v for v in rec['regions'] if v['id']==key)
                return tuple(e.get('paste_offset',[0,0])),e.get('paste_scale',100)
            try:
                page.open_portable_workspace(root);idle()
                page.book.setCurrentItem(page.pages['one']['item']);app.processEvents()
                row=page.current();self.assertFalse(page.restore_excluded_original.isChecked())
                original=np.array(Image.open(src).convert('RGB'))
                plate=np.array(Image.open(stage/'clean-one.png').convert('RGB'))
                region=next(r for r in row['meta']['regions'] if r['id']=='b')
                scope=mask_for(original.shape,region['shape'])>0
                targets=[row['source'],row['return'],row['registered']['path'],row['export'],
                         row['imported_clean']['path'],page.review_path(page.pages['two'])]
                untouched={p:service.sha(p) for p in targets}
                page.start_direct_finish();idle()
                page.view.setCurrentIndex(3);page.inspector_tabs.setCurrentIndex(page.clean_tools_tab)
                page._show_repair_section('placement');page.table.selectRow(1);app.processEvents()
                click(page.result_move_btn)
                self.assertIsNotNone(page._live_ink,page.status.text())
                page.live_x.setValue(7);page.live_y.setValue(3);page.live_scale.setValue(110)
                QTest.qWait(350);idle();click(page.live_done_btn)
                prior=output();rec0,arc0=archived();self.assertEqual(pose(rec0,'b'),((7,3),110))
                visible=np.zeros(scope.shape,bool)
                mark_placement(visible,arc0['layers']['b'],next(e for e in rec0['regions'] if e['id']=='b'))
                page.view.setCurrentIndex(2);page.inspector_tabs.setCurrentIndex(0);app.processEvents()
                click(page.restore_excluded_original)
                self.assertTrue(page.current()['restore_excluded_original'])
                check(1,False)
                restored=output();rec1,arc1=archived()
                self.assertNotIn('b',arc1['layers'])
                self.assertEqual(rec1['restored_original_ids'],['b'])
                self.assertGreater(rec1['restored_original_pixels'],500)
                np.testing.assert_array_equal(restored[scope],original[scope])
                np.testing.assert_array_equal(restored[~(scope|visible)],prior[~(scope|visible)])
                self.assertEqual(rec1['excluded_placements']['b']['offset'],[7,3])
                self.assertEqual(page.view.currentIndex(),2)
                # Turning off the feature leaves the unchecked region on
                # the clean plate, not on the Japanese source.
                click(page.restore_excluded_original)
                np.testing.assert_array_equal(output()[scope],plate[scope])
                click(page.restore_excluded_original)
                np.testing.assert_array_equal(output(),restored)
                # The existing on-image selection interaction uses the
                # same switch and refresh path as the table checkbox.
                pt=page.canvas.mapFromScene(QPointF(110,50))
                self.assertTrue(page.canvas.viewport().rect().contains(pt))
                QTest.mouseClick(page.canvas.viewport(),Qt.MouseButton.LeftButton,pos=pt)
                app.processEvents();idle()
                self.assertNotIn('b',page.current()['direct_excluded'])
                np.testing.assert_array_equal(output(),prior)
                rec2,arc2=archived();self.assertEqual(pose(rec2,'b'),((7,3),110))
                for k,v in arc0['layers'].items():
                    a=arc2['layers'][k]
                    self.assertEqual(v[0],a[0]);np.testing.assert_array_equal(v[1],a[1]);np.testing.assert_array_equal(v[2],a[2])
                check(1,False)
                page.open_portable_workspace(root);idle()
                page.book.setCurrentItem(page.pages['one']['item']);app.processEvents()
                self.assertTrue(page.restore_excluded_original.isChecked())
                np.testing.assert_array_equal(output(),restored)
                check(1,True);np.testing.assert_array_equal(output(),prior)
                self.assertEqual({p:service.sha(p) for p in targets},untouched)
                # All boxes unchecked: this is a valid explicit original
                # restoration, not an error for “no translated layer”.
                check(0,False);check(1,False);check(2,False)
                np.testing.assert_array_equal(output(),original)
                check(1,True)
                self.assertEqual(pose(archived()[0],'b'),((7,3),110))
                # Rapid in-flight selection updates are accepted without
                # mutating the already submitted worker's saved signature.
                check(0,True);check(2,True)
                np.testing.assert_array_equal(output(),prior)
                page.view.setCurrentIndex(2);app.processEvents()
                page.table.item(0,0).setCheckState(Qt.CheckState.Unchecked)
                self.assertIsNotNone(page._task)
                self.assertTrue(page.table.isEnabled())
                submitted=set(page.current()['direct_excluded'])
                page.table.item(1,0).setCheckState(Qt.CheckState.Unchecked)
                page.canvas_pick_region(2)
                self.assertEqual(page.current()['direct_excluded'],submitted)
                self.assertEqual(page._exclusion_selection(page.current()),{'a','b','c'})
                idle()
                self.assertEqual(page.current()['direct_excluded'],{'a','b','c'})
                np.testing.assert_array_equal(output(),original)
                # Four quick requests, including repeated toggles, reduce to
                # the latest requested selection, not four stale renders.
                page.table.item(0,0).setCheckState(Qt.CheckState.Checked)
                self.assertTrue(page.table.isEnabled())
                page.table.item(1,0).setCheckState(Qt.CheckState.Checked)
                page.table.item(1,0).setCheckState(Qt.CheckState.Unchecked)
                page.table.item(2,0).setCheckState(Qt.CheckState.Checked)
                page.table.item(1,0).setCheckState(Qt.CheckState.Checked)
                idle()
                self.assertEqual(page.current()['direct_excluded'],set())
                np.testing.assert_array_equal(output(),prior)
                self.assertEqual(pose(archived()[0],'b'),((7,3),110))
                # Stop cancels rendering, not previously requested check
                # state; the saved review remains correct and resumable.
                page.table.item(0,0).setCheckState(Qt.CheckState.Unchecked)
                self.assertIsNotNone(page._task)
                page.table.item(1,0).setCheckState(Qt.CheckState.Unchecked)
                page.stop();idle()
                self.assertEqual(page.current()['direct_excluded'],{'a','b'})
                review=json.loads(page.review_path(page.current()).read_text())
                self.assertEqual(set(review['direct_excluded']),{'a','b'})
                self.assertNotIn('direct_output_rel',review)
                page.start_direct_finish();idle()
                self.assertEqual(set(archived()[0]['restored_original_ids']),{'a','b'})
                page.open_portable_workspace(root);idle()
                page.book.setCurrentItem(page.pages['one']['item']);app.processEvents()
                self.assertEqual(page.current()['direct_excluded'],{'a','b'})
                self.assertEqual(set(archived()[0]['restored_original_ids']),{'a','b'})
                check(0,True);check(1,True)
                np.testing.assert_array_equal(output(),prior)
                # Optional neutral synthetic comparison (never package images).
                to=os.environ.get('FOLIRINA_UNCHECK_QA_PREVIEW')
                if to:
                    card=Image.new('RGB',(3*245,145),'white');d=ImageDraw.Draw(card)
                    for i,(label,im) in enumerate([('Translated',prior),('Unchecked: Japanese original',restored),('Switch off: blank',plate)]):
                        card.paste(Image.fromarray(im),(i*245,24));d.text((i*245+4,4),label,fill='black')
                    card.save(to)
            finally:win.close();app.processEvents()

if __name__=='__main__':unittest.main()
