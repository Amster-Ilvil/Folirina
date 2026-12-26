"""Chronological white result paint versus movable lettering, without source edits."""
import copy,json,tempfile,unittest
from pathlib import Path
import numpy as np
from manga_hd_transfer import roundtrip_translation_brush as brush
from manga_hd_transfer import roundtrip_free_layers as free
from manga_hd_transfer import roundtrip_layer_archive as archive
from manga_hd_transfer import roundtrip_live_layout as layout
from manga_hd_transfer import roundtrip_service as service
from manga_hd_transfer import roundtrip_workspace as ws
from manga_hd_transfer.roundtrip_composite import read
from test_roundtrip_anchored_result_brush import sample_layers

class ResultBrushOrderTest(unittest.TestCase):
    def test_old_white_canvas_paint_under_crossing_layer_and_new_white_above(self):
        reg=dict(aligned_sha256='a',return_sha256='b')
        layers=sample_layers()
        plate=np.full((120,160,3),119,np.uint8)
        entries=[dict(id='a',paste_offset=[0,0],paste_scale=100),dict(id='b',paste_offset=[0,0],paste_scale=100)]
        stroke=brush.add(None,reg,160,120,'solid',[[35,30]],9,[255]*3,white_is_erase=False)
        brush.capture_result_poses(stroke,layers,entries)
        self.assertEqual(set(stroke['actions'][0]['layer_poses']),{'a'})
        old,_=free.compose(plate,layers,entries,result_brush=stroke)
        self.assertTrue(np.all(old[30,35]==255))
        brush.raise_result_layers(stroke,['a'])
        entries[0]['paste_offset']=[-13,0]
        first,_=free.compose(plate,layers,entries,['a'],result_brush=stroke)
        # Original concealed ink follows its canonical suppression mask;
        # previously unpainted ink can cross the old fixed white brush.
        np.testing.assert_array_equal(first[30,22],[119]*3)
        np.testing.assert_array_equal(first[30,35],[0]*3)
        # Untouched white pixels at the old position remain opaque.
        np.testing.assert_array_equal(first[30,39],[255]*3)
        # Another layer never touched by the old white brush can cross it.
        brush.raise_result_layers(stroke,['b'])
        entries[1]['paste_offset']=[-50,-55]
        self.assertEqual(set(stroke['actions'][0]['raised_layers']),{'a','b'})
        self.assertEqual(set(brush.result_layer_masks(stroke,layers,entries)),{'a'})
        crossed,_=free.compose(plate,layers,entries,['a','b'],result_brush=stroke)
        self.assertTrue(np.all(crossed[30,35]==0))
        # A new white stroke covers the current, moved glyph immediately,
        # and undo removes exactly that latest action/order.
        new=brush.add(stroke,reg,160,120,'solid',[[35,30]],5,[255]*3,white_is_erase=False)
        brush.capture_result_poses(new,layers,entries)
        brush.validate(new,reg,160,120)
        self.assertNotIn('raised_layers',new['actions'][-1])
        over,_=free.compose(plate,layers,entries,['a','b'],result_brush=new)
        self.assertTrue(np.all(over[30,35]==255))
        new['actions'].pop()
        undone,_=free.compose(plate,layers,entries,['a','b'],result_brush=new)
        np.testing.assert_array_equal(undone,crossed)
        # Restore pose reproduces original alpha and white cover exactly.
        entries[0]['paste_offset']=[0,0];entries[1]['paste_offset']=[0,0]
        restored,_=free.compose(plate,layers,entries,result_brush=stroke)
        np.testing.assert_array_equal(restored,old)
        # Immutable archive is unaffected by any compositing order.
        for _,alpha,_,_ in layers.values():self.assertTrue(np.all(alpha==1.))

    def test_transactions_with_unanchored_white_crossing_and_late_erase(self):
        # White paint originally touches no layer. In this case no canonical
        # suppression mask can trigger a recomposite; raised_layers must.
        with tempfile.TemporaryDirectory() as tmp:
            root=ws.create(Path(tmp),'brush-order')
            source=service.workspace_path(root,Path('00_原图')/'page.png')
            dst=service.workspace_path(root,Path('03_回贴成品')/'page-直接回贴.png')
            plate_path=service.workspace_path(root,Path('07_清底预览')/'page.png')
            record_path=service.workspace_path(root,Path('复核记录')/'page.json')
            receipt_path=service.workspace_sidecar(root,dst)
            for p in (source,dst,plate_path,record_path,receipt_path):p.parent.mkdir(parents=True,exist_ok=True)
            plate=np.full((120,160,3),119,np.uint8)
            for p in (source,plate_path):service.save_png(p,plate)
            layers=sample_layers();entries=[dict(id=k,paste_offset=[0,0],paste_scale=100) for k in layers]
            reg=dict(aligned_sha256='a',return_sha256='b')
            p=brush.add(None,reg,160,120,'solid',[[65,30]],11,[255]*3,white_is_erase=False)
            # Simulate an R28 legacy brush lacking explicit chronological order.
            brush.capture_result_poses(p,layers,entries)
            self.assertEqual(p['actions'][0]['layer_poses'],{})
            data=dict(shape=plate.shape[:2],layers=layers,protected=np.zeros(plate.shape[:2],bool),
                      aliases={},fill_owners={},base={},strokes={})
            raw=archive.encode(data)
            arc=archive.archive_path(root,dst);arc.write_bytes(raw)
            initial,_=free.compose(plate,layers,entries,result_brush=p)
            service.save_png(dst,initial)
            receipt=dict(reg,regions=entries,source_sha256=service.sha(source),output_sha256=service.sha(dst),
                clean_preview_rel=plate_path.relative_to(root).as_posix(),clean_preview_sha256=service.sha(plate_path),
                direct_layers_sha256=archive.checksum(raw),skipped_region_checks=True,full_sheet_lettering=True,
                result_brush=p)
            record=dict(reg,source_sha256=receipt['source_sha256'],direct_output_rel=dst.relative_to(root).as_posix(),
                        direct_output_sha256=receipt['output_sha256'],result_brush=p)
            service.save_document(receipt_path,receipt);service.save_document(record_path,record)
            def reload(key='a'):
                r=json.loads(receipt_path.read_text());review=json.loads(record_path.read_text())
                restored=archive.load(root,dst,r,plate.shape[:2])[1]
                e=next(e for e in r['regions'] if e['id']==key)
                return dict(root=root,key=key,box=layers[key][0],anchor_xy=layers[key][3],
                    offset=e['paste_offset'],scale=e['paste_scale'],frame=read(dst),
                    layer_archive=restored,receipt=r,record=review,dst=dst,record_path=record_path,
                    receipt_path=receipt_path,paths={f:service.sha(f) for f in (source,dst,plate_path,arc,record_path,receipt_path)},
                    local={'cleaned':plate},direct=True,free_placement=True,original=plate)
            moved=layout.apply_edit(reload(),[25,0],100)
            self.assertEqual(moved['record']['result_brush']['actions'][0]['raised_layers'],['a'])
            payload=moved['record']['result_brush']
            self.assertFalse(brush.result_layer_masks(payload,layers,moved['receipt']['regions']))
            first=read(dst)
            np.testing.assert_array_equal(first[30,65],[0]*3)
            cache={}
            late=brush.add(payload,reg,160,120,'solid',[[65,30]],5,[255]*3,white_is_erase=False)
            self.assertTrue(brush.edit_result(root,source,dst,reg,late,cache=cache))
            np.testing.assert_array_equal(read(dst)[30,65],[255]*3)
            self.assertTrue(brush.edit_result(root,source,dst,reg,payload,cache=cache))
            np.testing.assert_array_equal(read(dst),first)
            self.assertTrue(brush.edit_result(root,source,dst,reg,late,cache=cache))
            # Move again: brush on currently moved ink now anchors to ink
            # and stays below later placements, while the visible white mark
            # itself remains at the original result coordinate.
            second=layout.apply_edit(reload(),[38,0],100)
            self.assertEqual(second['record']['result_brush']['actions'][-1]['raised_layers'],['a'])
            np.testing.assert_array_equal(read(dst)[30,78],[119]*3)
            kept=second['record']['result_brush']
            erase=brush.add(kept,reg,160,120,'erase',[[65,30]],21,white_is_erase=False)
            self.assertTrue(brush.edit_result(root,source,dst,reg,erase,cache=cache))
            np.testing.assert_array_equal(read(dst)[30,78],[0]*3)
            self.assertTrue(brush.edit_result(root,source,dst,reg,kept,cache=cache))
            np.testing.assert_array_equal(read(dst)[30,78],[119]*3)
            # No source or archive writes.
            np.testing.assert_array_equal(read(source),plate)
            self.assertEqual(archive.checksum(arc.read_bytes()),archive.checksum(raw))

if __name__=='__main__':unittest.main()
