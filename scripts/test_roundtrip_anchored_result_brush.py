"""Result white brush retains canvas paint and erases moved lettering support."""
import copy,json,tempfile,unittest
from pathlib import Path
import numpy as np
from PIL import Image
from manga_hd_transfer import roundtrip_translation_brush as brush
from manga_hd_transfer import roundtrip_free_layers as free
from manga_hd_transfer import roundtrip_layer_archive as archive
from manga_hd_transfer import roundtrip_live_layout as layout
from manga_hd_transfer import roundtrip_service as service
from manga_hd_transfer import roundtrip_workspace as ws
from manga_hd_transfer.roundtrip_composite import read


def sample_layers():
    a=np.ones((20,20),np.float32)
    c=np.zeros((20,20,3),np.uint8)
    return {'a':([30,20,50,40],a,c,[40,30]),'b':([75,75,95,95],a.copy(),c.copy(),[85,85])}

class AnchoredResultBrushTest(unittest.TestCase):
    def test_legacy_pose_is_migrated_before_move_and_survives_reopen(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=ws.create(Path(tmp),'test')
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
            stroke=brush.add(None,reg,160,120,'solid',[[35,30]],9,[255]*3,white_is_erase=False)
            legacy=copy.deepcopy(stroke)
            data=dict(shape=plate.shape[:2],layers=layers,protected=np.zeros(plate.shape[:2],bool),
                      aliases={},fill_owners={},base={},strokes={})
            raw=archive.encode(data)
            p=archive.archive_path(root,dst);p.write_bytes(raw)
            initial,_=free.compose(plate,layers,entries,result_brush=stroke)
            service.save_png(dst,initial)
            receipt=dict(reg,regions=entries,source_sha256=service.sha(source),output_sha256=service.sha(dst),
                clean_preview_rel=plate_path.relative_to(root).as_posix(),clean_preview_sha256=service.sha(plate_path),
                direct_layers_sha256=archive.checksum(raw),skipped_region_checks=True,full_sheet_lettering=True,
                result_brush=stroke)
            record=dict(reg,source_sha256=receipt['source_sha256'],direct_output_rel=dst.relative_to(root).as_posix(),
                        direct_output_sha256=receipt['output_sha256'],result_brush=stroke)
            service.save_document(receipt_path,receipt);service.save_document(record_path,record)
            def reload():
                r=json.loads(receipt_path.read_text());review=json.loads(record_path.read_text())
                arc=archive.load(root,dst,r,plate.shape[:2])[1]
                e=r['regions'][0]
                return dict(root=root,key='a',box=layers['a'][0],anchor_xy=layers['a'][3],
                    offset=e['paste_offset'],scale=e['paste_scale'],frame=read(dst),
                    layer_archive=arc,receipt=r,record=review,dst=dst,record_path=record_path,
                    receipt_path=receipt_path,paths={f:service.sha(f) for f in (source,dst,plate_path,p,record_path,receipt_path)},
                    local={'cleaned':plate},direct=True,free_placement=True,original=plate)
            state=layout.apply_edit(reload(),[32,1],100)
            self.assertIsNotNone(state)
            payload=state['record']['result_brush']
            self.assertEqual(payload['actions'][0]['layer_poses']['a'][1],[30,20,50,40])
            self.assertNotIn('b',payload['actions'][0]['layer_poses'])
            # White paint remains on the canvas, but the re-positioned glyph's
            # previously covered center is now transparent, not opaque white.
            result=read(dst)
            np.testing.assert_array_equal(result[30,35],[255]*3)
            np.testing.assert_array_equal(result[31,67],[119]*3)
            np.testing.assert_array_equal(result[22,79],[0]*3)
            np.testing.assert_array_equal(result[85,85],[0]*3)
            self.assertEqual(archive.checksum(p.read_bytes()),archive.checksum(raw))
            # Multiple moves and scaling preserve the same canonical mask.
            second=layout.apply_edit(reload(),[58,10],150)
            self.assertEqual(second['record']['result_brush'],payload)
            masks=brush.result_layer_masks(payload,layers,second['receipt']['regions'])
            self.assertTrue(masks['a'][10,5])
            x,y,u,v=brush.result_layer_pose(layers['a'],second['receipt']['regions'][0])[1]
            self.assertTrue(np.all(read(dst)[y+15,x+8]==119))
            # Undo position, restore original exact page overlay and pixel values.
            self.assertIsNotNone(layout.apply_edit(reload(),[0,0],100))
            np.testing.assert_array_equal(read(dst),initial)
            self.assertIsNotNone(layout.apply_edit(reload(),[32,1],100))
            # Erasing the result stroke and undoing it affect only result
            # history, never the original or translated-layer archive.
            erase=brush.add(payload,reg,160,120,'erase',[[35,30]],21,white_is_erase=False)
            self.assertTrue(brush.edit_result(root,source,dst,reg,erase))
            np.testing.assert_array_equal(read(dst)[31,67],[0]*3)
            self.assertTrue(brush.edit_result(root,source,dst,reg,payload))
            np.testing.assert_array_equal(read(dst)[31,67],[119]*3)
            self.assertTrue(brush.edit_result(root,source,dst,reg,brush.empty(reg,160,120)))
            np.testing.assert_array_equal(read(dst)[31,67],[0]*3)
            self.assertEqual(archive.checksum(p.read_bytes()),archive.checksum(raw))
            np.testing.assert_array_equal(read(source),plate)

    def test_new_strokes_anchor_current_pose_and_other_layers_are_not_modified(self):
        layers=sample_layers()
        reg=dict(aligned_sha256='a',return_sha256='b')
        e=[dict(id='a',paste_offset=[20,0],paste_scale=100),dict(id='b')]
        p=brush.add(None,reg,160,120,'solid',[[55,30]],7,[255]*3,white_is_erase=False)
        brush.capture_result_poses(p,layers,e)
        brush.validate(p,reg,160,120)
        self.assertEqual(p['actions'][0]['layer_poses']['a'][1],[50,20,70,40])
        self.assertNotIn('b',p['actions'][0]['layer_poses'])
        e[0]['paste_offset']=[50,0]
        m=brush.result_layer_masks(p,layers,e)
        self.assertTrue(m['a'][10,5]);self.assertNotIn('b',m)
        np.testing.assert_array_equal(layers['a'][1],np.ones((20,20)))
        # A non-white result stroke remains page-only.
        p=brush.add(p,reg,160,120,'solid',[[85,85]],9,[23,45,90],white_is_erase=False)
        brush.capture_result_poses(p,layers,e)
        self.assertNotIn('layer_poses',p['actions'][1])
        self.assertNotIn('b',brush.result_layer_masks(p,layers,e))

if __name__=='__main__':unittest.main()
