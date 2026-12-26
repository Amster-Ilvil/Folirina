"""Pixel and transaction equivalence for the bounded result-brush fast path."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from manga_hd_transfer import roundtrip_translation_brush as brush
from manga_hd_transfer import roundtrip_layer_archive as archive
from manga_hd_transfer import roundtrip_service as service
from manga_hd_transfer import roundtrip_workspace as ws
from manga_hd_transfer import roundtrip_clean_preview as clean
from manga_hd_transfer.roundtrip_composite import read
from manga_hd_transfer import roundtrip_live_layout as layout
import test_roundtrip_batch_direct as batch

class ResultFastPathTest(unittest.TestCase):
    def test_roi_matches_original_for_rgb_rgba_edges_and_erase(self):
        rng=np.random.default_rng(21)
        reg=dict(aligned_sha256='a',return_sha256='b')
        for channels in (3,4):
            for w,h in [(16,12),(1430,2000)]:
                base=rng.integers(0,256,(h,w,channels),dtype=np.uint8)
                p=brush.empty(reg,w,h)
                for n in range(15):
                    points=rng.integers([0,0],[w,h],size=(1+n%3,2)).tolist()
                    p=brush.add(p,reg,w,h,'erase' if n%3==2 else 'solid',points,
                                [1,7,38,512][n%4],[255,255,255] if n%2 else [4,125,70],white_is_erase=False)
                    _,paint,rgb=brush.planes(p,white_is_erase=False)
                    expected=base.copy();expected[paint,:3]=rgb[paint]
                    if channels==4:expected[paint,3]=255
                    np.testing.assert_array_equal(brush.apply_result(base.copy(),p),expected)

    def test_verified_cache_and_invalidation(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage=Path(tmp);root=ws.create(stage/'workspaces','fast')
            src=batch.BatchDirectTest._fixture(root,stage,'page',85)
            # Export name depends on workspace version; use the record's metadata.
            meta_path=next(p for p in root.rglob('*.json') if '01_' in str(p.parent) and p.stem=='page')
            meta=json.loads(meta_path.read_text())
            record_path=service.workspace_path(root,Path('复核记录')/'page.json')
            review=json.loads(record_path.read_text())
            ret=service.workspace_path(root,Path('02_导入回传')/src.name)
            aligned=service.workspace_path(root,Path('02_配准预览')/src.name)
            reg=dict(path=aligned,return_sha256=review['return_sha256'],aligned_sha256=review['aligned_sha256'],metrics=review['metrics'])
            clean.finish(clean.prepare(src,ret,reg,meta,review['edits'],root,direct=True))
            output=service.workspace_path(root,Path('03_回贴成品')/'page-直接回贴.png')
            # Some direct call paths leave review result registration to the UI.
            receipt=json.loads(service.workspace_sidecar(root,output).read_text())
            review=json.loads(record_path.read_text())
            review.update(direct_output_rel=output.relative_to(root).as_posix(),direct_output_sha256=receipt['output_sha256'])
            service.save_document(record_path,review)
            cache={}
            before=read(output)
            p=brush.add(None,reg,180,140,'solid',[[20,20]],8,[255]*3,white_is_erase=False)
            self.assertTrue(brush.edit_result(root,src,output,reg,p,cache=cache))
            self.assertIn('normal',cache)
            p=brush.add(p,reg,180,140,'solid',[[30,30]],9,[7,100,190],white_is_erase=False)
            with patch.object(archive,'load',side_effect=AssertionError('verified cache must skip decoding')):
                self.assertTrue(brush.edit_result(root,src,output,reg,p,cache=cache))
            np.testing.assert_array_equal(read(output),brush.apply_result(before.copy(),p))
            # Moving a layer must invalidate even if the archived bytes are unchanged.
            st=layout.open_edit(src,ret,reg,meta,root,output,'a')
            self.assertIsNotNone(layout.apply_edit(st,(9,3),100))
            p=brush.add(p,reg,180,140,'erase',[[30,30]],6,white_is_erase=False)
            with patch.object(archive,'load',wraps=archive.load) as load:
                self.assertTrue(brush.edit_result(root,src,output,reg,p,cache=cache))
                self.assertEqual(load.call_count,1)
            # Tampered archive is still rejected on the next cache hit.
            arc=archive.archive_path(root,output);arc.write_bytes(arc.read_bytes()+b'bad')
            digest=service.sha(output)
            with self.assertRaises(ValueError):brush.edit_result(root,src,output,reg,p,cache=cache)
            self.assertEqual(service.sha(output),digest)

if __name__=='__main__':unittest.main()
