import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import numpy as np

from manga_hd_transfer import roundtrip_clean_preview as preview
from manga_hd_transfer import roundtrip_detect_clean as detected
from manga_hd_transfer import roundtrip_service as service
from manga_hd_transfer.roundtrip_composite import read
from manga_hd_transfer.roundtrip_direct_white import quick_heal
from manga_hd_transfer.roundtrip_quality_brush import quality_heal


def fixture(kind):
    h,w=260,440
    yy,xx=np.mgrid[:h,:w]
    mask=((xx-220)/25)**2+((yy-130)/20)**2<1
    if kind=='gradient':
        original=np.uint8(np.stack([78+.21*xx+.12*yy,92+.17*xx+.11*yy,148+.1*xx+.07*yy],axis=-1))
    elif kind=='repeat':
        cell=np.sin(xx*2*np.pi/12)*np.cos(yy*2*np.pi/12)
        original=np.uint8(np.stack([100+45*cell,150+28*cell,190+12*np.cos(yy*2*np.pi/12)],axis=-1))
    elif kind=='flat':
        original=np.full((h,w,3),185,np.uint8)
    elif kind=='complex':
        original=np.random.default_rng(18).integers(0,255,(h,w,3),dtype=np.uint8)
    else:
        raise ValueError(kind)
    source=original.copy();source[mask]=[15,18,20]
    return original,source,mask


class TestQualityBrush(unittest.TestCase):
    def test_contextual_flat_gradient_repeating(self):
        for kind,backend in [('flat','verified-flat'),('gradient','verified-gradient'),('repeat','verified-repeat')]:
            with self.subTest(kind=kind),patch('manga_hd_transfer.lama_manga_runtime.status',
                                            return_value=SimpleNamespace(ready=False)):
                original,source,mask=fixture(kind)
                result,report=quality_heal(source,mask)
                self.assertEqual(report['backend'],backend)
                self.assertFalse(report['real_inference'])
                np.testing.assert_array_equal(result[~mask],source[~mask])
                old=np.abs(quick_heal(source,mask)[mask].astype(float)-original[mask]).mean()
                new=np.abs(result[mask].astype(float)-original[mask]).mean()
                self.assertLess(new,old*.5)

    def test_unverified_texture_fails_without_model(self):
        _,source,mask=fixture('complex')
        saved=source.copy()
        with patch('manga_hd_transfer.lama_manga_runtime.status',return_value=SimpleNamespace(ready=False)):
            with self.assertRaisesRegex(RuntimeError,'LaMa Manga'):
                quality_heal(source,mask)
        np.testing.assert_array_equal(saved,source)

    def test_model_mask_guard_and_tone_calibration(self):
        h,w=190,280; yy,xx=np.mgrid[:h,:w]
        mask=((xx-140)/30)**2+((yy-95)/25)**2<1
        # Low-contrast stripe field: not a plain color or bounded quadratic
        # plane, but its boundary is smooth enough for tone comparison.
        stripe=20*np.sin(xx*.17)+17*np.cos(yy*.16)
        original=np.uint8(np.stack([80+stripe,140+stripe,190+stripe],axis=-1))
        source=original.copy();source[mask]=[0,0,0]
        def fake_model(current,infer_mask,*,crop_margin):
            self.assertEqual(crop_margin,256)
            self.assertTrue(np.all(infer_mask[mask]))
            self.assertGreater(infer_mask.sum(),mask.sum())
            drawn=current.copy()
            drawn[infer_mask]=original[infer_mask]+18
            return drawn,{'real_inference':True}
        with patch('manga_hd_transfer.lama_manga_runtime.status',return_value=SimpleNamespace(ready=True)),              patch('manga_hd_transfer.roundtrip_lama.run_lama',side_effect=fake_model) as model:
            result,report=quality_heal(source,mask)
            model.assert_called_once()
        self.assertTrue(report['real_inference'])
        self.assertEqual(report['backend'],'lama-manga')
        np.testing.assert_array_equal(result[~mask],source[~mask])
        self.assertLess(np.abs(result[mask].astype(float)-original[mask]).mean(),1)

    def test_failed_model_does_not_publish(self):
        _,source,mask=fixture('complex')
        before=source.copy()
        with patch('manga_hd_transfer.lama_manga_runtime.status',return_value=SimpleNamespace(ready=True)),              patch('manga_hd_transfer.roundtrip_lama.run_lama',return_value=(source.copy(),{'real_inference':False})):
            with self.assertRaisesRegex(RuntimeError,'像素核验'):
                quality_heal(source,mask)
        np.testing.assert_array_equal(source,before)

    def test_late_imported_clean_explicit_native_brush_mask_authority(self):
        original,source,mask=fixture('repeat')
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);src=root/'src.png'
            service.save_png(src,source)
            state=dict(source=src,root=root,files={src:service.sha(src)},direct=True,
                       imported_clean_sha256=service.sha(src),undo=[],
                       prepared=dict(cleaned=source.copy(),clear=mask.copy(),
                                     fix_mask=np.zeros_like(mask),fixes=[]))
            shape=[185,102,255,160]
            _,window,local=detected.free_selection(shape,source.shape[1],source.shape[0])
            scope=np.zeros_like(mask);scope[window]=local
            def clean_rgb(plate,gesture,*,stopped):
                np.testing.assert_array_equal(plate,source)
                np.testing.assert_array_equal(gesture,scope)
                result=plate.copy();result[scope]=original[scope]
                return result,gesture.copy()
            with patch('manga_hd_transfer.koharu_native_cleanup.brush',side_effect=clean_rgb) as bridge:
                out=preview.repair(state,detected.FREE_KEY,shape,'koharu_native')
                bridge.assert_called_once()
            np.testing.assert_array_equal(out['prepared']['cleaned'],original)
            np.testing.assert_array_equal(out['prepared']['cleaned'][~scope],source[~scope])
            np.testing.assert_array_equal(read(src),source)
            with patch('manga_hd_transfer.koharu_native_cleanup.brush',
                       return_value=(original.copy(),np.ones_like(mask))):
                with self.assertRaisesRegex(RuntimeError,'超出涂抹范围'):
                    preview.repair(out,detected.FREE_KEY,shape,'koharu_native')
            np.testing.assert_array_equal(read(out['path']),original)
            undone=preview.undo(out)
            np.testing.assert_array_equal(undone['prepared']['cleaned'],source)

    def test_actual_clean_preview_repair_undo_restore_receipt(self):
        _,source,_=fixture('flat')
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); src=root/'src.png'
            service.save_png(src,source)
            h,w=source.shape[:2]
            data={'source_sha256':service.sha(src),'width':w,'height':h,'regions':[]}
            state=detected.start_manual(src,data,root)
            # two gestures; the second builds on the first, not the scan.
            shape_one=[192,108,222,152]; shape_two=[222,108,248,152]
            with patch('manga_hd_transfer.lama_manga_runtime.status',return_value=SimpleNamespace(ready=False)):
                # Test two non-overlapping flat gestures with isolated marks.
                canvas=np.full_like(source,185);canvas[120:138,200:208]=15;canvas[120:138,235:243]=15
                service.save_png(src,canvas);data['source_sha256']=service.sha(src)
                state=detected.start_manual(src,data,root)
                out1=preview.repair(state,detected.FREE_KEY,shape_one,'quick_heal')
                out2=preview.repair(out1,detected.FREE_KEY,shape_two,'quick_heal')
            self.assertEqual(out1['prepared']['fixes'][0]['brush_quality']['backend'],'verified-flat')
            self.assertEqual(len(out2['prepared']['fixes']),2)
            self.assertEqual(int(out2['prepared']['cleaned'].min()),185)
            np.testing.assert_array_equal(read(src),canvas)
            reopened=detected.load(src,data,root,free_only=True)
            self.assertIsNotNone(reopened)
            np.testing.assert_array_equal(reopened['prepared']['cleaned'],out2['prepared']['cleaned'])
            undone=preview.undo(out2)
            np.testing.assert_array_equal(undone['prepared']['cleaned'],out1['prepared']['cleaned'])


if __name__=='__main__':
    unittest.main()
