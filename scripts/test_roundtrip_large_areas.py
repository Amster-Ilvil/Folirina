"""Regression for large user scopes, full mask ownership and bounded LaMa."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import importlib.util
import numpy as np
import cv2 as cv

from manga_hd_transfer import roundtrip_clean_preview as preview
from manga_hd_transfer import roundtrip_detect_clean as detect
from manga_hd_transfer import roundtrip_service as service
from manga_hd_transfer.roundtrip_geometry import brush_shape, bounds
from manga_hd_transfer.roundtrip_repair_scope import manual_guard, gesture_mask
from manga_hd_transfer.roundtrip_lama import plan
from manga_hd_transfer.roundtrip_ink_export import extract_page

class LargeAreas(unittest.TestCase):
    def test_large_actual_export_and_lama_plan(self):
        h,w=1100,900
        old=np.full((h,w,3),255,np.uint8); translated=old.copy()
        box=[80,80,820,1010]
        for y in range(130,950,95):
            for x in (180,380,580):
                cv.putText(old,'A',(x,y),cv.FONT_HERSHEY_SIMPLEX,1.4,(16,16,16),3)
                cv.putText(translated,'B',(x+30,y),cv.FONT_HERSHEY_SIMPLEX,1.4,(16,16,16),3)
        scope=np.zeros((h,w),bool);scope[80:1010,80:820]=True
        p=plan(old,translated,scope,scope,{'clear':box,'color':[24,24,24],'ink_style':'plain'})
        self.assertGreater(p.clean.sum(),1000)
        self.assertGreater((p.opacity>.4).sum(),1000)
        self.assertLess(p.clean.sum(),scope.sum()*.1)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); src=root/'s.png'; ret=root/'r.png'
            service.save_png(src,old); service.save_png(ret,translated)
            reg=dict(path=ret,return_sha256=service.sha(ret),aligned_sha256=service.sha(ret),metrics={'origin':'imported_project'})
            meta=dict(source_sha256=service.sha(src),width=w,height=h,regions=[dict(id='a',label='text',bbox_xyxy=box)])
            result=extract_page(src,ret,reg,meta,[dict(id='a',label='text',clear=box,donor=box,kind='flat_lettering',ink_style='plain')],root)
            self.assertEqual(result['ink_stats']['extracted'],1)
            self.assertEqual(result['ink_report']['a']['status'],'extracted')
            self.assertGreater(result['ink_report']['a']['ink_pixels'],1000)
        from manga_hd_transfer.roundtrip_white_layer import prepare_white_layer, render_white_layer
        from manga_hd_transfer.roundtrip_direct_white import masks_and_matte, render
        plate=np.full_like(old,255)
        r=dict(id='a',label='text',origin='manual',bbox_xyxy=box,shape=box,
               gemini_context_bbox_xyxy=box,export_kind='tight_text',export_margin=4)
        row=dict(id='a',origin='manual',kind='layered_ink',approved=True,
                 clear=box,donor=box,ink_fill='hollow',white_outline_px=0)
        prepared=prepare_white_layer(old,translated,np.ones((h,w),bool),[r],[row],{},automatic=True,imported=plate)
        self.assertEqual(len(prepared['plans']),1)
        result,*_=render_white_layer(old,translated,prepared)
        self.assertGreater(np.count_nonzero(result.min(2)<225),1000)
        np.testing.assert_array_equal(result[~scope],plate[~scope])
        direct=masks_and_matte(old,translated,np.ones((h,w),bool),[r],[row],existing_plate=plate)
        final,*_=render(old,direct)
        self.assertGreater(np.count_nonzero(final.min(2)<225),1000)
        np.testing.assert_array_equal(final[~scope],plate[~scope])

    def test_large_free_brush_undo_reload(self):
        h,w=1100,1300
        original=np.full((h,w,3),180,np.uint8)
        source=original.copy();source[400:480,140:1160]=20
        shape=brush_shape([(100,420),(1200,420),(1200,520)],160,w,h)
        _,window,local=detect.free_selection(shape,w,h)
        self.assertGreater(local.sum(),140000)
        gesture=np.zeros((h,w),bool);gesture[window]=local
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);src=root/'src.png';service.save_png(src,source)
            data={'source_sha256':service.sha(src),'width':w,'height':h,'regions':[]}
            state=detect.start_manual(src,data,root)
            def fake(current,mask,**kwargs):
                out=current.copy();out[mask]=180
                return out,{'real_inference':True}
            with patch('manga_hd_transfer.roundtrip_white_layer.run_lama',side_effect=fake):
                result=preview.repair(state,detect.FREE_KEY,shape,'lama')
            self.assertEqual(result['prepared']['fixes'][0]['pixels'],int(gesture.sum()))
            np.testing.assert_array_equal(result['prepared']['cleaned'][~gesture],source[~gesture])
            reopened=detect.load(src,data,root,free_only=True)
            self.assertIsNotNone(reopened)
            np.testing.assert_array_equal(reopened['prepared']['cleaned'],result['prepared']['cleaned'])
            np.testing.assert_array_equal(preview.undo(result)['prepared']['cleaned'],source)
    def test_large_guard_and_neighbor_exclusion(self):
        h,w=1100,1200
        r=dict(id='a',label='text',bbox_xyxy=[100,100,1000,900],
               gemini_context_bbox_xyxy=[60,60,1040,940])
        peer=dict(id='b',label='text',bbox_xyxy=[700,500,850,700])
        crop,guard=manual_guard(r,[r,peer],w,h)
        result=gesture_mask([120,120,980,850],crop,guard,w,h)
        self.assertGreater(result.sum(),240000)
        self.assertFalse(result[500-crop[0].start:700-crop[0].start,700-crop[1].start:850-crop[1].start].any())
    def test_native_and_bounded_model_windows(self):
        spec=importlib.util.spec_from_file_location('lama_runner_test',Path(__file__).with_name('lama_manga_runner.py'))
        runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
        h,w=980,1400
        rgb=np.full((h,w,3),120,np.uint8)
        mask=np.zeros((h,w),bool);mask[300:550,80:1320]=True
        def fake(model,im,m,device,**kw):
            self.assertTrue(runner._fits_native_window((0,0,im.shape[1],im.shape[0])))
            self.assertTrue(m.any() and not m.all())
            return np.full_like(im,220)
        with patch.object(runner,'_infer_window',side_effect=fake):
            result,scaled=runner._infer_bounded_window(None,rgb,mask,None)
            self.assertTrue(scaled)
            np.testing.assert_array_equal(result[~mask],rgb[~mask])
            self.assertTrue(np.all(result[mask]==220))
            with self.assertRaises(ValueError):
                runner._infer_bounded_window(None,rgb,np.ones_like(mask),None)
            _,scaled=runner._infer_bounded_window(None,rgb[:400,:400],mask[:400,:400],None)
            self.assertFalse(scaled)

if __name__=='__main__':unittest.main()
