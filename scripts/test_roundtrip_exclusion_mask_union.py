"""Union source and donor selection masks without allocating a page per box."""
import unittest
import numpy as np
from manga_hd_transfer.roundtrip_composite import mask_for
from manga_hd_transfer.roundtrip_exclusion_restore import masks

class ExclusionMaskUnionTest(unittest.TestCase):
    def test_exact_union_with_overlap_polygon_and_clipped_box(self):
        shape=(90,130,3)
        regions=[
            dict(id='outer',bbox_xyxy=[-10,1,120,80]),
            dict(id='active',shape=[[4,10],[65,-5],[90,60],[13,65]]),
            dict(id='outside',bbox_xyxy=[-40,-30,-2,-1]),
            dict(id='donor',bbox_xyxy=[110,65,150,105],donor_only=True),
            dict(id='focus',bbox_xyxy=[0,0,130,90],focus_review=True),
            dict(id='hidden',bbox_xyxy=[0,0,130,90]),
            dict(id='second',bbox_xyxy=[80,44,100,50]),
        ]
        edits=[
            dict(id='outer',direct_excluded=True,restore_excluded_original=True,
                 donor=[[0,5],[120,8],[115,85],[5,82]]),
            dict(id='active',donor=[10,10,40,40]),
            dict(id='outside',direct_excluded=True,restore_excluded_original=True),
            dict(id='donor',direct_excluded=True,restore_excluded_original=True),
            dict(id='focus',direct_excluded=True,restore_excluded_original=True),
            dict(id='hidden',direct_excluded=True,restore_excluded_original=False),
            dict(id='second',direct_excluded=True,restore_excluded_original=True),
        ]
        src,donor,ids=masks(shape,regions,edits)
        exsrc=(mask_for(shape,regions[0]['bbox_xyxy'])>0)|(mask_for(shape,regions[-1]['bbox_xyxy'])>0)
        exdon=(mask_for(shape,edits[0]['donor'])>0)|(mask_for(shape,regions[3]['bbox_xyxy'])>0)|(mask_for(shape,regions[-1]['bbox_xyxy'])>0)
        exsrc &= mask_for(shape,regions[1]['shape'])==0
        exdon &= mask_for(shape,edits[1]['donor'])==0
        np.testing.assert_array_equal(src,exsrc)
        np.testing.assert_array_equal(donor,exdon)
        self.assertEqual(ids,['outer','outside','donor','second'])
        self.assertEqual(src.dtype,np.bool_)
        self.assertEqual(donor.dtype,np.bool_)

if __name__=='__main__':unittest.main()
