"""Single-page static topology reuse never caches selection or user styling."""
import copy
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from manga_hd_transfer import roundtrip_full_sheet as sheet
from manga_hd_transfer.roundtrip_exclusion_restore import masks


class ExclusionCacheTest(unittest.TestCase):
    def assert_tree_equal(self, a, b):
        if isinstance(a, np.ndarray):
            np.testing.assert_array_equal(a, b)
        elif isinstance(a, dict):
            self.assertEqual(a.keys(), b.keys())
            for k in a:
                self.assert_tree_equal(a[k], b[k])
        elif isinstance(a, (tuple, list)):
            self.assertEqual(type(a), type(b))
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b):
                self.assert_tree_equal(x, y)
        else:
            self.assertEqual(a,b)

    def test_selection_style_and_inputs_are_independent(self):
        base=np.full((180,320,3), 136, np.uint8)
        base[75:118,18:130,0]=190
        source=base.copy()
        source[28:48,22:47]=0
        source[35:72,95:125]=32
        donor=Image.new('RGB',(320,180),'white')
        d=ImageDraw.Draw(donor)
        d.rectangle((28,29,48,65),outline='black',width=4)
        d.line((52,29,52,67),fill='black',width=5)
        d.rectangle((96,36,122,71),outline='black',width=5)
        d.line((150,49,173,92),fill='black',width=7)
        donor=np.asarray(donor)
        regions=[
            dict(id='left',shape=[15,15,82,85],bbox_xyxy=[15,15,82,85],export_kind='tight_sfx'),
            dict(id='right',shape=[[75,20],[145,20],[145,85],[75,85]],bbox_xyxy=[75,20,145,86],export_kind='tight_sfx')]
        left_off={'id':'left','direct_excluded':True,'restore_excluded_original':True}
        right_style={'id':'right','ink_palette':{'face':'#00AA55'},'white_outline_px':4}
        cases=[
            (base,source,donor,regions,[]),
            (base,source,donor,regions,[left_off]),
            (base,source,donor,regions,[left_off,right_style]),
            (base,source,donor,regions,[right_style]),
            (base,source,donor,regions,[]),
            # Source, donor and detector geometry changes must break the
            # cache even if shape and page dimensions are identical.
            (base,np.where(source==0,17,source).astype(np.uint8),donor,regions,[]),
            (base,source,np.roll(donor,3,axis=1),regions,[]),
            (base,source,donor,[dict(regions[0],shape=[17,17,84,87]),regions[1]],[]),
            # Imported clean plate affects pixels, not static topology.
            (np.full_like(base,225),source,donor,regions,[left_off]),
        ]
        with patch.object(sheet,'_TOPOLOGY_CACHE',None),patch.object(sheet,'white_matte',wraps=sheet.white_matte) as matte:
            for index,(clean,src,dn,rg,ed) in enumerate(cases):
                before=matte.call_count
                result=sheet.prepare(clean,dn,rg,copy.deepcopy(ed),source=src)
                self.assertEqual(matte.call_count-before, int(index not in (1,2,3,4)))
                with patch.object(sheet,'_TOPOLOGY_CACHE',None):
                    fresh=sheet.prepare(clean,dn,rg,copy.deepcopy(ed),source=src)
                self.assert_tree_equal(result,fresh)
                sm,_,keys=masks(clean.shape,rg,ed)
                if keys:
                    np.testing.assert_array_equal(result['cleaned'][sm],src[sm])
                    np.testing.assert_array_equal(result['cleaned'][~sm],clean[~sm])
                else:
                    np.testing.assert_array_equal(result['cleaned'],clean)
                # Retained snapshot arrays must not alias output or input.
                cached=sheet._TOPOLOGY_CACHE
                if cached is not None:
                    for arr in cached[1]:
                        if isinstance(arr,np.ndarray):
                            self.assertFalse(np.shares_memory(arr,result['direct_alpha']))
                            self.assertFalse(np.shares_memory(arr,src))
                            self.assertFalse(np.shares_memory(arr,dn))
    def test_numpy_geometry_and_uncacheable_extension(self):
        image=np.full((48,80,3),255,np.uint8)
        image[8:26,12:19]=0
        shape=np.array([7,5,30,31],dtype=np.int64)
        regions=[dict(id='one',shape=list(shape),bbox_xyxy=list(shape),
                      export_kind='tight_sfx',extension=np.bool_(True))]
        with patch.object(sheet,'_TOPOLOGY_CACHE',None),patch.object(sheet,'white_matte',wraps=sheet.white_matte) as matte:
            self.assertIsNotNone(sheet._topology_key(image,image,regions))
            first=sheet._sheet_topology(image,image,regions)
            second=sheet._sheet_topology(image,image,regions)
            self.assertEqual(matte.call_count,1)
            self.assert_tree_equal(first,second)
            other=[dict(regions[0],extension=object())]
            self.assertIsNone(sheet._topology_key(image,image,other))
            sheet._sheet_topology(image,image,other)
            self.assertIsNone(sheet._TOPOLOGY_CACHE)
            self.assertEqual(matte.call_count,2)

    def test_hard_limit(self):
        src=np.full((32,32,3),255,np.uint8)
        with patch.object(sheet,'_TOPOLOGY_CACHE',None),patch.object(sheet,'_TOPOLOGY_MAX_BYTES',1):
            sheet._sheet_topology(src,src,[])
            self.assertIsNone(sheet._TOPOLOGY_CACHE)


if __name__=='__main__':unittest.main()
