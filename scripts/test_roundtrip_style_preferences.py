"""Style migrations must not erase a user's explicit transparency choice."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from manga_hd_transfer.roundtrip_style_preferences import LETTERING_STYLE_REVISION, resolved_fill_mode
from manga_hd_transfer.roundtrip_clean_preview import stale_full_sheet


class StylePreferencesTest(unittest.TestCase):
    def test_legacy_outline_preset_inherits_fill_but_explicit_hollow_stays(self):
        old={"ink_fill":"hollow","ink_face":"original","ink_palette":{"sides":"both"},
             "white_outline_px":3}
        self.assertEqual(resolved_fill_mode(old),"auto")
        self.assertEqual(resolved_fill_mode(dict(old,ink_hollow_lock=True)),"hollow")
        self.assertEqual(resolved_fill_mode(dict(old,white_outline_px=0)),"auto")
        self.assertEqual(resolved_fill_mode(dict(old,ink_palette={"face":"#000000"})),"hollow")
        self.assertEqual(resolved_fill_mode(dict(old,ink_fill="white")),"white")

    def test_stale_style_receipt_does_not_require_a_new_glyph_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"receipt.json"
            with patch("manga_hd_transfer.roundtrip_clean_preview.service.workspace_sidecar",
                       return_value=path):
                old={"full_sheet_lettering":True,"lettering_ownership":3}
                path.write_text(json.dumps(old))
                self.assertTrue(stale_full_sheet(tmp,Path(tmp)/"result.png"))
                path.write_text(json.dumps(dict(old,lettering_style_revision=LETTERING_STYLE_REVISION)))
                self.assertFalse(stale_full_sheet(tmp,Path(tmp)/"result.png"))
