"""Regression against standalone import QPushButtons in the real Studio navigation."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QPushButton

from manga_hd_transfer.gui_qt import StudioWindow
from manga_hd_transfer.studio_roundtrip_page import RoundtripPage


class RoundtripNativeWindows(unittest.TestCase):
    def test_route_switch_import_and_mode_change_keep_native_windows_owned(self):
        app=QApplication.instance() or QApplication([])

        def visible_native():
            return {w for w in app.topLevelWidgets()
                    if w.isVisible() and not w.testAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)}

        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); folder=root/'chapter';folder.mkdir()
            first=root/'page-one.png'
            Image.new('RGB',(70,100),'white').save(first)
            Image.new('RGB',(70,100),'black').save(folder/'page-two.png')
            baseline=visible_native()
            with patch.object(RoundtripPage,'_workspace_root',lambda _:root/'projects'):
                main=StudioWindow()
                try:
                    main.resize(990,655);main.show();QTest.qWait(20)
                    for key in ('workspace','roundtrip','workspace','roundtrip','workspace','roundtrip'):
                        main.show_page_key(key);QTest.qWait(25)
                        self.assertEqual(visible_native()-baseline,{main})
                    page=main.loaded_page('roundtrip')
                    self.assertEqual([a.text() for a in page.upload_btn.menu().actions()],['导入图片','导入文件夹'])
                    self.assertFalse([k for k,v in vars(page).items() if isinstance(v,QPushButton) and v.isWindow()])
                    with patch.object(QFileDialog,'getOpenFileName',return_value=(str(first),'')) as choose:
                        page.add_action.trigger()
                        choose.assert_called_once()
                        self.assertIs(choose.call_args.args[0],page)
                    with patch.object(QFileDialog,'getExistingDirectory',return_value=str(folder)) as choose:
                        page.folder_action.trigger()
                        choose.assert_called_once()
                        self.assertIs(choose.call_args.args[0],page)
                    self.assertEqual(set(page.pages),{'page-one','page-two'})
                    self.assertEqual(visible_native()-baseline,{main})
                    self.assertTrue(callable(page.open_project_pairs))
                    self.assertTrue(callable(getattr(main, 'open_text_layer_replace', None)))
                    from manga_hd_transfer.modes.registry import SUPPORTED_MODES
                    self.assertNotIn('mtu_replace',SUPPORTED_MODES)
                    self.assertIs(page.single_flow.itemAtPosition(0,1).widget(),page.detect_btn)
                    main.show_page_key('workspace');QTest.qWait(20)
                    self.assertEqual(visible_native()-baseline,{main})
                finally:
                    main.close();app.processEvents()
        self.assertEqual(visible_native(),baseline)
