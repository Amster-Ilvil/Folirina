"""Project rename: actual buttons, portable paths, restart, and rollback."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from PIL import Image
import numpy as np
from PySide6.QtCore import Qt,QSettings
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication,QInputDialog,QMessageBox
from manga_hd_transfer.gui_qt import StudioWindow
from manga_hd_transfer import roundtrip_workspace as ws,roundtrip_service as service
from manga_hd_transfer.project_workspace import ProjectWorkspaceManager,SESSION_FILE,PROJECT_FILE
from manga_hd_transfer.studio_state import TEXT_LAYER_REPLACE
from manga_hd_transfer.models import PagePair
from manga_hd_transfer.io_utils import save_json,load_json
from manga_hd_transfer import workspace_rename as rename
from manga_hd_transfer.workspace import resolve_page_workspace
import test_roundtrip_batch_direct as batch

class RenameTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QApplication.instance() or QApplication([])

    def window(self,root):
        win=StudioWindow();win.project_workspace_manager.workspace_root=root
        win.resize(1400,960);win.show();self.app.processEvents()
        return win

    def idle(self,win):
        pane=win.loaded_page('roundtrip')
        end=time.monotonic()+30
        while pane and pane._task is not None and time.monotonic()<end:
            self.app.processEvents();time.sleep(.01)
        self.assertTrue(not pane or pane._task is None)
        self.app.processEvents()

    def select(self,win,path,extract,open=False):
        win.show_page_key('workspace')
        panel=win.workspace
        panel.set_kind(1 if extract else 0);panel.refresh();self.app.processEvents()
        widget=panel.rt_list if extract else panel.project_list
        item=next(widget.item(i) for i in range(widget.count())
                  if widget.item(i).data(Qt.ItemDataRole.UserRole)==str(path))
        widget.scrollToItem(item)
        pos=widget.visualItemRect(item).center()
        QTest.mouseClick(widget.viewport(),Qt.MouseButton.LeftButton,pos=pos)
        if open:QTest.mouseDClick(widget.viewport(),Qt.MouseButton.LeftButton,pos=pos)
        self.idle(win)
        return panel

    def rename_button(self,win,path,name,extract):
        panel=self.select(win,path,extract)
        btn=panel.rt_rename_btn if extract else panel.rename_btn
        self.assertTrue(btn.isVisible() and btn.isEnabled())
        with patch.object(QInputDialog,'getText',return_value=(name,True)),patch.object(QMessageBox,'warning') as warning:
            QTest.mouseClick(btn,Qt.MouseButton.LeftButton);self.idle(win)
            warning.assert_not_called()
        new=path.with_name(name)
        self.assertTrue(new.is_dir())
        self.assertFalse(path.exists())
        widget=panel.rt_list if extract else panel.project_list
        self.assertEqual(widget.currentItem().data(Qt.ItemDataRole.UserRole),str(new))
        return new

    def make_paired(self,m,name,external):
        info=m.create_project(name);root=Path(info.path)
        pairs=[]
        for i in range(3):
            source=m.source_dir/f'{i:03}.png';target=m.target_dir/f'{i:03}.png'
            Image.new('RGB',(90,120),(60,70,i*50)).save(source)
            Image.new('RGB',(90,120),(60,i*50,70)).save(target)
            pairs.append(PagePair(source_path=str(source),target_path=str(target),source_index=i,target_index=i,confidence=1.,score=1.))
        m.save_session(source_dir=str(m.source_dir),target_dir=str(m.target_dir),pairs=pairs,selected_index=1,book_pairing_ready=True)
        p=root/'output'/'pages'/'001';p.mkdir()
        Image.new('RGB',(90,120),(45,124,211)).save(p/'final.png')
        save_json(p/'project.json',{'pair':{'source_path':pairs[1].source_path,'target_path':pairs[1].target_path},
                      'artifacts':{'final':str(p/'final.png')},'meta':{'external_model':str(external)}})
        # Legacy session explicitly points at files inside the project.
        raw=load_json(root/SESSION_FILE)
        raw['pairs'][1]['source_path']={'external':pairs[1].source_path}
        save_json(root/SESSION_FILE,raw)
        return root,info.project_id

    def test_gui_rename_replace_and_roundtrip_active_parked_and_restart(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,{'XDG_CONFIG_HOME':tmp,'XDG_CACHE_HOME':tmp}):
            root=Path(tmp)/'workspaces';root.mkdir()
            external=Path(tmp)/'outside.png';Image.new('RGB',(10,10),(1,2,3)).save(external)
            m=ProjectWorkspaceManager(root)
            cn,ident=self.make_paired(m,'CN old',external)
            other,_=self.make_paired(m,'CN other',external)
            rt=ws.create(root,'RT old')
            for name,tint in [('001',60),('002',90)]:
                batch.BatchDirectTest._fixture(rt,Path(tmp),name,tint)
            ws.write_queue(rt,sorted((rt/'00_原图').iterdir()))
            remote=ws.create(root,'RT other')
            im=remote/'00_原图'/'001.png';Image.new('RGB',(90,120),(255,255,255)).save(im);ws.write_queue(remote,[im])
            win=self.window(root)
            try:
                self.select(win,cn,False,open=True)
                win.set_selected_page(1)
                out=cn/'output'/'pages'/'001'/'final.png'
                old_hash=service.sha(out)
                cn2=self.rename_button(win,cn,'中日 新名',False)
                self.assertEqual(win.project_workspace_manager.active_project,cn2)
                self.assertEqual(win.state.selected_index,1)
                self.assertTrue(Path(win.current_pair().source_path).is_relative_to(cn2))
                self.assertEqual(win.project_workspace_manager.project_context()['project_id'],ident)
                saved=load_json(cn2/'output'/'pages'/'001'/'project.json')
                self.assertEqual(saved['pair']['target_path'],str(cn2/'inputs'/'target'/'001.png'))
                self.assertEqual(saved['meta']['external_model'],str(external))
                self.assertEqual(service.sha(cn2/'output'/'pages'/'001'/'final.png'),old_hash)
                page=resolve_page_workspace(win.state.output_dir,win.current_pair())
                self.assertTrue(page.result_path)
                self.assertTrue(Path(page.result_path).is_relative_to(cn2))
                panel=self.select(win,cn2,False)
                with patch.object(QInputDialog,'getText',return_value=(other.name,True)),patch.object(QMessageBox,'warning') as warning:
                    QTest.mouseClick(panel.rename_btn,Qt.MouseButton.LeftButton);self.idle(win)
                    warning.assert_called_once()
                self.assertEqual(win.project_workspace_manager.active_project,cn2)
                self.assertTrue(cn2.exists() and other.exists())
                other2=self.rename_button(win,other,'CN other renamed',False)
                self.assertEqual(win.project_workspace_manager.active_project,cn2)
                self.select(win,other2,False,open=True)
                self.assertEqual(win.project_workspace_manager.active_project,other2)
                self.select(win,cn2,False,open=True)
                self.assertEqual(win.state.selected_index,1)
                self.select(win,rt,True,open=True)
                pane=win.loaded_page('roundtrip');pane.book.setCurrentRow(1)
                QTest.mouseClick(pane.batch_direct_finish_btn,Qt.MouseButton.LeftButton);self.idle(win)
                # Legacy review used an absolute internal return path; rename
                # must rebase it while preserving all result hashes.
                current=pane.current();result=Path(current['direct_output'])
                old_result_hash=service.sha(result)
                unchanged={p.relative_to(rt):service.sha(p) for p in rt.rglob('*')
                           if p.is_file() and p.suffix.casefold() in ('.png','.jpeg','.jpg','.npz')}
                rfile=service.workspace_path(rt,Path('复核记录')/'002.json')
                record=load_json(rfile);record['return_path']=str(rt/record.pop('return_rel'))
                save_json(rfile,record)
                rt2=self.rename_button(win,rt,'提取回贴 新名',True)
                self.assertEqual(pane.dest,rt2)
                self.assertEqual(pane.current()['source'].name,'002.png')
                new_result=Path(pane.current()['direct_output'])
                self.assertEqual(service.sha(new_result),old_result_hash)
                self.assertTrue(new_result.is_relative_to(rt2))
                self.assertTrue(all(service.sha(rt2/rel)==digest for rel,digest in unchanged.items()))
                record=load_json(service.workspace_path(rt2,Path('复核记录')/'002.json'))
                self.assertTrue(Path(record['return_path']).is_relative_to(rt2))
                # Force normal processing after rename rather than only opening
                # an already generated preview.
                QTest.mouseClick(pane.batch_direct_finish_btn,Qt.MouseButton.LeftButton);self.idle(win)
                self.assertFalse(pane._last_direct_batch_report['failed'])
                self.assertEqual(service.sha(pane.current()['direct_output']),old_result_hash)
                self.assertFalse(rt.exists())
                # Park extraction while using the paired text review. Rename
                # parked project without switching or losing its saved page.
                win.show_page_key('roundtrip')
                pane.open_project_pairs(win.state.pairs,cn2/'output'/TEXT_LAYER_REPLACE,focus_target=win.current_pair().target_path)
                rt3=self.rename_button(win,rt2,'RT parked renamed',True)
                self.assertEqual(pane._standalone[0],rt3)
                self.assertIsNotNone(pane._project_context)
                self.select(win,rt3,True,open=True)
                self.assertEqual(pane.dest,rt3)
                self.assertEqual(pane.current()['source'].name,'002.png')
                self.assertEqual(service.sha(pane.current()['direct_output']),old_result_hash)
                remote2=self.rename_button(win,remote,'RT other renamed',True)
                self.assertEqual(pane.dest,rt3)
                self.select(win,remote2,True,open=True)
                self.assertEqual(pane.dest,remote2)
                self.select(win,rt3,True,open=True)
                self.assertEqual(pane.current()['source'].name,'002.png')
                self.assertNotIn(str(rt),QSettings('Folirina','TextRoundtrip').value('recent_workspaces',[],type=list))
            finally:
                win.close();self.app.processEvents()
            win=self.window(root)
            try:
                self.select(win,cn2,False,open=True)
                self.assertEqual(win.state.selected_index,1)
                self.assertEqual(win.project_workspace_manager.project_context()['project_id'],ident)
                self.select(win,rt3,True,open=True)
                pane=win.loaded_page('roundtrip')
                self.assertEqual(pane.current()['source'].name,'002.png')
                self.assertEqual(service.sha(pane.current()['direct_output']),old_result_hash)
            finally:win.close();self.app.processEvents()

    def test_conflict_invalid_case_only_and_transaction_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);a=ws.create(root,'Alpha');b=ws.create(root,'Beta')
            marker=(a/ws.MARKER).read_bytes()
            for name in ('Beta','beta','../bad','..','a/b','CON','提取与回贴'):
                with self.assertRaises(ValueError):ws.rename_project(root,a,name)
                self.assertEqual((a/ws.MARKER).read_bytes(),marker)
                self.assertTrue(b.is_dir())
            renamed=ws.rename_project(root,a,'ALPHA')
            self.assertEqual(renamed.name,'ALPHA')
            self.assertEqual(ws.require_manifest(renamed)['name'],'ALPHA')
            original=(renamed/ws.MARKER).read_bytes()
            real_replace=os.replace
            def fail(src,dst):
                if '/new/' in str(src) and '/project/' in str(dst):
                    raise OSError('injected metadata write failure')
                return real_replace(src,dst)
            with patch.object(rename.os,'replace',side_effect=fail):
                with self.assertRaises(OSError):ws.rename_project(root,renamed,'failed')
            self.assertTrue(renamed.is_dir())
            self.assertEqual((renamed/ws.MARKER).read_bytes(),original)
            self.assertFalse((renamed.parent/'failed').exists())

if __name__=='__main__':unittest.main()
