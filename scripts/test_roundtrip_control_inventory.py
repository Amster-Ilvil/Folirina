"""Inventory every first-level roundtrip control and menu's signal wiring."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import csv
import unittest
from PySide6.QtWidgets import QApplication,QAbstractButton,QComboBox,QSpinBox,QSlider,QLineEdit,QPushButton
from PySide6.QtGui import QAction
from PySide6.QtCore import SIGNAL
from manga_hd_transfer.gui_qt import StudioWindow

class ControlInventoryTest(unittest.TestCase):
    def test_control_inventory(self):
        app=QApplication.instance() or QApplication([])
        win=StudioWindow();win.show();win.show_page_key('roundtrip');app.processEvents()
        page=win.loaded_page('roundtrip')
        rows=[];seen=set()
        def collect(name,obj):
            if id(obj) in seen:return
            if not isinstance(obj,(QAbstractButton,QAction,QComboBox,QSpinBox,QSlider,QLineEdit)):return
            if isinstance(obj,QAction) and obj.isSeparator():return
            seen.add(id(obj))
            title=obj.text() if isinstance(obj,(QAbstractButton,QAction)) else (obj.accessibleName() or name)
            signals=('clicked(bool)','toggled(bool)','triggered(bool)','activated(int)','currentIndexChanged(int)',
                     'valueChanged(int)','textChanged(QString)','editingFinished()','pageRequested(int)')
            connected=[s for s in signals if obj.receivers(SIGNAL(s))]
            menu=obj.menu() if isinstance(obj,QPushButton) else None
            if menu:
                self.assertTrue(any(not a.isSeparator() for a in menu.actions()),name)
                connected.append('menu')
                for i,action in enumerate(menu.actions()):collect(name+f'.menu[{i}]',action)
            elif name.startswith('view_buttons['):
                self.assertGreater(page.view_group.receivers(SIGNAL('idClicked(int)')),0)
                connected.append('view_group.idClicked')
            self.assertTrue(connected,f'unwired {name}: {title}')
            rows.append([name,type(obj).__name__,title.replace('\n',''),';'.join(connected),str(obj.isEnabled())])
        try:
            for k,v in vars(page).items():
                collect(k,v)
                if isinstance(v,dict):
                    for key,value in v.items():collect(f'{k}[{key}]',value)
                elif isinstance(v,(tuple,list)):
                    for i,value in enumerate(v):collect(f'{k}[{i}]',value)
            for k,v in vars(page.queue_filter).items():collect('queue_filter.'+k,v)
            print('CONTROL_INVENTORY_COUNT',len(rows),flush=True)
            self.assertGreaterEqual(len(rows),100)
            output=os.environ.get('FOLIRINA_CONTROL_INVENTORY')
            if output:
                with open(output,'w',encoding='utf-8-sig',newline='') as f:
                    writer=csv.writer(f);writer.writerow(['控制项','类型','标签','信号连接','空工作区可用']);writer.writerows(sorted(rows))
        finally:
            win.close();app.processEvents()

if __name__=='__main__':unittest.main()
