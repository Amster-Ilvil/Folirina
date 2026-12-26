import os,time,statistics,tempfile
os.environ['QT_QPA_PLATFORM']='offscreen'
from pathlib import Path
from PySide6.QtWidgets import QApplication
from manga_hd_transfer.gui_qt import StudioWindow
from manga_hd_transfer import roundtrip_workspace as ws
app=QApplication([])
with tempfile.TemporaryDirectory() as tmp:
    os.environ['XDG_CONFIG_HOME']=tmp
    win=StudioWindow();win.show();win.show_page_key('roundtrip');app.processEvents();p=win.loaded_page('roundtrip')
    root=ws.create(Path(tmp)/'workspaces','perf');p.dest=root
    images=ws.artifact_directory(root,'09_白底翻译图');notes=ws.artifact_directory(root,'09_白底翻译图',records=True)
    images.mkdir(parents=True,exist_ok=True);notes.mkdir(parents=True,exist_ok=True)
    for n in (100,300,1000):
        p.pages={}
        for i in range(n):
            stem=f'{i:04}'
            p.pages[stem]={'source':root/'00_原图'/f'{stem}.png','export':True,'meta':{'width':100}}
            if i%3==0:(images/f'{stem}.png').touch()
            if i%3==1:(notes/f'{stem}-翻译说明.txt').touch()
        times=[];times2=[]
        for _ in range(7):
            start=time.perf_counter();result=p._pending_guide_rows();times.append((time.perf_counter()-start)*1000)
            assert len(result)==n//3, (len(result),n)
            start=time.perf_counter();p.configure_buttons();times2.append((time.perf_counter()-start)*1000)
        print(n,'guide_ms',round(statistics.median(times),3),'all_controls_ms',round(statistics.median(times2),3),flush=True)
    p.pages={};win.close();app.processEvents()
