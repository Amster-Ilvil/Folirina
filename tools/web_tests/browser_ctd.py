"""Opt-in Chromium integration: import an exact CTD model, run batch, and repeat offline.
Requires Pillow, Playwright, Chromium and NotoSansCJK-Regular.ttc (or set FOLIRINA_CJK_FONT).
Usage: python tools/web_tests/browser_ctd.py /path/to/comic-text-detector.onnx
Uses locally generated artwork only. CHROME_PATH can override Playwright's Chromium.
"""
import functools
import http.server
import io
import json
import os
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

ROOT=Path(__file__).resolve().parents[2]

def project(pages,out):
 s,t,p=[],[],[]
 with zipfile.ZipFile(out,'w',zipfile.ZIP_STORED) as z:
  for i,(n,a,b,m,h,d,skip) in enumerate(pages):
   for role,side,entry in [('source',s,a),('target',t,b)]:
    if entry is None:continue
    ext,data=entry; path=f'{role}/{i:03d}{ext}';z.writestr(path,data);side.append(dict(name=f'{n}{ext}',path=path))
   p.append(dict(tgt=i,src=len(s)-1 if a is not None else None,skip=skip,dx=0,dy=0,scale=1,affine=m,homography=h,alignDiagnostics=d,edits=[],score=None))
  z.writestr('project.json',json.dumps(dict(format='folirina-web-lite',version=1,sources=s,targets=t,pairs=p,index=0),ensure_ascii=False))
 with zipfile.ZipFile(out) as z:assert z.testzip() is None
def synthetic(out):
 fontfile=os.environ.get('FOLIRINA_CJK_FONT','/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
 font=ImageFont.truetype(fontfile,33,index=2)
 def page(lines,paper=255):
  im=Image.new('RGB',(720,1000),(paper,)*3)
  d=ImageDraw.Draw(im);d.rectangle((28,28,691,455),outline=(30,30,30),width=4);d.rectangle((28,485,691,968),outline=(30,30,30),width=4)
  d.ellipse((75,56,645,342),fill=(paper,)*3,outline=(34,34,34),width=5)
  d.ellipse((126,522,594,867),fill=(paper,)*3,outline=(34,34,34),width=5)
  for (a,b),l in zip(((360,178),(360,640)),lines):
   if l:
    cols=[l[i:i+5] for i in range(0,len(l),5)]
    for ci,col in enumerate(cols):
     for j,ch in enumerate(col):d.text((a+40*(len(cols)-1)/2-ci*42,b+(j-2)*39),ch,fill=(18,18,18),font=font,anchor='mm')
  d.polygon(((33,400),(217,360),(381,432),(623,414)),fill=(50,50,50))
  d.line(((47,915),(229,881),(452,934),(669,899)),fill=(12,12,12),width=3)
  f=io.BytesIO();im.save(f,format='PNG');return '.png',f.getvalue()
 jp=page(('また明日会いましょう','空がとてもきれいですね')); zh=page(('我们明天再见！','今天的天空真漂亮。')); jp2=page(('本当にありがとう','ゆっくり休んでください')); zh2=page(('真的非常感谢。','请慢慢休息吧。'))
 dark1=page(('ほんとうですか','もう帰ります'),paper=150);dark2=page(('这是真的吗？','我要回去了。'),paper=150)
 base=[1,0,0,1,0,0];q={'inliers':150,'medianError':.2,'coverage':.64}
 project([('safe1',zh,jp,base,None,q,False),('safe2',zh2,jp2,base,None,q,False),('dark',dark2,dark1,base,None,q,False),('unregistered',zh,jp,None,None,None,False),('same',jp,jp,base,None,q,False)],out)


def main(root,model):
 f=res=root
 synthetic(f/'synthetic_sample.zip')
 class Server(http.server.SimpleHTTPRequestHandler):
  def log_message(self,*a):pass
 s=http.server.ThreadingHTTPServer(('127.0.0.1',0),functools.partial(Server,directory=str(ROOT/'docs')))
 threading.Thread(target=s.serve_forever,daemon=True).start()
 base=f'http://127.0.0.1:{s.server_port}'
 def project(page,name):
  page.locator('#projectInput').set_input_files(str(f/name));
  page.wait_for_function("(n)=>document.querySelector('#pairSummary').textContent.includes(' / '+n+' ')",arg=5,timeout=15000)
  print('PROJECT',page.locator('#pairSummary').inner_text(),flush=True)
 def save(page,location):
  with page.expect_download(timeout=75000) as x:page.locator('#saveProject').click()
  x.value.save_as(str(location))
  with zipfile.ZipFile(location) as z:
   assert z.testzip() is None
   return json.loads(z.read('project.json'))
 def batch(page,name,timeout):
  project(page,name)
  page.locator('#batchScope').select_option('all')
  start=time.monotonic()
  page.locator('#batchStart').click(); print('CLICK',page.locator('#jobStatus').inner_text(),flush=True)
  page.wait_for_function("document.querySelector('#jobProgress').hidden && document.querySelector('#batchResults').children.length",timeout=timeout)
  dt=time.monotonic()-start
  text=page.locator('#jobStatus').inner_text()
  print('END',name,round(dt,2),text,flush=True)
  print('PAGES',page.locator('#batchResults li').all_text_contents(),flush=True)
  q=save(page,res/('saved-'+name))
  counts=[len([e for e in p['edits'] if e['kind']=='auto']) for p in q['pairs']]
  print('EDITS',counts,flush=True)
  return counts
 with sync_playwright() as p:
  b=p.chromium.launch(executable_path=os.environ.get('CHROME_PATH'),args=['--no-sandbox','--disable-dev-shm-usage','--disable-gpu'])
  c=b.new_context(accept_downloads=True,viewport={'width':1280,'height':850})
  errors=[];requests=[]
  page=c.new_page();page.on('pageerror',lambda e:(errors.append(str(e)),print('PAGEERROR',e,flush=True)));page.on('dialog',lambda d:(print('PROMPT',d.message,flush=True),d.accept()))
  c.on('request',lambda r:requests.append(r.url))
  page.goto(base);page.wait_for_function("window.FolBatch && window.isSecureContext")
  page.wait_for_function("navigator.serviceWorker.controller!==null",timeout=25000)
  assert not any('/vendor/ort-' in x or x.endswith('.onnx') for x in requests),requests
  page.locator('#modelPanel > summary').click()
  page.wait_for_function("document.querySelector('#modelChoice').options.length > 0")
  page.locator('#modelImport').set_input_files(str(model), timeout=120000)
  page.locator('#batchStart').wait_for()
  page.wait_for_function("document.querySelector('#modelState').textContent.includes('已') && !document.querySelector('#modelClear').disabled",timeout=150000)
  print('MODEL',page.locator('#modelState').inner_text(),flush=True)
  counts=batch(page,'synthetic_sample.zip',180000)
  assert counts[0]>0 and counts[2:]==[0,0,0],counts
  print('START OFFLINE',flush=True)
  c.set_offline(True)
  page.reload(wait_until='domcontentloaded')
  page.wait_for_function('window.FolBatch')
  if not page.locator('#modelPanel').evaluate('(e)=>e.open'):page.locator('#modelPanel > summary').click()
  offline=batch(page,'synthetic_sample.zip',180000)
  assert offline==counts,(offline,counts)
  assert not errors,errors
  assert any(url.endswith('/ort-wasm-simd-threaded.wasm.gz') for url in requests),requests
  assert not any(url.endswith('.onnx') for url in requests),requests
  print('PASS ctd import, true WASM online/offline batch, state persistence',flush=True)
  b.close()
 s.shutdown()

if __name__=='__main__':
 if len(sys.argv)!=2:
  raise SystemExit(__doc__)
 model=Path(sys.argv[1]).resolve(strict=True)
 with tempfile.TemporaryDirectory(prefix='folirina-ctd-qa-') as raw:
  main(Path(raw),model)
