"""Experimental Koharu 0.106.0 project exchange, SQLite schema 1.3.0.
No model downloads, no modification of an existing Koharu or Folirina project.
PNG acceptance checks geometry and unchanged background; human review is mandatory.
Schema derived from Koharu crates/koharu-scene/src/store.rs (MIT/Apache-2.0).
"""
from __future__ import annotations
import ctypes, ctypes.util, hashlib, io, json, math, os, sqlite3, sys, tempfile, uuid
from pathlib import Path
import numpy as np
from PIL import Image

KOHARU_VERSION = "0.106.0"
COMPATIBLE_KOHARU_VERSIONS = {"0.105.0", KOHARU_VERSION}

SCHEMA='''PRAGMA page_size=16384; PRAGMA auto_vacuum=INCREMENTAL; PRAGMA application_id=1263030869;
CREATE TABLE project(id TEXT PRIMARY KEY,version TEXT NOT NULL,pages TEXT NOT NULL,meta TEXT NOT NULL) STRICT;
CREATE TABLE pages(id TEXT PRIMARY KEY,page TEXT NOT NULL) STRICT;
CREATE TABLE tiles(layer TEXT NOT NULL,x INTEGER NOT NULL,y INTEGER NOT NULL,hash TEXT NOT NULL,PRIMARY KEY(layer,x,y)) STRICT, WITHOUT ROWID;
CREATE TABLE blobs(hash TEXT PRIMARY KEY,bytes BLOB NOT NULL) STRICT;'''
# The decimal value is set again from the canonical hex ID to avoid ambiguity.

def _blake3(data):
    try:
        import blake3
        return blake3.blake3(data).hexdigest()
    except ImportError:
        # Debian laboratory compatibility only. LLVM exports BLAKE3; no downloads.
        if sys.platform != 'linux': raise ValueError('缺少本地 blake3 Python 包；请离线安装后重试。')
        try: lib=ctypes.CDLL(ctypes.util.find_library('LLVM-19') or 'libLLVM.so.19.1')
        except OSError as e: raise ValueError('缺少 blake3 Python 包或 LLVM-19 本地库') from e
        init,upd,fin=(getattr(lib,'llvm_blake3_hasher_'+n) for n in ('init','update','finalize'))
        init.argtypes=[ctypes.c_void_p]; upd.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t]; fin.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t]
        init.restype=upd.restype=fin.restype=None
        def calc(b):
            state=ctypes.create_string_buffer(4096); out=ctypes.create_string_buffer(32); init(state);upd(state,b,len(b));fin(state,out,32);return out.raw.hex()
        if calc(b'')!='af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262' or calc(b'abc')!='6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85':raise ValueError('BLAKE3 自检失败')
        return calc(data)

def sha(data):return hashlib.sha256(data).hexdigest()
def _json(x):return json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(',',':'))
def _number(v,lo,hi,name):
    if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not lo<=v<=hi:raise ValueError('无效 '+name)
    return float(v)
def _color(v):
    if not isinstance(v,(list,tuple)) or len(v)!=3:raise ValueError('无效 RGB')
    return [_number(x,0,255,'RGB')/255 for x in v]+[1.0]
def make_layers(rows,w,h,font,direction='source',column_spacing=1.15):
    if not isinstance(font,str) or not font.strip() or len(font)>160 or any(c in font for c in ('/','\\','\x00')):raise ValueError('请填已安装的字体家族名，不是字体文件路径')
    if direction not in ('source','vertical','horizontal'):raise ValueError('无效方向')
    if not isinstance(rows,list) or not 0<len(rows)<=2000:raise ValueError('无有效文字框')
    column_spacing=_number(column_spacing,1,1.6,'列距倍率'); layers=[];boxes=[]
    for i,r in enumerate(rows):
        if not isinstance(r,dict) or r.get('confirmed') is not True:raise ValueError('所有文字框须人工确认')
        text=r.get('text');b=r.get('box')
        if not isinstance(text,str) or not text.strip() or len(text)>1000 or '\x00' in text:raise ValueError('无效中文文本')
        text=text.replace('\r\n','\n').replace('\r','\n').replace('[BR]','\n')
        if any(not t.strip() for t in text.split('\n')):raise ValueError('空文字列须人工处理')
        if not isinstance(b,(list,tuple)) or len(b)!=4:raise ValueError('无效坐标')
        x,y,u,v=(_number(a,0,w if j%2==0 else h,'坐标') for j,a in enumerate(b))
        if u<=x or v<=y:raise ValueError('无效坐标')
        d=r.get('direction','vertical') if direction=='source' else direction
        if d not in ('vertical','horizontal'):raise ValueError('方向未确认')
        if abs(_number(r.get('letter_spacing',1),.5,3,'字距')-1)>1e-6:raise ValueError('Koharu 工程交换未支持 MTU 独立字距，须先人工调整')
        # Use historical size only as upper-bound; fit=shrink in the original engine.
        cols=text.split('\n'); estimated=min((u-x)/len(cols),(v-y)/max(map(len,cols))) if d=='vertical' else min((v-y)/len(cols),(u-x)/max(map(len,cols)))
        size=_number(r.get('original_font_size') or max(1,estimated),1,4096,'字号')
        stroke=_number(r.get('stroke',.08),0,.4,'描边')
        spacing=_number(r.get('line_spacing',1),.5,3,'行距')
        align={'left':'start','center':'center','right':'end'}.get(r.get('alignment','center'))
        if align is None:raise ValueError('无效对齐')
        layer={'id':str(uuid.uuid4()),'name':f'Folirina {i+1}','visible':True,'locked':False,'opacity':1.0,'blend':'normal','attributes':{},'transform':[[1.,0.,0.],[0.,1.,0.]],'kind':'text','content':[{'insert':text}],'style':{'chars':{'family':font.strip(),'size':size,'fill':_color(r.get('fg',[0,0,0])),'stroke':_color(r.get('bg',[255,255,255])),'stroke_width':size*stroke,'orientation':'mixed'},'align':align,'line_height':spacing*(column_spacing if d=='vertical' and len(cols)>1 else 1)},'frame':{'box':{'bounds':{'x':x,'y':y,'width':u-x,'height':v-y},'fit':'shrink','anchor':'center'}},'direction':d,'language':'zh-Hans','children':[]}
        layers.append(layer);boxes.append([x,y,u,v])
    return layers,boxes

def prepare_candidate(output,clean_path,rows,font,direction='source',column_spacing=1.15):
    """New isolated directory only; background bytes are lossless PNG, not resized."""
    output=Path(output);clean_path=Path(clean_path)
    if output.exists():raise FileExistsError(output)
    with Image.open(clean_path) as im:
        if im.format!='PNG' or im.mode!='RGB':raise ValueError('底图必须为 RGB PNG')
        im.load();w,h=im.size
    raw=clean_path.read_bytes();bg=_blake3(raw);layers,boxes=make_layers(rows,w,h,font,direction,column_spacing);pid=str(uuid.uuid4());project_id=str(uuid.uuid4())
    page={'id':pid,'size':{'width':w,'height':h},'background':{'file':bg,'visible':True},'layers':layers}
    output.mkdir(parents=False,exist_ok=False)
    try:
        (output/'clean.png').write_bytes(raw)
        with sqlite3.connect(output/'candidate.khr') as db:
            db.executescript(SCHEMA);db.execute('PRAGMA application_id='+str(0x4B485255));db.execute('INSERT INTO project VALUES (?,?,?,?)',(project_id,'1.3.0',_json([pid]),'{}'));db.execute('INSERT INTO pages VALUES (?,?)',(pid,_json(page)));db.execute('INSERT INTO blobs VALUES (?,?)',(bg,raw))
            if db.execute('PRAGMA integrity_check').fetchone()!=('ok',):raise ValueError('工程完整性检查失败')
        request={'schema':'folirina-koharu-exchange-1','koharu_version':KOHARU_VERSION,'project_id':project_id,'page_id':pid,'width':w,'height':h,'clean_sha256':sha(raw),'background_blake3':bg,'boxes':boxes,'layers':layers,'review_required':True,'publication_authority':False,'state':'awaiting_native_export'}
        (output/'request.json').write_text(_json(request),encoding='utf-8');return request
    except Exception:
        import shutil
        shutil.rmtree(output);raise

def accept_native_png(folder,png):
    """Accept only full-size opaque PNG and unchanged background outside text boxes.
    This verifies pixels, not native provenance or recognition; always review.
    """
    folder=Path(folder);png=Path(png);r=json.loads((folder/'request.json').read_text(encoding='utf-8'));raw=(folder/'clean.png').read_bytes()
    if r.get('schema')!='folirina-koharu-exchange-1' or sha(raw)!=r.get('clean_sha256'):raise ValueError('候选底图或请求无效')
    with Image.open(io.BytesIO(raw)) as im:clean=np.asarray(im.convert('RGB'))
    data=png.read_bytes()
    with Image.open(io.BytesIO(data)) as im:
        if im.format!='PNG' or im.size!=(r['width'],r['height']):raise ValueError('必须导入同尺寸原生 PNG，不是 JPEG 预览')
        rgba=np.asarray(im.convert('RGBA')); result=rgba[:,:,:3]
        if not np.all(rgba[:,:,3]==255):raise ValueError('不接受透明背景成品')
    h,w=clean.shape[:2]; changed=np.any(clean!=result,axis=2);allowed=np.zeros((h,w),bool);counts=[]
    for x,y,u,v in r['boxes']:
        x,y,u,v=map(int,(math.floor(x),math.floor(y),math.ceil(u),math.ceil(v)))
        if not 0<=x<u<=w or not 0<=y<v<=h:raise ValueError('无效原始文字框')
        counts.append(int(changed[y:v,x:u].sum()));allowed[max(y-20,0):min(v+20,h),max(x-20,0):min(u+20,w)]=True
    if not counts or not all(counts) or np.any(changed & ~allowed):raise ValueError('存在空白文字框或授权范围外背景变化，拒绝导入')
    if (folder/'result.png').exists() or (folder/'receipt.json').exists():raise FileExistsError('已有验收结果，请新建候选')
    receipt={'engine':'koharu-user-export','native_provenance':'manual_import_not_attested','output_sha256':sha(data),'outside_authority_changed':0,'per_box_changed':counts,'review_required':True,'publication_authority':False,'authority_margin_px':20}
    (folder/'result.png').write_bytes(data);(folder/'receipt.json').write_text(_json(receipt),encoding='utf-8');return receipt
