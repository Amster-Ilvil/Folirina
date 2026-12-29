from __future__ import annotations

import base64
import ipaddress
import json
import mimetypes
import secrets
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from .config import PipelineConfig
from .io_utils import load_json, read_image, save_json, write_image
from .review_apply import apply_review_page
from .workspace_guard import PageRunGuard
from .result_state import resolve_result_state
from .schema_compat import as_dict, normalize_project, normalize_route_meta, merge_review_overrides


def _freshest_page_final(page_dir: Path) -> Path:
    state = resolve_result_state(page_dir)
    return state.current if state.current is not None else page_dir / "final.png"

_HTML = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Folirina Review</title>
<style>
:root{--bg:#f3f7fc;--surface:#fff;--surface2:#f8fbff;--line:#e3ebf5;--text:#17243b;--muted:#8794a8;--blue:#6d9cf4;--blue2:#4f83e8;--blueSoft:#e8f1ff;--green:#66ae93;--red:#d97782}
*{box-sizing:border-box}body{font-family:-apple-system,BlinkMacSystemFont,"SF Pro Text","Segoe UI",sans-serif;margin:0;background:var(--bg);color:var(--text);font-size:13px}header{height:58px;padding:0 18px;background:rgba(255,255,255,.96);border-bottom:1px solid var(--line);position:sticky;top:0;z-index:5;display:flex;gap:9px;align-items:center;backdrop-filter:blur(16px)}header strong{font-size:14px;margin-right:8px}button,select,input,textarea{font:inherit;background:#fff;color:var(--text);border:1px solid #d4e0ee;border-radius:9px;padding:7px 10px;outline:none}button{cursor:pointer}button:hover{background:#f2f7ff;border-color:#bfd4f4}button.primary{background:var(--blue);color:#fff;border-color:var(--blue)}button.primary:hover{background:var(--blue2)}main{padding:14px}.grid{display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px}.panel{background:var(--surface);padding:10px;border:1px solid var(--line);border-radius:12px;min-width:0;box-shadow:0 1px 2px rgba(61,89,128,.03)}.panel h3{font-size:12px;margin:2px 2px 9px;color:#53627a}.panel img{width:100%;height:auto;display:block;border-radius:8px;background:#f5f8fc}.canvasWrap{position:relative;width:100%}.canvasWrap img{width:100%;display:block}.canvasWrap canvas{position:absolute;left:0;top:0;width:100%;height:100%;opacity:.34;filter:sepia(1) saturate(8) hue-rotate(165deg)}table{width:100%;border-collapse:separate;border-spacing:0;margin-top:12px;background:#fff;border:1px solid var(--line);border-radius:12px;overflow:hidden}th,td{border-bottom:1px solid var(--line);padding:8px;text-align:left}th{background:#f2f7ff;color:#53627a;font-size:11px}tr:last-child td{border-bottom:0}td input[type=text]{width:96%}.bad{color:var(--red)}.ok{color:var(--green)}.toolbar{display:flex;gap:7px;flex-wrap:wrap;margin:10px 0;align-items:center}.small{font-size:11px;color:var(--muted)}#qa{background:#fff;border:1px solid var(--line);border-radius:12px;padding:12px;max-height:220px;overflow:auto}input[type=range]{accent-color:var(--blue)}
header{height:auto;min-height:54px;flex-wrap:wrap;padding:8px 14px}header strong,#pageInfo{overflow-wrap:anywhere}#pageSel{max-width:100%}.tableScroll{overflow-x:auto}.tableScroll table{min-width:630px}#mask{touch-action:none;cursor:crosshair}button[aria-pressed=true]{background:#244d89;color:white}button:disabled{opacity:.55}button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid #315c9f}#draft{color:#84500a}main[inert]{opacity:.65}@media(max-width:820px){.grid{grid-template-columns:1fr}header{position:static}main{padding:8px}.toolbar button{min-height:40px}}
</style>
</head><body><header><strong>Folirina · 出版级迁移 Review</strong><select aria-label="选择页面" id="pageSel" onchange="loadPage()"></select><button id="reload" onclick="loadPage()">重新载入</button><strong id="pageInfo">尚未载入</strong><span id="draft"></span><span id="status" role="status"></span></header>
<main inert><div class="grid"><div class="panel"><h3>旧中文版 · 译文证据</h3><img id="source"></div><div class="panel"><h3 id="maskTitle">高清日文 · 清字 Mask</h3><div class="canvasWrap"><img id="target"><canvas id="mask"></canvas></div><div class="toolbar"><button id="paint" aria-pressed="true" onclick="brushMode('paint')">增加 Mask</button><button id="erase" aria-pressed="false" onclick="brushMode('erase')">擦除 Mask</button><label class="small">笔刷 <input id="brush" type="range" min="2" max="80" value="18" oninput="brushMode(mode)"></label><output id="brushInfo">增加 · 半径 18 px</output><button id="saveMaskBtn" onclick="saveMask()">保存 Mask</button></div></div><div class="panel"><h3>出版预览 · 当前输出</h3><img id="final"></div></div>
<div class="toolbar"><button onclick="saveReview()">保存文字 / 匹配</button><button class="primary" onclick="applyReview()">应用复核并重新生成</button><button onclick="forcePage('force_direct_patch')">强制 Direct</button><button onclick="forcePage('force_mask_replace')">强制 Mask</button><input id="notes" placeholder="复核备注"><select id="reviewStatus"><option>reviewed</option><option>needs_work</option><option>approved</option></select></div>
<div class="tableScroll"><table><thead><tr><th>应用</th><th>旧中文译文</th><th>目标区域</th><th>原匹配</th><th>强制动作</th></tr></thead><tbody id="rows"></tbody></table></div><pre id="qa" class="small"></pre></main>
<script>
let current='', project=null, mode='paint', drawing=false, pageForceAction='';
const canvas=document.getElementById('mask'), ctx=canvas.getContext('2d');
async function api(url,opt){let r=await fetch(url,opt);if(!r.ok)throw new Error(await r.text());return r.json()}
const el=id=>document.getElementById(id), main=document.querySelector('main');
let maskReady=false, generation=0, loading=false, saving=false, maskDirty=false, reviewDirty=false;
function sync(){
    main.inert=loading||saving||!project;
    el('pageSel').disabled=el('reload').disabled=saving;
    el('draft').textContent=[maskDirty?'蒙版':'',reviewDirty?'文字 / 匹配':''].filter(Boolean).join('、');
    if(el('draft').textContent)el('draft').textContent+=' 未保存';
}
function brushMode(next){mode=next;for(const key of ['paint','erase'])el(key).setAttribute('aria-pressed',String(mode===key));el('brushInfo').textContent=(mode==='erase'?'擦除':'增加')+' · 半径 '+el('brush').value+' px'}
for(const evt of ['input','change'])main.addEventListener(evt,e=>{if(!main.inert&&e.target.matches('#notes,#reviewStatus,#rows input,#rows select')){reviewDirty=true;sync()}});
window.addEventListener('beforeunload',e=>{if(maskDirty||reviewDirty||saving){e.preventDefault();e.returnValue=''}});
async function init(){const {pages}=await api('/api/pages');pages.forEach(x=>el('pageSel').add(new Option(x,x)));if(pages.length)await loadPage();else setStatus('没有可复核的页面',true)}
function asset(page,name){return '/asset?page='+encodeURIComponent(page)+'&name='+name+'&t='+Date.now()}
async function imageAt(url){const img=new Image();img.src=url;await img.decode();return img}
async function overrides(page){
    const r=await fetch(asset(page,'review_overrides.json'));if(r.ok)return r.json();
    const data=await r.json();
    if(r.status===400&&String(data.error).endsWith('review_overrides.json'))return {};
    throw Error(data.error||'无法读取已保存的批注');
}
async function loadPage(){
    const page=el('pageSel').value;
    if(saving||!page)return;
    if(!loading&&(maskDirty||reviewDirty)&&!confirm('此页有未保存的修改。放弃修改并载入页面？')){el('pageSel').value=current;return}
    const epoch=++generation;loading=true;drawing=false;sync();setStatus('载入中：'+page,true);
    try{
        const [next,mask,target,saved]=await Promise.all([api('/api/project?page='+encodeURIComponent(page)),imageAt(asset(page,'best_mask')).catch(()=>null),imageAt(asset(page,'target_original.png')).catch(()=>null),overrides(page)]);
        if(epoch!==generation)return;
        maskReady=!!mask&&!!target&&mask.naturalWidth===target.naturalWidth&&mask.naturalHeight===target.naturalHeight;
        if(maskReady)drawMask(mask);else canvas.width=canvas.height=1;
        canvas.hidden=!maskReady;el('saveMaskBtn').disabled=!maskReady;
        current=page;project=next;
        for(const [id,name] of [['source','source'],['final','best_final']]){const fresh=new Image();fresh.id=id;fresh.alt=id==='source'?'中文版原页':'本页输出';fresh.src=asset(page,name);el(id).replaceWith(fresh)}const master=target||new Image();master.id='target';master.alt='日文原页暂不可用';el('target').replaceWith(master);
        el('qa').textContent=JSON.stringify(project.qa,null,2);
        const titles={direct_patch:'Direct 贴图区域',mask_replace:'蒙版迁移区域',hybrid:'Hybrid 专属迁移区域',reletter:'OCR重排清字区域',auto:'自动路线写入区域'};
        el('maskTitle').textContent='高清日文 · '+(titles[project.meta?.transfer_mode]||'清字 Mask');
        buildRows();for(const [cls,values] of [['txt',saved.text_overrides],['match',saved.match_overrides],['unitAction',saved.unit_actions]])document.querySelectorAll('.'+cls).forEach(x=>{if(values&&Object.hasOwn(values,x.dataset.id))x.value=values[x.dataset.id]});
        if(Array.isArray(saved.accepted_source_units))document.querySelectorAll('.accept').forEach(x=>x.checked=saved.accepted_source_units.includes(x.dataset.id));
        el('notes').value=saved.notes||'';el('reviewStatus').value=saved.status||'reviewed';pageForceAction=saved.page_force_action||'';
        maskDirty=reviewDirty=false;el('pageInfo').textContent='第 '+(el('pageSel').selectedIndex+1)+' / '+el('pageSel').length+' 页 · '+page;setStatus(maskReady?'已载入':'蒙版不可用或尺寸不匹配，仅可复核文字',maskReady);
    }catch(e){if(epoch===generation){el('pageSel').value=current||page;setStatus('载入失败：'+e.message,false)}}finally{if(epoch===generation){loading=false;sync()}}
}
function buildRows(){let tbody=document.getElementById('rows');tbody.innerHTML='';let targets=project.target_units||[];let match={};(project.matches||[]).filter(x=>x.relation==='one_to_one').forEach(x=>match[x.source_unit_id]=x.target_unit_id);let auto=new Set((project.meta?.auto_applied_match_ids||[]).map(x=>x.split('->')[0]));(project.source_units||[]).forEach(s=>{let tr=document.createElement('tr');let opts=targets.map(t=>`<option value="${t.id}" ${match[s.id]===t.id?'selected':''}>${t.id} · ${t.kind}</option>`).join('');let top=(project.meta?.matching_diagnostics?.top_candidates?.[s.id]||[]).slice(0,3).map(x=>`${x.target_unit_id}:${Number(x.cost).toFixed(3)}`).join(' · ');tr.innerHTML=`<td><input class="accept" data-id="${s.id}" type="checkbox" ${auto.has(s.id)?'checked':''}></td><td><input class="txt" data-id="${s.id}" type="text" value="${esc(s.text||'')}"><div class="small">${s.id} conf=${(s.confidence||0).toFixed(2)}${top?'<br>Top: '+esc(top):''}</div></td><td><select class="match" data-id="${s.id}">${opts}</select></td><td>${match[s.id]||'—'}</td><td><select class="unitAction" data-id="${s.id}"><option value="auto">自动</option><option value="force_match">强制匹配</option><option value="skip_unit">跳过</option></select></td>`;tbody.appendChild(tr)})}
function esc(s){return s.replaceAll('&','&amp;').replaceAll('"','&quot;').replaceAll('<','&lt;')}
function drawMask(img){canvas.width=img.naturalWidth;canvas.height=img.naturalHeight;ctx.clearRect(0,0,canvas.width,canvas.height);let off=document.createElement('canvas');off.width=canvas.width;off.height=canvas.height;let o=off.getContext('2d');o.drawImage(img,0,0);let d=o.getImageData(0,0,off.width,off.height);for(let i=0;i<d.data.length;i+=4){let v=d.data[i];d.data[i]=255;d.data[i+1]=0;d.data[i+2]=0;d.data[i+3]=v>10?255:0}ctx.putImageData(d,0,0)}
function pos(e){let r=canvas.getBoundingClientRect();return [(e.clientX-r.left)*canvas.width/r.width,(e.clientY-r.top)*canvas.height/r.height]}
let activePointer=null,lastPoint=null;
function stroke(e){
    if(!drawing||main.inert||e.pointerId!==activePointer)return;
    const [x,y]=pos(e), radius=+el('brush').value*canvas.width/canvas.getBoundingClientRect().width;
    ctx.save();ctx.globalCompositeOperation=mode==='erase'?'destination-out':'source-over';ctx.fillStyle=ctx.strokeStyle='red';
    ctx.beginPath();
    if(lastPoint){ctx.lineWidth=radius*2;ctx.lineCap='round';ctx.moveTo(...lastPoint);ctx.lineTo(x,y);ctx.stroke()}
    else{ctx.arc(x,y,radius,0,Math.PI*2);ctx.fill()}
    ctx.restore();lastPoint=[x,y];if(!maskDirty){maskDirty=true;sync()}
}
canvas.onpointerdown=e=>{if(main.inert||!maskReady||drawing||!e.isPrimary||e.button!==0)return;drawing=true;activePointer=e.pointerId;lastPoint=null;canvas.setPointerCapture(e.pointerId);stroke(e)};
canvas.onpointermove=stroke;canvas.onpointerup=canvas.onpointercancel=canvas.onlostpointercapture=e=>{if(e.pointerId===activePointer){drawing=false;lastPoint=activePointer=null}};
async function writeMask(){let body={page:current,png:canvas.toDataURL('image/png')};await api('/api/save-mask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});maskDirty=false;setStatus('Mask 已保存',true)}
async function writeReview(){let text={},matches={},accepted=[],unitActions={};document.querySelectorAll('.txt').forEach(x=>text[x.dataset.id]=x.value);document.querySelectorAll('.match').forEach(x=>matches[x.dataset.id]=x.value);document.querySelectorAll('.accept').forEach(x=>{if(x.checked)accepted.push(x.dataset.id)});document.querySelectorAll('.unitAction').forEach(x=>{if(x.value&&x.value!=='auto')unitActions[x.dataset.id]=x.value});let body={page:current,text_overrides:text,match_overrides:matches,accepted_source_units:accepted,unit_actions:unitActions,page_force_action:pageForceAction,status:document.getElementById('reviewStatus').value,notes:document.getElementById('notes').value};await api('/api/save-review',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});reviewDirty=false;setStatus('复核已保存'+(pageForceAction?' · '+pageForceAction:''),true)}
async function locked(task){if(main.inert)return;saving=true;drawing=false;sync();try{await task()}catch(e){setStatus('操作失败：'+e.message,false)}finally{saving=false;sync()}}
function saveMask(){if(maskReady)return locked(writeMask)}
function saveReview(){return locked(writeReview)}
function forcePage(action){return applyReview(action)}
function applyReview(action){if(maskDirty){setStatus('请先保存本页蒙版，再重新生成',false);return}return locked(async()=>{
if(action&&!confirm('确认对当前页 '+current+' 强制重新生成？'))return;
const previous=pageForceAction;if(action)pageForceAction=action;
try{await writeReview()}catch(e){pageForceAction=previous;throw e}
let r=await api('/api/apply',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({page:current})});project=await api('/api/project?page='+encodeURIComponent(current));document.getElementById('final').src='/asset?page='+encodeURIComponent(current)+'&name=best_final&t='+Date.now();document.getElementById('qa').textContent=JSON.stringify(project.qa,null,2);setStatus('已重新生成 '+r.final,true)})}
function setStatus(s,ok){let e=document.getElementById('status');e.textContent=s;e.className=ok?'ok':'bad'}
init().catch(e=>setStatus(e.message,false));
</script></body></html>'''


def _is_loopback_host(host: str) -> bool:
    """Strict loopback check: only ``localhost`` or a literal loopback IP.

    Hostnames are never loopback, even ones starting with ``127.`` such as
    ``127.evil.example.com`` (which DNS could resolve anywhere).  Parsing via
    :mod:`ipaddress` accepts 127.0.0.0/8 and ::1 and rejects malformed
    literals like ``127.999.999.999`` or the shorthand ``127.1``.
    """
    value = str(host or "").strip().lower()
    if value == "localhost":
        return True
    if value.startswith("[") and value.endswith("]"):
        value = value[1:-1]
    # Strip an IPv6 zone id (e.g. ::1%lo) before parsing.
    value = value.split("%", 1)[0]
    try:
        return ipaddress.ip_address(value).is_loopback
    except ValueError:
        return False


def validate_review_bind(host: str, allow_remote: bool = False) -> None:
    if _is_loopback_host(host):
        return
    if not allow_remote:
        raise ValueError(
            "Review 默认只允许绑定 localhost。若确实需要局域网访问，请显式传 --allow-remote；"
            "远程模式会启用一次性 URL token。"
        )


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except Exception:
        return False


class ReviewServer:
    def __init__(self, output_dir: str | Path, config: PipelineConfig | None = None, *, token: str | None = None, require_url_token: bool = False) -> None:
        self.root = Path(output_dir).resolve()
        self.pages_root = self.root / "pages"
        self.config = config or PipelineConfig()
        self.token = str(token or secrets.token_urlsafe(24))
        self.require_url_token = bool(require_url_token)
        if not self.pages_root.exists():
            raise FileNotFoundError(f"No pages directory: {self.pages_root}")
        self.allowed_external_roots: list[Path] = []
        self.allowed_external_files: set[Path] = set()
        book_path = self.root / "book_project.json"
        if book_path.exists():
            try:
                book = load_json(book_path)
                for key in ("source_dir", "target_dir"):
                    raw = str(book.get(key) or "").strip() if isinstance(book, dict) else ""
                    if raw:
                        self.allowed_external_roots.append(Path(raw).resolve())
            except Exception:
                pass
        # Imported/legacy projects may not have book_project.json. Build an exact
        # allowlist from page project files so /asset cannot be turned into an
        # arbitrary local-file reader via query parameters.
        try:
            for page in self.pages_root.iterdir():
                project_path = page / "project.json"
                if not project_path.exists():
                    continue
                try:
                    project = normalize_project(load_json(project_path))
                    pair = as_dict(project.get("pair"))
                    for key in ("source_path", "target_path"):
                        raw = str(pair.get(key) or "").strip()
                        if raw:
                            self.allowed_external_files.add(Path(raw).resolve())
                except Exception:
                    continue
        except OSError:
            pass

    def external_asset_allowed(self, path: Path) -> bool:
        resolved = Path(path).resolve()
        if resolved in self.allowed_external_files:
            return True
        return any(_is_within(resolved, root) for root in self.allowed_external_roots)

    def pages(self) -> list[str]:
        return sorted(p.name for p in self.pages_root.iterdir() if p.is_dir() and (p / "project.json").exists())

    def page_dir(self, name: str) -> Path:
        p = (self.pages_root / name).resolve()
        if p.parent != self.pages_root or not p.is_dir():
            raise FileNotFoundError(name)
        return p

    def handler(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def _cookie_token(self) -> str:
                raw = str(self.headers.get("Cookie", "") or "")
                for item in raw.split(";"):
                    key, sep, value = item.strip().partition("=")
                    if sep and key == "mhd_review_token":
                        return value
                return ""

            def _authorized(self) -> bool:
                value = self._cookie_token()
                return bool(value) and secrets.compare_digest(value, server.token)

            def _require_authorized(self) -> bool:
                if self._authorized():
                    return True
                self._json({"error": "unauthorized review session"}, HTTPStatus.FORBIDDEN)
                return False

            def _valid_post_origin(self) -> bool:
                origin = str(self.headers.get("Origin", "") or "").strip()
                if not origin:
                    return True
                try:
                    return urlparse(origin).netloc == str(self.headers.get("Host", "") or "")
                except Exception:
                    return False

            def _json(self, payload, status=200):
                data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status); self.send_header("Content-Type","application/json; charset=utf-8"); self.send_header("Content-Length",str(len(data))); self.end_headers(); self.wfile.write(data)

            def _body(self):
                n=int(self.headers.get("Content-Length","0"))
                payload=json.loads(self.rfile.read(n) or b"{}")
                return as_dict(payload)

            def do_GET(self):
                u=urlparse(self.path); q=parse_qs(u.query)
                try:
                    if u.path=="/":
                        supplied = str(q.get("token", [""])[0] or "")
                        if server.require_url_token and not secrets.compare_digest(supplied, server.token):
                            return self._json({"error": "remote review URL token required"}, HTTPStatus.FORBIDDEN)
                        data=_HTML.encode(); self.send_response(200); self.send_header("Content-Type","text/html; charset=utf-8")
                        self.send_header("Set-Cookie", f"mhd_review_token={server.token}; Path=/; HttpOnly; SameSite=Strict")
                        self.send_header("Content-Length",str(len(data))); self.end_headers(); self.wfile.write(data); return
                    if not self._require_authorized(): return
                    if u.path=="/api/pages": return self._json({"pages":server.pages()})
                    if u.path=="/api/project":
                        p=server.page_dir(q.get("page",[""])[0]); return self._json(normalize_project(load_json(p/"project.json")))
                    if u.path=="/asset":
                        p=server.page_dir(q.get("page",[""])[0]); name=q.get("name",[""])[0]
                        project=normalize_project(load_json(p/"project.json"))
                        if name=="source":
                            path=Path(project["pair"]["source_path"])
                            if not server.external_asset_allowed(path):
                                raise PermissionError("source asset is outside the review allowlist")
                        elif name=="best_final": path=_freshest_page_final(p)
                        elif name=="best_mask":
                            meta=as_dict(project.get("meta")); mode=str(meta.get("transfer_mode","reletter"))
                            direct_used=bool(normalize_route_meta(meta.get("direct_patch")).get("used"))
                            if direct_used and (p/"direct_patch_regions.png").exists():
                                path=(p/"manual_direct_patch_regions.png") if (p/"manual_direct_patch_regions.png").exists() else (p/"direct_patch_regions.png")
                            elif mode=="hybrid" and (p/"hybrid_transfer_mask.png").exists():
                                path=(p/"manual_transfer_mask.png") if (p/"manual_transfer_mask.png").exists() else (p/"hybrid_transfer_mask.png")
                            elif mode in {"auto","mask_replace"} and (p/"mask_transfer_mask.png").exists():
                                path=(p/"manual_transfer_mask.png") if (p/"manual_transfer_mask.png").exists() else (p/"mask_transfer_mask.png")
                            else:
                                path=(p/"manual_clear_mask.png") if (p/"manual_clear_mask.png").exists() else (p/"clear_mask.png")
                        else:
                            if "/" in name or "\\" in name or name.startswith("."): raise FileNotFoundError(name)
                            path=p/name
                        if not path.exists(): raise FileNotFoundError(path)
                        data=path.read_bytes(); ctype=mimetypes.guess_type(path.name)[0] or "application/octet-stream"; self.send_response(200); self.send_header("Content-Type",ctype); self.send_header("Content-Length",str(len(data))); self.end_headers(); self.wfile.write(data); return
                    self.send_error(404)
                except Exception as e: self._json({"error":str(e)},400)

            def do_POST(self):
                try:
                    if not self._require_authorized(): return
                    if not self._valid_post_origin():
                        return self._json({"error": "cross-origin review POST rejected"}, HTTPStatus.FORBIDDEN)
                    if "application/json" not in str(self.headers.get("Content-Type", "") or ""):
                        return self._json({"error": "application/json required"}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
                    body=self._body(); p=server.page_dir(str(body.get("page","")))
                    if self.path=="/api/save-review":
                        with PageRunGuard(p, "review:http-save-review"):
                            review_path=p/"review_overrides.json"
                            payload=merge_review_overrides(load_json(review_path) if review_path.exists() else {}, body)
                            save_json(review_path,payload)
                        return self._json({"ok":True})
                    if self.path=="/api/save-mask":
                        raw=str(body.get("png","")).split(",",1)[-1]; arr=np.frombuffer(base64.b64decode(raw),np.uint8); rgba=cv2.imdecode(arr,cv2.IMREAD_UNCHANGED)
                        if rgba is None: raise ValueError("invalid PNG")
                        if rgba.ndim==3 and rgba.shape[2]==4: mask=(rgba[:,:,3]>20).astype(np.uint8)*255
                        else: mask=(cv2.cvtColor(rgba,cv2.COLOR_BGR2GRAY)>20).astype(np.uint8)*255
                        target=read_image(p/"target_original.png")
                        if mask.shape!=target.shape[:2]: raise ValueError("mask size mismatch")
                        project=normalize_project(load_json(p/"project.json")); meta=as_dict(project.get("meta")); mode=str(meta.get("transfer_mode","reletter"))
                        direct_used=bool(normalize_route_meta(meta.get("direct_patch")).get("used"))
                        if direct_used and (p/"direct_patch_regions.png").exists(): name="manual_direct_patch_regions.png"
                        elif mode=="hybrid" and (p/"hybrid_transfer_mask.png").exists(): name="manual_transfer_mask.png"
                        elif mode in {"auto","mask_replace"} and (p/"mask_transfer_mask.png").exists(): name="manual_transfer_mask.png"
                        else: name="manual_clear_mask.png"
                        with PageRunGuard(p, "review:http-save-mask"):
                            write_image(p/name,mask)
                        return self._json({"ok":True,"mask":name})
                    if self.path=="/api/apply":
                        final=apply_review_page(p,server.config); return self._json({"ok":True,"final":str(final)})
                    self.send_error(404)
                except Exception as e: self._json({"error":str(e)},400)
        return Handler


def serve_review(
    output_dir: str | Path, host: str = "127.0.0.1", port: int = 8765,
    open_browser: bool = True, config: PipelineConfig | None = None,
    *, allow_remote: bool = False,
) -> None:
    validate_review_bind(host, allow_remote=allow_remote)
    remote = not _is_loopback_host(host)
    token = secrets.token_urlsafe(24)
    app = ReviewServer(output_dir, config, token=token, require_url_token=remote)
    httpd = ThreadingHTTPServer((host, port), app.handler())
    url = f"http://{host}:{port}/" + (f"?token={token}" if remote else "")
    print(f"Review server: {url}")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
