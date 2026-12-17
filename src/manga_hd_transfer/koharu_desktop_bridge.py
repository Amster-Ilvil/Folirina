"""Direct loopback client for the already-running Koharu desktop application."""
from __future__ import annotations

import http.client
import json
from pathlib import Path
import tempfile
import threading
import time
import uuid

import numpy as np
from PIL import Image
from .roundtrip_service import save_png

_LOCK = threading.Lock()
_TOOLS = {"get_project", "import", "export", "run", "wait", "edit"}
_MAX_REPLY = 2 * 1024 * 1024


class BridgeError(RuntimeError):
    pass


class Client:
    def __init__(self):
        self.seq = 0
        self.session = None
        self.protocol = None
        info = self._rpc("initialize", {
            "protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": "Folirina", "version": "1.0"},
        })
        if info.get("serverInfo", {}).get("name") != "koharu":
            raise BridgeError("本机 7878 端口的服务不是 Koharu，未发送图片。")
        self.version = str(info.get("serverInfo", {}).get("version", ""))
        self.protocol = info.get("protocolVersion")
        if self.protocol not in {"2025-03-26", "2025-06-18", "2025-11-25"}:
            raise BridgeError("当前 Koharu 本机接口协议不兼容。")
        self._rpc("notifications/initialized", notification=True)
        result = self._rpc("tools/list", {})
        names = {item.get("name") for item in result.get("tools", [])}
        if not _TOOLS <= names:
            raise BridgeError("Koharu 缺少所需桌面接口，请使用支持本机 MCP 的版本。")

    def _rpc(self, method, params=None, *, notification=False):
        # http.client does not consult proxy environment variables, follow
        # redirects, open a browser, or send anything off this computer.
        conn = http.client.HTTPConnection("127.0.0.1", 7878, timeout=40 if method=="tools/call" else 5)
        req = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            req["params"] = params
        if not notification:
            self.seq += 1
            req["id"] = self.seq
        headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        if self.session:
            headers["Mcp-Session-Id"] = self.session
        if self.protocol:
            headers["MCP-Protocol-Version"] = self.protocol
        try:
            conn.request("POST", "/mcp", body=json.dumps(req,separators=(",",":")).encode(), headers=headers)
            response = conn.getresponse()
            if notification and response.status in {200,202,204}:
                return {}
            if response.status != 200:
                raise BridgeError(f"Koharu 本机接口 HTTP {response.status}（{method}），未重试。")
            if method == "initialize":
                session = response.getheader("Mcp-Session-Id")
                if session is not None and (len(session)>512 or not session.isascii() or not session.isprintable()):
                    raise BridgeError("Koharu 接口返回了无效会话。")
                self.session = session
            content = response.getheader("Content-Type","")
            if "text/event-stream" in content:
                record = self._read_events(response, req.get("id"))
            elif "application/json" in content:
                raw = response.read(_MAX_REPLY+1)
                if len(raw)>_MAX_REPLY:
                    raise BridgeError("Koharu 返回过大的本机响应。")
                record = json.loads(raw)
            else:
                raise BridgeError("Koharu 返回的本机接口格式不受支持。")
        except (OSError, http.client.HTTPException, ValueError) as exc:
            raise BridgeError(f"未能完成 Koharu 本机调用（{method}）。请打开 Koharu 和专用空项目；若任务已发起，请检查 Koharu 的活动中心。") from exc
        finally:
            conn.close()
        if not isinstance(record,dict) or record.get("id")!=req.get("id") or "error" in record:
            error = record.get("error") if isinstance(record,dict) else None
            detail = error.get("message","") if isinstance(error,dict) else ""
            raise BridgeError(f"Koharu 本机接口调用失败（{method}）：{str(detail)[:500]}")
        result = record.get("result")
        if not isinstance(result,dict):
            raise BridgeError("Koharu 本机接口回复字段不匹配。")
        return result

    @staticmethod
    def _read_events(response, ident):
        consumed=0
        data=[]
        while True:
            line=response.readline(_MAX_REPLY-consumed+1)
            consumed+=len(line)
            if not line or consumed>_MAX_REPLY:
                break
            line=line.rstrip(b"\r\n")
            if line.startswith(b"data:"):
                data.append(line[5:].lstrip())
            elif not line and data:
                value=json.loads(b"\n".join(data))
                if isinstance(value,dict) and value.get("id")==ident:
                    return value
                data=[]
        raise BridgeError("Koharu 事件流未返回对应的调用结果。")

    def tool(self, name, arguments):
        if name not in _TOOLS:
            raise BridgeError("不允许调用这个 Koharu 工具。")
        result=self._rpc("tools/call",{"name":name,"arguments":arguments})
        parts=result.get("content",[])
        texts=[v.get("text","") for v in parts if isinstance(v,dict) and v.get("type")=="text"]
        if result.get("isError"):
            message=" ".join(texts)[:500]
            if "no project" in message.casefold():
                message="请在 Koharu 里新建并打开专用空项目。"
            raise BridgeError(f"Koharu 的 {name} 返回：{message}")
        if len(texts)!=1:
            raise BridgeError(f"Koharu 的 {name} 返回了不支持的工具结果。")
        try:
            return json.loads(texts[0])
        except (ValueError,TypeError):
            return texts[0]


def _uuid(value):
    if not isinstance(value,str):
        raise BridgeError("Koharu 项目或页标识无效。")
    try:
        uuid.UUID(value)
    except ValueError as exc:
        raise BridgeError("Koharu 项目或页标识无效。") from exc
    return value


def _project(client):
    p=client.tool("get_project",{})
    if not isinstance(p,dict) or not isinstance(p.get("pages"),list):
        raise BridgeError("Koharu 项目列表格式不兼容。")
    return _uuid(p.get("id")), [_uuid(item.get("id")) for item in p["pages"]]


def _expect(client, project, pages):
    if _project(client)!=(project,pages):
        raise BridgeError("Koharu 已切换项目或页面有变；已停止，不操作其他页面。")


def check():
    client=Client()
    _project_id,pages=_project(client)
    if pages:
        raise BridgeError("为了不改动已有漫画，请在 Koharu 打开新建的专用空项目。")
    return client.version


def _export(client, page, directory, shape):
    if directory.exists():
        raise BridgeError("Koharu 临时导出目录不是新目录。")
    client.tool("export",{"destination":str(directory),"pages":[page],"format":{"images":"png"}})
    files=list(directory.glob("*.png"))
    if len(files)!=1 or files[0].is_symlink() or not files[0].is_file():
        raise BridgeError("Koharu 没有导出唯一的整页 PNG。")
    with Image.open(files[0]) as image:
        if image.format!="PNG" or image.size!=shape[::-1]:
            raise BridgeError("Koharu 导出几何有变，已拒绝回写。")
        if image.convert("RGBA").getchannel("A").getextrema()!=(255,255):
            raise BridgeError("Koharu 导出了透明整页，无法作为清底。")
        return np.array(image.convert("RGB"))


def _wait(client, run, page, stages, stopped):
    limit=time.monotonic()+1200
    while time.monotonic()<limit:
        if stopped():
            raise BridgeError("Folirina 已停止等待。Koharu 任务可能仍在处理，请在活动中心检查；不会写回。")
        events=client.tool("wait",{"run":run})
        if not isinstance(events,list) or any(not isinstance(e,dict) for e in events):
            raise BridgeError("Koharu 进度回复不兼容。")
        events=[e for e in events if e.get("run")==run]
        failures=[e for e in events if e.get("kind")=="failed"]
        if failures:
            raise BridgeError("Koharu 没有清底成功："+str(failures[0].get("reason",""))[:500])
        ended=[e for e in events if e.get("kind")=="ended"]
        if ended:
            finished={e.get("stage") for e in events if e.get("kind")=="finished" and e.get("page")==page}
            if ended[-1].get("outcome",{}).get("kind")!="done" or not set(stages)<=finished:
                raise BridgeError("Koharu 未报告所请求的清底阶段全部完成。")
            return
        time.sleep(.15)
    raise BridgeError("等待 Koharu 超时；请在 Koharu 活动中心检查，本次未写回。")


def cleanup(source, *, gesture=None, stopped=lambda:False):
    h,w=source.shape[:2]
    if h>3840 and h>5*w:
        raise BridgeError("Koharu 会自动切分长图，请先在 Folirina 拆成独立页面。")
    if stopped():return None
    if not _LOCK.acquire(blocking=False):
        raise BridgeError("已有一个 Koharu 原生清底任务，请等它完成。")
    try:
        client=Client()
        project,pages=_project(client)
        if pages:
            raise BridgeError("Koharu 当前项目有页面。请新建并打开 Folirina 专用空项目，不要使用原来的漫画项目。")
        if stopped():return None
        with tempfile.TemporaryDirectory(prefix="folirina-koharu-desktop-") as t:
            root=Path(t).resolve()
            staged=root/"Folirina-input.png"
            save_png(staged,source)
            _expect(client,project,[])
            imported=client.tool("import",{"paths":[str(staged)]})
            if not isinstance(imported,dict) or not isinstance(imported.get("pages"),dict):
                raise BridgeError("未能核实 Koharu 导入了哪一页。请检查临时项目。")
            added=imported["pages"].get("added",[])
            if len(added)!=1:
                raise BridgeError("Koharu 没有导入唯一页面。请检查临时项目。")
            page=_uuid(added[0])
            _expect(client,project,[page])
            before=_export(client,page,root/"before",(h,w))
            # A new lossless scratch page should be byte-identical before
            # cleanup. Never use exports from a different project or page.
            if not np.array_equal(before,source):
                raise BridgeError("Koharu 导入后的像素与输入不一致，未启动清底。")
            _expect(client,project,[page])
            if stopped():
                raise BridgeError("已取消清底。请在 Koharu 检查专用项目。")
            if gesture is None:
                stages=["detect","inpaint"]
                target={"pages":[page]}
            else:
                y,x=np.nonzero(gesture)
                x0,x1=int(x.min()),int(x.max())+1
                y0,y1=int(y.min()),int(y.max())+1
                if (x1-x0)*(y1-y0)>140000:
                    raise BridgeError("选区过大，请分两笔涂抹。")
                rect=dict(x=x0,y=y0,width=x1-x0,height=y1-y0)
                pixels=gesture[y0:y1,x0:x1].astype(np.uint8).ravel().tolist()
                stages=["inpaint"]
                target={"area":{"page":page,"area":{"rect":rect,"pixels":pixels},"prompt":None,"layer":None}}
            ticket=client.tool("run",{"target":target,"stages":stages})
            try:
                if type(ticket) not in {str,int}:raise ValueError
                run=int(ticket)
                if run<0 or str(run)!=str(ticket):raise ValueError
            except ValueError as exc:
                raise BridgeError("Koharu 运行编号不兼容，请查看活动中心。") from exc
            _wait(client,run,page,stages,stopped)
            _expect(client,project,[page])
            after=_export(client,page,root/"after",(h,w))
            changed=np.any(after!=before,axis=2)
            if gesture is not None and np.any(changed&~gesture):
                raise BridgeError("Koharu 原生笔刷越界，未写回 Folirina。")
            if stopped():
                raise BridgeError("已取消写回；请在 Koharu 检查专用项目。")
            _expect(client,project,[page])
            # Only discard the page we imported, never a project or an
            # existing user's page. If a job fails we leave it for inspection.
            client.tool("edit",{"label":"移除 Folirina 临时页","ops":[{"op":"remove_page","page":page}]})
            _expect(client,project,[])
            out=source.copy()
            out[changed]=after[changed]
            return out,changed
    finally:
        _LOCK.release()
