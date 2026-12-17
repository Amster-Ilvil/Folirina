"""Koharu desktop bridge by default; opt-in standalone backend for developers."""
from __future__ import annotations
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image, UnidentifiedImageError
from .roundtrip_composite import read
from .roundtrip_service import save_png
from .storage_paths import model_home

NAME="folirina-koharu-native" + (".exe" if sys.platform=="win32" else "")

def executable():
    explicit=os.environ.get("FOLIRINA_KOHARU_NATIVE","").strip()
    root=Path(__file__).resolve().parents[2]
    bundled=Path(getattr(sys,"_MEIPASS",root))
    candidates=[Path(explicit).expanduser()] if explicit else [
        bundled/"native"/"bin"/NAME, root/"native"/"bin"/NAME, model_home()/"native"/NAME,
    ]
    for f in candidates:
        if f.is_file() and (sys.platform=="win32" or os.access(f,os.X_OK)):
            return f.resolve()
    raise RuntimeError("未找到 Koharu 原生清底后端。需放入本平台预编译文件；不会回退到仿写清底。")

def _run(source, source_rgb, *, include_sfx=False, gesture=None, stopped=lambda:False):
    if stopped():return None
    exe=executable()
    with tempfile.TemporaryDirectory(prefix="folirina-native-koharu-") as t:
        tmp=Path(t)
        output=tmp/"clean.png"
        changed=tmp/"changed.png"
        if source is None:
            source=tmp/"plate.png"
            save_png(source,source_rgb)
        args=[str(exe),"--input",str(source),"--output",str(output),
              "--changed",str(changed),"--project",str(tmp/"page.khr")]
        if include_sfx:args.append("--include-sfx")
        if gesture is not None:
            save_png(tmp/"gesture.png",gesture.astype(np.uint8)*255)
            args.extend(["--mask",str(tmp/"gesture.png")])
        with (tmp/"backend.log").open("w+b") as log:
            proc=subprocess.Popen(args,cwd=tmp,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
            limit=time.monotonic()+1200
            try:
                while proc.poll() is None:
                    if stopped():return None
                    if time.monotonic()>limit:raise RuntimeError("Koharu 原生清底超时")
                    time.sleep(.15)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
            if proc.returncode:
                log.seek(max(0,log.seek(0,2)-2000))
                detail=log.read(2000).decode("utf-8","replace").strip()
                raise RuntimeError(f"Koharu 原生清底失败（{proc.returncode}）：{detail}")
        if stopped():return None
        try:
            with Image.open(changed) as mask:
                if mask.format!="PNG" or mask.mode!="L" or mask.size!=source_rgb.shape[:2][::-1]:
                    raise ValueError("Koharu 原生蒙版格式或尺寸不匹配")
                values=np.array(mask)
            if np.any((values!=0)&(values!=255)):raise ValueError("Koharu 原生蒙版不是二值图")
            with Image.open(output) as result:
                if result.format!="PNG" or result.size!=source_rgb.shape[:2][::-1] or result.mode not in {"RGB","RGBA"}:
                    raise ValueError("Koharu 原生清底图格式或尺寸不匹配")
                if result.mode=="RGBA" and result.getchannel("A").getextrema()!=(255,255):
                    raise ValueError("Koharu 原生清底图含透明像素")
                filled=np.asarray(result.convert("RGB"))
        except (OSError,UnidentifiedImageError) as exc:
            raise RuntimeError("Koharu 原生后端没有生成可读结果。") from exc
        scope=values>0
        if gesture is not None and np.any(scope & ~gesture):
            raise ValueError("Koharu 原生笔刷返回超出涂抹范围")
        out=source_rgb.copy()
        out[scope]=filled[scope]
        return out,scope

def automatic(source, *, include_sfx, stopped=lambda:False):
    source=Path(source).resolve()
    source_rgb=read(source)
    if os.environ.get("FOLIRINA_KOHARU_NATIVE","").strip():
        return _run(source,source_rgb,include_sfx=include_sfx,stopped=stopped)
    from .koharu_desktop_bridge import cleanup
    return cleanup(source_rgb,stopped=stopped)

def brush(plate, gesture, *, stopped=lambda:False):
    if gesture.dtype!=bool or gesture.shape!=plate.shape[:2] or not gesture.any():
        raise ValueError("Koharu 原生笔刷范围无效")
    if os.environ.get("FOLIRINA_KOHARU_NATIVE","").strip():
        return _run(None,plate,gesture=gesture,stopped=stopped)
    from .koharu_desktop_bridge import cleanup
    return cleanup(plate,gesture=gesture,stopped=stopped)
