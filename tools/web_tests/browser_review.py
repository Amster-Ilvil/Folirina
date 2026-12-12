"""Optional real Chromium Web Lite smoke test, using only two generated line drawings.
Requires Playwright, Pillow and a Chromium executable (set CHROME_PATH if needed).
Run: python tools/web_tests/browser_review.py
"""
import functools
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
import zipfile
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

from PIL import Image, ImageDraw
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[2]


def workspace(path):
    manifest = {"format": "folirina-web-lite", "version": 1, "index": 0, "pairs": []}
    with zipfile.ZipFile(path, "w") as out:
        for role, offset in [("source", 0), ("target", 22)]:
            image = Image.new("RGB", (420, 360), "white")
            draw = ImageDraw.Draw(image)
            draw.rectangle((15, 18, 400, 341), outline="black", width=3)
            draw.line((180 + offset, 120, 180 + offset, 225), fill="black", width=6)
            draw.line((160 + offset, 165, 194 + offset, 165), fill="black", width=4)
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            rows = []
            for page in range(2):
                name = f"{role}/{page:04d}.png"
                out.writestr(name, buf.getvalue())
                rows.append({"path": name, "name": f"page{page}.png"})
            manifest[role + "s"] = rows
        manifest["pairs"] = [{"src": i, "tgt": i, "affine": [1, 0, 0, 1, 0, 0], "edits": []} for i in range(2)]
        out.writestr("project.json", json.dumps(manifest))


class Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def verify(page, origin, fixture):
    page.goto(origin)
    page.locator("#projectInput").set_input_files(fixture)
    overlay = page.locator("#overlayCanvas")
    expect(overlay).to_be_visible()
    page.on("dialog", lambda dlg: dlg.dismiss())
    expect(page.locator("#applyReview")).to_be_disabled()

    def stroke(tool, start, end, size):
        page.locator("#brushSizeNumber").fill(str(size))
        page.locator("#brushSizeNumber").press("Tab")
        page.locator(f'[data-tool="{tool}"]').click()
        overlay.scroll_into_view_if_needed()
        box = overlay.bounding_box()
        def xy(point):
            return (box["x"] + point[0] * box["width"] / 420, box["y"] + point[1] * box["height"] / 360)
        page.mouse.move(*xy(start)); page.mouse.down()
        page.mouse.move(*xy(end), steps=5); page.mouse.up()

    stroke("mask-inspect", (192, 118), (192, 226), 95)
    stroke("mask-source-add", (173, 153), (176, 153), 10)
    stroke("mask-target-add", (209, 184), (210, 184), 10)
    expect(page.locator("#reviewStatus")).to_contain_text("2 笔")
    for lang, text in [("en", "2 pending strokes"), ("ja", "2 件"), ("zh-CN", "2 笔")]:
        page.select_option("#language", lang)
        expect(page.locator("#reviewStatus")).to_contain_text(text)
        expect(page.locator("#applyReview")).to_be_disabled()
    # Dispatch through shipped controls: touching Preview is NOT an immediate approval.
    assert page.evaluate("()=>{document.querySelector('#previewReview').click();return document.querySelector('#applyReview').disabled}")
    expect(page.locator("#applyReview")).to_be_enabled()
    page.locator("#previewReview").focus();page.keyboard.press("Control+z")
    expect(page.locator("#applyReview")).to_be_disabled()
    expect(page.locator("#reviewStatus")).to_contain_text("1 笔")
    page.keyboard.press("Control+Shift+z")
    expect(page.locator("#reviewStatus")).to_contain_text("2 笔")
    page.locator("#nextPage").click()
    expect(page.locator("#pagePosition")).to_have_text("1 / 2")
    expect(page.locator("#reviewStatus")).to_contain_text("2 笔")
    # Zoom then pan with the real drawing surface, without changing the draft.
    page.locator("#zoomPercent").fill("300");page.locator("#zoomPercent").press("Tab")
    page.locator('[data-tool="pan"]').click()
    sc = page.locator("#canvasScroller")
    sc.scroll_into_view_if_needed()
    sc.evaluate("e=>{e.scrollLeft=200;e.scrollTop=150}")
    before = sc.evaluate("e=>[e.scrollLeft,e.scrollTop]")
    r=sc.bounding_box(); x,y=r["x"]+r["width"]/2,r["y"]+r["height"]/2
    page.mouse.move(x,y);page.mouse.down();page.mouse.move(x+32,y+20,steps=3);page.mouse.up()
    after = sc.evaluate("e=>[e.scrollLeft,e.scrollTop]")
    assert before != after and after[0] < before[0], (before,after)
    expect(page.locator("#reviewStatus")).to_contain_text("2 笔")
    expect(page.locator("#editCount")).to_have_text("0 次编辑")
    for width in [320, 390, 768, 850, 851, 1024, 1440]:
        page.set_viewport_size({"width": width, "height": 850})
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), width


def verify_languages(page, origin, fixture):
    page.goto(origin)
    page.locator("#projectInput").set_input_files(fixture)
    expect(page.locator("#overlayCanvas")).to_be_visible()
    page.evaluate("""() => {
        window.firstRow = document.querySelector('.page-row')
        window.firstOption = document.querySelector('#sourceSelect').options[1]
    }""")
    page.locator("#nextPage").click()
    expect(page.locator("#pagePosition")).to_have_text("2 / 2")
    assert page.evaluate("""() => firstRow === document.querySelector('.page-row')
        && firstOption === document.querySelector('#sourceSelect').options[1]""")
    page.locator("#focusMode").click()
    expect(page.locator("#materials")).to_be_hidden()
    page.keyboard.press("Escape")
    expect(page.locator("#materials")).to_be_visible()
    page.locator('[data-panel="export"]').click()
    page.select_option("#deliveryFormat", "webp")
    for lang, label in [("en", "Open project"), ("zh-CN", "打开工作区"), ("ja", "開く")]:
        page.select_option("#language", lang)
        expect(page.locator("html")).to_have_attribute("lang", lang)
        expect(page.locator("#openProject")).to_have_text(label)
        expect(page.locator("#pagePosition")).to_have_text("2 / 2")
        expect(page.locator("#deliveryFormat")).to_have_value("webp")
        expect(page.locator("#exportPage")).to_contain_text("WEBP")
        for width in [320, 390, 768, 850, 851, 1024, 1440]:
            page.set_viewport_size({"width": width, "height": 850})
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), (lang, width)
    page.select_option("#deliveryFormat", "png")
    with page.expect_download() as exported:
        page.locator("#exportAll").click()
    with zipfile.ZipFile(exported.value.path()) as book, zipfile.ZipFile(fixture) as source:
        entries = sorted(n for n in book.namelist() if n.endswith(".png"))
        assert len(entries) == 2
        for i, name in enumerate(entries):
            image = Image.open(io.BytesIO(book.read(name))).convert("RGB")
            original = Image.open(io.BytesIO(source.read(f"target/{i:04d}.png")))
            assert image.size == original.size and image.tobytes() == original.tobytes()
    page.reload()
    expect(page.locator("#language")).to_have_value("ja")
    expect(page.locator("#openProject")).to_have_text("開く")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        fixture = Path(tmp) / "test.zip"
        workspace(fixture)
        with ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=ROOT/"docs")) as srv:
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                with sync_playwright() as pw:
                    chrome = os.environ.get("CHROME_PATH") or shutil.which("chromium") or shutil.which("google-chrome")
                    browser = pw.chromium.launch(executable_path=chrome, headless=True)
                    ctx=browser.new_context(viewport={"width": 1280, "height": 850}, service_workers="block")
                    page=ctx.new_page()
                    errors=[]
                    page.on("pageerror", lambda error:errors.append(str(error)))
                    origin=f"http://127.0.0.1:{srv.server_port}/"
                    ctx.route("**/*", lambda route:route.continue_() if route.request.url.startswith(origin) else route.abort())
                    verify(page,origin,fixture)
                    fresh = ctx.new_page()
                    fresh.on("pageerror", lambda error: errors.append(str(error)))
                    fresh.on("dialog", lambda d: d.accept())
                    verify_languages(fresh,origin,fixture)
                    assert not errors,errors
                    browser.close()
            finally:
                srv.shutdown()
    print("PASS: preview receipt/undo-redo, draft guards, read-only pan, three languages, seven viewport widths, focus, page reuse, lossless ZIP")
