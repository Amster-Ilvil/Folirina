#!/usr/bin/env python3
"""Deterministic white-facing benchmark for an installed Folirina checkout.

Run with PYTHONPATH=src in that checkout. Requires OpenCV, NumPy, Pillow and
system Noto CJK (SC index 2). No font files or private images are distributed.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from io import BytesIO
import inspect
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from manga_hd_transfer.roundtrip_lettering_defaults import opaque_white_faces

N = 352


@dataclass
class Example:
    name: str
    donor: np.ndarray
    face: np.ndarray
    ink: np.ndarray
    blocked: np.ndarray | None = None
    regions: tuple[dict, ...] = ()


def make_font(root, family, weight, size):
    file = root / f'Noto{family}CJK-{weight}.ttc'
    if not file.is_file():
        raise SystemExit(f'Install system Noto CJK Sans/Serif first; missing {file}')
    return ImageFont.truetype(str(file), size, index=2)


def centered(draw, text, font, y_shift=0):
    l, t, r, b = draw.textbbox((0, 0), text, font=font)
    return ((N - (r - l)) / 2 - l, (N - (b - t)) / 2 - t + y_shift)


def jpeg(im, quality):
    handle = BytesIO()
    im.save(handle, format='JPEG', quality=quality, subsampling=2)
    handle.seek(0)
    with Image.open(handle) as decoded:
        return decoded.convert('RGB')


def synth(root, name, text, family, weight, size, stroke, angle=0,
          quality=0, touching=False, panel=None, blocked=False,
          thin_face=0):
    f = make_font(root, family, weight, size)
    donor = Image.new('RGB', (N, N), 'white')
    core = Image.new('L', (N, N))
    ink = Image.new('L', (N, N))
    d, c, k = map(ImageDraw.Draw, (donor, core, ink))
    glyphs = [(centered(d, text, f), text)]
    if touching:
        # Overlap outlined ink silhouettes while keeping the positive face
        # mask disjoint where possible; this is independently measured below.
        a, b = text
        adv = int(f.getlength(a))
        inset = 2 * stroke + size // 10
        (x, y) = centered(d, text, f)
        glyphs = [((x + inset / 2, y), a), ((x + adv - inset / 2, y), b)]
    if panel == 'ellipse':
        d.ellipse((43, 72, 309, 280), outline='black', width=3)
        k.ellipse((43, 72, 309, 280), outline=255, width=3)
    if panel == 'rectangle':
        d.rectangle((54, 86, 298, 266), outline='black', width=3)
        k.rectangle((54, 86, 298, 266), outline=255, width=3)
    if panel == 'small':
        d.rectangle((N//2-27, N//2-21, N//2+27, N//2+21), outline='black', width=3)
        k.rectangle((N//2-27, N//2-21, N//2+27, N//2+21), outline=255, width=3)
    if panel == 'divider':
        d.line((32, N // 2, 320, N // 2), fill='black', width=3)
        k.line((32, N // 2, 320, N // 2), fill=255, width=3)
        glyphs = []
    for pt, glyph in glyphs:
        if stroke:
            # Stroke and face source are rendered independently. Render all
            # outline silhouettes first so overlapping contour strokes don't
            # erase a neighboring face.
            d.text(pt, glyph, 'black', font=f, stroke_width=stroke + thin_face)
            k.text(pt, glyph, 255, font=f, stroke_width=stroke + thin_face)
            c.text(pt, glyph, 255, font=f, stroke_width=thin_face)
        else:
            d.text(pt, glyph, 'black', font=f)
            k.text(pt, glyph, 255, font=f)
    if stroke:
        donor.paste('white', (0, 0, N, N), core)
    if angle:
        donor = donor.rotate(angle, Image.Resampling.BICUBIC, fillcolor='white')
        core = core.rotate(angle, Image.Resampling.BICUBIC)
        ink = ink.rotate(angle, Image.Resampling.BICUBIC)
    if quality:
        donor = jpeg(donor, quality)
    # Ground-truth ink is the outlined glyph silhouette minus face pixels;
    # don't score subpixel transitions as interior, especially for JPEG.
    core_a = np.array(core)
    facemask = core_a >= 248
    ink_mask = (np.array(ink) >= 245) & (core_a <= 10)
    forbid = None
    if blocked:
        forbid = np.zeros_like(facemask)
        forbid[N//2:, :] = True
        facemask &= ~forbid
    return Example(name, np.asarray(donor), facemask, ink_mask, forbid)


def corpus(root):
    # Unlike hand-picked problem glyphs this samples stroke density, multiple
    # radicals, enclosed counters, and contrasting serif/sans geometry.
    common = ('叮', '咚', '走', '扭', '嘩', '聽', '龍', '鬱', '國', '口', '!', 'ぬ')
    for n, text in enumerate(common):
        for fam, weight in (('Sans', 'Bold'), ('Serif', 'Bold')):
            yield synth(root, f'{fam}/{weight}/{text}/64-px', text, fam, weight, 64, 3)
        yield synth(root, f'Sans/Bold/{text}/38-px-JPEG', text, 'Sans', 'Bold', 38, 2,
                    angle=(-12, 0, 16)[n % 3], quality=64)
    for text in ('走', '扭', '嘩', '龍', '國', '!'):
        for size, stroke, angle, quality in ((22, 1, 0, 0), (95, 7, 22, 84), (151, 11, -27, 0)):
            yield synth(root, f'Serif/Regular/{text}/{size}-px-{stroke}-outline',
                        text, 'Serif', 'Regular', size, stroke, angle, quality)
        yield synth(root, f'Sans/Bold/{text}/38-px-wide-face', text, 'Sans', 'Bold', 38, 2,
                    angle=12, quality=85, thin_face=1)
    for text in ('叮咚', '扭轉', '國龍', '聽鬱'):
        yield synth(root, f'Sans/Bold/{text}/touching', text, 'Sans', 'Bold', 64, 4, -15,
                    quality=78, touching=True)
    yield synth(root, 'explicitly-blocked-half', '叮', 'Sans', 'Bold', 72, 3,
                blocked=True)
    for text in common[:-1]:
        yield synth(root, f'negative/solid-bold/{text}', text, 'Sans', 'Bold', 86, 0)
    for panel in ('ellipse', 'rectangle', 'small', 'divider'):
        for text in ('中', '口'):
            yield synth(root, f'negative/{panel}/{text}', text, 'Sans', 'Bold',
                        24 if panel == 'small' else 44, 0, quality=78, panel=panel)


def guided_panel_corpus(root):
    """Geometry track with independent mock source-page polygons (Koharu)."""
    for panel, (x0,y0,x1,y1) in {
        'ellipse': (43,72,309,280),
        'rectangle': (54,86,298,266),
        'small': (N//2-27,N//2-21,N//2+27,N//2+21),
    }.items():
        # Small registration mismatch is deliberate; it is not the donor
        # border's own mask and cannot directly reveal which pixels to fill.
        if panel == 'ellipse':
            points = cv.ellipse2Poly(((x0+x1)//2+2, (y0+y1)//2-1),
                                     ((x1-x0)//2, (y1-y0)//2), 0, 0, 360, 10)
            outline = points.tolist()
        else:
            outline = [[x0+2,y0-1],[x1+2,y0-1],[x1+2,y1-1],[x0+2,y1-1]]
        region = {'id': f'fixture-{panel}', 'export_outline': outline,
                  'bbox_xyxy': [x0-2, y0-2, x1+3, y1+3], 'export_kind': 'koharu_bubble'}
        for text, stroke in (('中', 0), ('口', 0), ('叮', 2), ('咚', 2)):
            ex = synth(root, f'guide/{panel}/{text}/{stroke}', text, 'Sans', 'Bold',
                       30 if panel == 'small' else 58, stroke, quality=78, panel=panel)
            ex.regions = (region,)
            yield ex


def huge_corpus(root):
    """True font outlines scaled beyond both prior hard-coded area caps."""
    for text, family, quality in (('口', 'Serif', 0), ('扭', 'Sans', 82),
                                  ('樹', 'Sans', 0), ('叮咚', 'Serif', 90)):
        ex = synth(root, f'huge/{family}/{text}', text, family, 'Bold',
                   114, 5, angle=12, touching=(len(text)>1))
        scale = 4
        ex.donor = cv.resize(ex.donor,None,fx=scale,fy=scale,interpolation=cv.INTER_LINEAR)
        if quality:
            ex.donor = np.asarray(jpeg(Image.fromarray(ex.donor), quality))
        ex.face = cv.resize(ex.face.astype(np.uint8),None,fx=scale,fy=scale,
                            interpolation=cv.INTER_NEAREST).astype(bool)
        # Ignore the magnified transition strip when assessing backing bleed.
        near = cv.dilate(ex.face.astype(np.uint8), np.ones((2*scale+1,2*scale+1),np.uint8))
        ex.ink = (cv.resize(ex.ink.astype(np.uint8),None,fx=scale,fy=scale,
                            interpolation=cv.INTER_NEAREST) | near).astype(bool)
        yield ex


def predict(ex):
    kwargs = {}
    if ex.regions and 'containers' in inspect.signature(opaque_white_faces).parameters:
        from manga_hd_transfer.roundtrip_lettering_topology import source_containers
        kwargs['containers'] = source_containers(ex.regions)
    return np.asarray(opaque_white_faces(ex.donor, blocked=ex.blocked, **kwargs), dtype=bool)


def evaluate(ex, result):
    expected_n = int(ex.face.sum())
    hits = int((ex.face & result).sum())
    # Existing dark donor strokes are not false positives: backing masks are
    # under source ink. Count erroneous visible paper only beyond a 2-px
    # tolerance around the known true face (antialias and lossy compression).
    expected_near = cv.dilate(ex.face.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    bad = result & ~expected_near & ~ex.ink
    bleed = int(bad.sum())
    forbidden = 0 if ex.blocked is None else int((result & ex.blocked).sum())
    recall = hits / expected_n if expected_n else None
    is_positive = expected_n > 0
    passes = (recall >= .9 and bleed <= max(8, .05 * expected_n)
              if is_positive else not result.any()) and not forbidden
    return {'name': ex.name, 'expected': expected_n, 'found': int(result.sum()),
            'recall': recall, 'bleed': bleed, 'forbidden': forbidden, 'pass': bool(passes)}


def make_contact_sheet(examples, font_root, destination):
    """Export target/prediction/difference overlays, not a rendered page."""
    label_font = make_font(font_root, 'Sans', 'Regular', 14)
    keys = [('Target', (50, 161, 85)), ('Detected', (49, 117, 187)), ('Difference', (202, 55, 46))]
    width = 332
    tile_h = 116
    sheet = Image.new('RGB', (width * 3, 33 + tile_h * ((len(examples) + 2)//3)), (241, 244, 247))
    draw = ImageDraw.Draw(sheet)
    for n, (title, color) in enumerate(keys):
        draw.text((8 + n*120, 5), title, font=label_font, fill=color)
    for n, (ex, result, row) in enumerate(examples):
        col, row_index = n % 3, n // 3
        x, y = col * width, 30 + row_index * tile_h
        draw.text((x + 4, y), ex.name, font=label_font, fill=(20, 26, 32))
        base = ex.donor.copy()
        pred = ex.donor.copy()
        delta = ex.donor.copy()
        base[ex.face] = keys[0][1]
        # The backing goes beneath donor ink; leave those black pixels visible.
        pred[result & ~ex.ink] = keys[1][1]
        delta[ex.face & ~result] = keys[2][1]
        tolerance = cv.dilate(ex.face.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        delta[result & ~tolerance & ~ex.ink] = (218, 149, 22)
        nonwhite = np.any(ex.donor < 210, axis=2)
        ys, xs = np.where(nonwhite | result | ex.face)
        if len(xs):
            x0, x1 = max(0, int(xs.min())-8), int(xs.max())+9
            y0, y1 = max(0, int(ys.min())-8), int(ys.max())+9
            for j, arr in enumerate((base, pred, delta)):
                img = Image.fromarray(arr[y0:y1, x0:x1])
                img.thumbnail((100, 88), Image.Resampling.LANCZOS)
                sheet.paste(img, (x + 4 + j*108 + (100-img.width)//2, y + 22))
    sheet.save(destination)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--font-root', type=Path, default=Path('/usr/share/fonts/opentype/noto'))
    p.add_argument('--json', type=Path, help='write reproducible metrics (not assets)')
    p.add_argument('--strict', action='store_true', help='exit 1 on any failure')
    p.add_argument('--preview', type=Path, help='optional PNG of representative failure/pass overlays')
    p.add_argument('--track', choices=('original','guided','huge'), default='original')
    args = p.parse_args()
    generator = {'original': corpus, 'guided': guided_panel_corpus, 'huge': huge_corpus}[args.track]
    evaluated = [(example, predict(example)) for example in generator(args.font_root)]
    rows = [evaluate(example, prediction) for example, prediction in evaluated]
    if args.preview:
        indices = (0, 3, 11, 18, 30, 38, 46, 60, 61, 63, 78, 80) if args.track == 'original' else range(len(rows))
        make_contact_sheet([(*evaluated[i], rows[i]) for i in indices], args.font_root, args.preview)
    for k, title in ((True, 'positive'), (False, 'negative')):
        examples = [r for r in rows if (r['recall'] is not None) == k]
        good = sum(r['pass'] for r in examples)
        print(f'{title}: {good}/{len(examples)} pass')
        if k:
            print(f"  macro face recall: {100*np.mean([r['recall'] for r in examples]):.2f}%")
    for row in rows:
        if not row['pass']:
            rec = f"{row['recall']:.1%}" if row['recall'] is not None else '-'
            print(f"FAIL {row['name']}: recall={rec}, bleed={row['bleed']}, found={row['found']}")
    if args.json:
        args.json.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n')
    return int(args.strict and not all(r['pass'] for r in rows))


if __name__ == '__main__':
    raise SystemExit(main())
