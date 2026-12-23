"""An RGB translation reference; never a paste-mask or a workspace input."""
from __future__ import annotations

from pathlib import Path
import tempfile

import cv2 as cv
import numpy as np
from PIL import Image

from .roundtrip_geometry import bounds
from .roundtrip_focus import area, cover

SECTION = '09_白底翻译图'
PROMPT = """保留整页画布、比例、分格及各段原位置。翻译日文，输出同一整页白底图。
红色角标标记的是开放浮字或拟声词，不是气泡框。删掉角标，译字沿原有斜排、倾角和方向放在原位置，严禁增加气泡、边框、背景方块或阴影。原有气泡和文本框只保留已有边线，不重画或移动。不要把原画补到白色空白中。
没有角标的字也要翻译；是否有框以原图为准，不能自行加框。不要裁切、旋转或重排。
"""


def open_region(r):
    return (not r.get('focus_review') and not r.get('export_outline')
            and r.get('export_kind') in ('tight_text','tight_sfx')
            and r.get('label') not in ('manual','manual_blank'))


def guide_region_kind(source, r):
    """Classify translation hints only; no changes to export or paste geometry."""
    if r.get('focus_review'):
        return 'review'
    outline=r.get('export_outline')
    if outline:
        poly=np.asarray(outline,np.int32)
        _,_,w,h=cv.boundingRect(poly)
        vertices=cv.approxPolyDP(poly,.035*cv.arcLength(poly,True),True).reshape(-1,2)
        if len(vertices)==4 and cv.isContourConvex(vertices) and cv.contourArea(poly)>=.88*w*h:
            edges=(np.roll(vertices,-1,axis=0)-vertices).astype(np.float32)
            norms=np.maximum(1,np.linalg.norm(edges,axis=1))
            unit=edges/norms[:,None]
            if np.max(np.abs(np.sum(unit*np.roll(unit,-1,axis=0),axis=1)))<=.20:
                return 'textbox'
        return 'bubble'
    if open_region(r):
        h,w=source.shape[:2]
        x,y,u,v=r['bbox_xyxy']
        # Small isolated lower-margin labels may be printed page numbers.
        # Do not give them automatic open-dialogue instructions.
        if (r.get('label')=='text' and y>=.90*h and v-y<=.025*h and u-x<=.095*w and v+12<h
                and np.mean(source[v+8:h:3,max(0,x-30):min(w,u+30):3].min(axis=2)>233)>=.98):
            return 'margin'
        return 'open'
    return 'review'


def _corners(box, occupied, *, arm, thick):
    """Reserve isolated L marks; no overlays on any original exported pixels."""
    x,y,u,v=box
    h,w=occupied.shape
    result=[]
    for px,py,sx,sy in ((x,y,1,1),(u-1,y,-1,1),(x,v-1,1,-1),(u-1,v-1,-1,-1)):
        for gap in (4,8,13,20):
            # At very narrow gutters also try a one-axis position.
            options=((gap,gap),(gap,0),(0,gap))
            for gx,gy in options:
                a,b=px-sx*gx,py-sy*gy
                e,f=a+sx*arm,b+sy*arm
                l,t,r,d=min(a,e)-thick,min(b,f)-thick,max(a,e)+thick+1,max(b,f)+thick+1
                if min(l,t)<0 or r>w or d>h:
                    continue
                stamp=np.zeros((d-t,r-l),np.uint8)
                cv.line(stamp,(a-l,b-t),(e-l,b-t),1,thick)
                cv.line(stamp,(a-l,b-t),(a-l,f-t),1,thick)
                if np.any(occupied[t:d,l:r] & (stamp!=0)):
                    continue
                result.append(((l,t,r,d),stamp!=0))
                # Reserve immediately to avoid doubled strokes.
                occupied[t:d,l:r]|=stamp!=0
                break
            else:
                continue
            break
    return result


def render_guide(src, coverage, regions, *, marked_only=None):
    h,w=coverage.shape
    canvas=np.full_like(src,255);canvas[coverage]=src[coverage]
    occupied=cv.dilate(np.uint8(coverage),np.ones((5,5),np.uint8))!=0
    outlines=np.zeros((h,w),np.uint8)
    for r in regions:
        if r.get('export_outline') and not r.get('focus_review'):
            cv.fillPoly(outlines,[np.asarray(r['export_outline'],np.int32)],1)
    marked=[]; skipped=[]
    arm=max(7,min(15,round(min(w,h)*.008)))
    thick=max(2,min(4,round(min(w,h)*.002)))
    eligible=[]
    for r in regions:
        typ=guide_region_kind(src,r)
        if typ!='open' and not (typ=='margin' and marked_only is not None and r['id'] in marked_only):
            continue
        box=bounds(r.get('shape',r['bbox_xyxy']))
        a,b,c,d=box
        if np.mean(outlines[b:d,a:c])>.15:
            skipped.append(r['id']);continue
        eligible.append((r,box))
    # Overlaid Koharu text/SFX proposals often describe the same lettering.
    # One set of red corners for the union, rather than a frame per detection.
    groups=list(range(len(eligible)))
    def find(i):
        while groups[i]!=i:
            i=groups[i]
        return i
    for i,(_, first) in enumerate(eligible):
        for j,(_, second) in enumerate(eligible[:i]):
            if cover(first,second)>=max(1,.20*min(area(first),area(second))):
                groups[find(i)]=find(j)
    united={}
    for i,(r,_) in enumerate(eligible):
        united.setdefault(find(i),[]).append(r)
    for group in united.values():
        if marked_only is not None and not any(r['id'] in marked_only for r in group):
            continue
        z=list(zip(*(r['gemini_context_bbox_xyxy'] for r in group)))
        box=(min(z[0]),min(z[1]),max(z[2]),max(z[3]))
        # Only commit markings if the target can be identified by two corners.
        work=occupied.copy()
        stamps=_corners(box,work,arm=arm,thick=thick)
        if len(stamps)<2:
            skipped.extend(r['id'] for r in group);continue
        occupied=work
        for (x,y,u,v),stamp in stamps:
            canvas[y:v,x:u][stamp]=(238,28,39)
        marked.append(group[0]['id'])
    assert np.array_equal(canvas[coverage],src[coverage])
    return canvas, marked, skipped


def export_guide(source, data, root, *, marked_only=None, overwrite=True, from_regions=False):
    from . import roundtrip_service as service
    from .roundtrip_whole_area import verify_export
    source=Path(source)
    if service.sha(source)!=data.get('source_sha256'):
        raise ValueError('原图已改变，请先重新检测或更新文字框。')
    src=service.read(source)
    protected={source.resolve()}
    if from_regions:
        if src.shape[:2]!=(data['height'],data['width']) or not data['regions']:
            raise ValueError('当前页没有可导出的文字框，或原图尺寸与框不符。')
        coverage=service.export_coverage(src,data)
    else:
        base=service.workspace_path(root,Path('01_透明导出')/(source.stem+'.png'))
        manifest=service.workspace_sidecar(root,base)
        protected.update((base,manifest))
        coverage, png_hash, manifest_hash=verify_export(src,data,base,manifest)
    if marked_only is not None:
        marked_only=set(marked_only)
        ids={r['id'] for r in data['regions'] if open_region(r)}
        if not marked_only or not marked_only<=ids:
            raise ValueError('请从本页已导出的开放字区域选择角标。')
    canvas, marked, skipped=render_guide(src,coverage,data['regions'],marked_only=marked_only)
    from collections import Counter
    types=Counter(guide_region_kind(src,r) for r in data['regions'])
    labels={'textbox':'矩形文本框','bubble':'气泡','margin':'疑似页码'}
    h,w=coverage.shape
    parts=[]
    for kind,name in labels.items():
        coords=[r['bbox_xyxy'] for r in data['regions'] if guide_region_kind(src,r)==kind]
        if coords:
            where='、'.join(f'{(x+u)*50/w:.0f}% / {(y+v)*50/h:.0f}%' for x,y,u,v in coords[:12])
            parts.append(f'{name}：{where}')
    detail=('\n原图区域提示（横向 / 纵向均从左上角计算）：'+'；'.join(parts)+'。疑似页码请照原样保留。\n' if parts else '')
    if marked_only is not None and marked:
        selected=[r for r in data['regions'] if r['id'] in marked]
        h,w=coverage.shape
        locations=[f"横向 {(r['bbox_xyxy'][0]+r['bbox_xyxy'][2])*50/w:.0f}%，纵向 {(r['bbox_xyxy'][1]+r['bbox_xyxy'][3])*50/h:.0f}%"
                   for r in selected]
        detail+='\n重点核对红色角标处的开放文字：'+'；'.join(locations)+'（位置从画布左上角算起）。这些位置必须保留原来的斜排、方向和位置，完全不加框。\n'
    dest=service.workspace_path(root,Path(SECTION)/(source.stem+'.png'))
    notes=service.workspace_path(root,Path(SECTION)/(source.stem+'-翻译说明.txt'))
    folder=dest.parent
    if any(p.is_symlink() for p in (folder,dest,notes)):
        raise ValueError('白底参考目录及文件不能用链接代替。')
    if dest.resolve() in protected or notes.resolve() in protected:
        raise ValueError('白底参考不能覆盖原件。')
    if not overwrite and (dest.exists() or notes.exists()):
        raise FileExistsError('已有白底图或翻译说明，未覆盖。')
    if any(p.exists() and not p.is_file() for p in (dest,notes)):
        raise ValueError('同名白底图或说明不是普通文件，未覆盖。')
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.guide-',dir=dest.parent) as cache:
        out=Path(cache)/'page.png'; instruction=Path(cache)/'prompt.txt'
        Image.fromarray(canvas).save(out)
        instruction.write_text(PROMPT+detail,encoding='utf-8')
        if (service.sha(source)!=data['source_sha256'] or not from_regions and
                (service.sha(base)!=png_hash or service.sha(manifest)!=manifest_hash)):
            raise ValueError('处理时原图或透明导出已改变，未保存。')
        if not overwrite and (dest.exists() or notes.exists()):
            raise FileExistsError('已有白底图或翻译说明，未覆盖。')
        notes.parent.mkdir(parents=True,exist_ok=True)
        replaced=dest.is_file()
        instruction.replace(notes);out.replace(dest)
    return {'guide_path':dest,'guide_prompt':notes,'guide_marked':marked,'guide_skipped':skipped,'guide_type_counts':dict(types),'guide_replaced':replaced}


class RedrawnOutline(ValueError):
    pass


def added_outline(source, returned, box, *, allowed=None, return_contour=False, include_existing=False):
    """Find a newly drawn closed dark ring around independent lettering.

    Compare the line itself to original art in the same registered pixels;
    neither a lone round glyph nor existing borders are evidence.
    """
    h,w=source.shape[:2]
    a,b,c,d=box
    if min(c-a,d-b)<12 or source.shape!=returned.shape:
        return False
    mx=min(240,max(24,round((c-a)*1.8)))
    my=min(240,max(24,round((d-b)*2.0)))
    x,y,u,v=max(0,a-mx),max(0,b-my),min(w,c+mx),min(h,d+my)
    gray=lambda image: cv.cvtColor(image[y:v,x:u],cv.COLOR_RGB2GRAY)
    original,donor=gray(source),gray(returned)
    dark=np.uint8(donor<142)
    closed=cv.morphologyEx(dark,cv.MORPH_CLOSE,np.ones((3,3),np.uint8))
    contours, tree=cv.findContours(closed,cv.RETR_TREE,cv.CHAIN_APPROX_SIMPLE)
    if tree is None:
        return False
    # Already matching black artwork is protected even on colored backgrounds.
    near=cv.dilate(np.uint8(original<142),np.ones((5,5),np.uint8))!=0
    for j, ring in enumerate(contours):
        child=tree[0,j,2]
        if child<0:
            continue
        size=cv.contourArea(ring)
        if size<max(180,.23*(c-a)*(d-b)) or size>12*(c-a)*(d-b):
            continue
        rx,ry,rw,rh=cv.boundingRect(ring)
        if rw<18 or rh<18 or rw/rh>8 or rh/rw>8:
            continue
        cx,cy=(a+c)//2-x,(b+d)//2-y
        if cv.pointPolygonTest(ring,(cx,cy),False)<0:
            continue
        if return_contour:
            # A newly generated container should surround the source text
            # scope, not the hollow lettering glyph that occupies the scope.
            if (rw<.95*(c-a) or rh<.95*(d-b)
                    or size<1.10*(c-a)*(d-b)):
                continue

        # Isolate the largest enclosed white area, not a hole in an individual glyph.
        holes=[]
        while child>=0:
            holes.append(contours[child]);child=tree[0,child,0]
        inner=max(holes,key=cv.contourArea)
        if cv.contourArea(inner)<.58*size:
            continue
        interior=np.zeros_like(dark);cv.fillPoly(interior,[inner],1)
        inside=cv.erode(interior,np.ones((5,5),np.uint8))!=0
        _,_,glyphs,_=cv.connectedComponentsWithStats(np.uint8((dark!=0)&inside))
        glyph_area=glyphs[1:,cv.CC_STAT_AREA]
        independent=(glyph_area>=8)
        fused=np.any((glyph_area>=35)&(glyphs[1:,cv.CC_STAT_WIDTH]>=10)
                     &(glyphs[1:,cv.CC_STAT_HEIGHT]>=7))
        if (independent.sum()<2 and not fused) or glyph_area[independent].sum()<24:
            continue
        edge=np.zeros_like(dark);cv.drawContours(edge,[ring],-1,1,3)
        line=(edge!=0)&(dark!=0)
        if allowed is not None:
            line &= allowed[y:v,x:u]
        if line.sum()<30:
            continue
        close=np.mean(near[line])
        if return_contour and include_existing and close>=.75:
            # An open-text proposal may be the inside lettering of an
            # unrecognized small speech balloon. Verify the matching source
            # border rather than requiring that it was newly hallucinated.
            ys,xs=np.nonzero(line)
            angles=np.arctan2(ys-(ry+rh/2),xs-(rx+rw/2))
            sectors=np.floor((angles+np.pi)*8/(2*np.pi)).astype(int)%8
            consistent=sum(np.count_nonzero(sectors==k)>=5 and
                           np.mean(near[ys[sectors==k],xs[sectors==k]])>=.55
                           for k in range(8))
            if consistent>=5:
                return ring.reshape(-1,2)+[x,y]
        if close<.46:
            return ring.reshape(-1,2)+[x,y] if return_contour else True
        # Busy original art can overlap one half of a generated contour
        # by chance. A genuine original border must agree around the ring.
        if close<.82:
            ys,xs=np.nonzero(line)
            angles=np.arctan2(ys-(ry+rh/2),xs-(rx+rw/2))
            sectors=np.floor((angles+np.pi)*8/(2*np.pi)).astype(int)%8
            hits=near[ys,xs]
            unsupported=sum(np.count_nonzero(sectors==k)>=12
                            and np.mean(hits[sectors==k])<.22 for k in range(8))
            if unsupported>=2:
                return ring.reshape(-1,2)+[x,y] if return_contour else True
    return False


def suspect_white_return(source, returned, regions):
    """Preflight diagnostics only; this does not certify registration."""
    h,w=source.shape[:2]
    rh,rw=returned.shape[:2]
    if abs((rw/rh)/(w/h)-1)>.006 or np.mean(returned[::4,::4].min(axis=2)>228)<.75:
        return []
    resize=cv.resize(returned,(w,h),interpolation=cv.INTER_LANCZOS4)
    kept=[]
    for r in sorted((r for r in regions if open_region(r)),key=lambda r:-area(r['bbox_xyxy'])):
        box=r['bbox_xyxy']
        if any(cover(box,q['bbox_xyxy'])>=.20*min(area(box),area(q['bbox_xyxy'])) for q in kept):
            continue
        if added_outline(source,resize,box):
            kept.append(r)
    return [r['id'] for r in kept]


def review_outline_conflicts(source, returned, regions, reviews, *, automatic=False):
    """Catch white returns accepted via the legacy registration paths too."""
    if np.mean(returned[::4,::4].min(axis=2)>228)<.75:
        return set()
    from .roundtrip_composite import mask_for
    registry={r['id']:r for r in regions}
    blocked=set()
    for row in reviews:
        r=registry.get(row['id'])
        if not r or not open_region(r):
            continue
        chosen=row['donor']
        default=chosen==r.get('shape',r['bbox_xyxy']) and not row.get('whole_area')
        permit=None if automatic and default else (mask_for(source.shape,chosen)!=0)
        if added_outline(source,returned,bounds(chosen),allowed=permit):
            blocked.add(row['id'])
    return blocked
