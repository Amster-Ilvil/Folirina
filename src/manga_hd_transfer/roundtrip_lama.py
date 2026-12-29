"""Opt-in LaMa cleanup + independently lifted lettering for reviewed regions."""
from __future__ import annotations

from dataclasses import dataclass
import cv2 as cv
import numpy as np

from .structured_background_guard import conservative_outline_mask, exact_gray
from .roundtrip_flat_lettering import base_and_clear, lifted_alpha


@dataclass(frozen=True)
class InkPlan:
    clean: np.ndarray
    opacity: np.ndarray
    layer: np.ndarray
    style: str
    rect: tuple[int,int,int,int]
    scoped_paper: tuple[np.ndarray,np.ndarray] | None = None


def _expand(a, n):
    return cv.dilate(a.astype(np.uint8),cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*n+1,2*n+1)))>0


def _filter(a,scope):
    n,l,st,_=cv.connectedComponentsWithStats(a.astype(np.uint8))
    result=np.zeros(a.shape,bool)
    near_edge=~cv.erode(scope.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
    for j,(x,y,w,h,area) in enumerate(st[1:],1):
        if area<5 or min(w,h)<2 or max(w,h)>max(1,min(w,h))*19:continue
        # A stroke continuing across both ends of a scope is usually an adjacent drawing line.
        cm=l[y:y+h,x:x+w]==j
        if max(w,h)>65 and int(np.count_nonzero(cm & near_edge[y:y+h,x:x+w]))>area*.35:continue
        result[y:y+h,x:x+w]|=cm
    return result


def outline_donor_core(gray, scope, *, seed_threshold=112):
    """Remove thin/weak stray art before creating any white outline.

    Learn the stroke scale from actual solid glyphs. A small *dark, round*
    punctuation dot is allowed. No despeckle pass on the completed page.
    """
    support=_filter((gray<seed_threshold)&scope,scope)
    n,cc,stats,_=cv.connectedComponentsWithStats(support.astype(np.uint8),8)
    solid=[]
    for x,y,w,h,a in stats[1:]:
        if a>=75 and min(w,h)>=8:
            solid.append(float(np.max(cv.distanceTransform(
                np.pad(support[y:y+h,x:x+w],1).astype(np.uint8),cv.DIST_L2,5))))
    if not solid:return support
    stroke=float(np.median(solid))
    if stroke<2:return support
    removed=[]
    for i,(x,y,w,h,a) in enumerate(stats[1:],1):
        if a>max(8,2.5*stroke*stroke):continue
        local=cc[y:y+h,x:x+w]==i
        dark=np.percentile(gray[y:y+h,x:x+w][local],25)
        depth=float(np.max(cv.distanceTransform(np.pad(local,1).astype(np.uint8),cv.DIST_L2,5)))
        slender=min(w,h)<.85*stroke or max(w,h)>1.8*min(w,h)
        if depth<.62*stroke and (dark>=38 or slender):
            removed.append(i)
    return support&~np.isin(cc,removed)


def _same_raster(src, cn, both):
    if both.sum()<64:return False
    a,b=cv.cvtColor(src,cv.COLOR_RGB2GRAY),cv.cvtColor(cn,cv.COLOR_RGB2GRAY)
    # Guard against erasing untranslated SFX from slightly different scan sizes.
    # Scene-registration similarity alone is not proof of translated lettering.
    aa=cv.GaussianBlur(a,(5,5),0);bb=cv.GaussianBlur(b,(5,5),0)
    delta=np.abs(aa.astype(float)-bb.astype(float))[both]
    aa,bb=aa[both],bb[both]
    def corr(x,y):
        return np.corrcoef(x,y)[0,1] if x.std()>8 and y.std()>8 else 0
    da,db=(aa<105),(bb<105); wa,wb=(aa>225),(bb>225)
    def iou(x,y):
        n=int((x|y).sum());return float((x&y).sum()/n) if n>=25 else 0.
    return bool((np.mean(delta)<14 and corr(aa,bb)>.92) or
                (corr(aa,bb)>.94 and iou(da,db)>.78 and (iou(wa,wb)>.70 or (wa|wb).sum()<50)))



def _touched_text_edge(gray, scope):
    # Thin old or donor columns touching the review boundary are easy to half-erase.
    # Test a two-pixel edge band, excluding isolated halftone dots.
    edge=scope & ~cv.erode(scope.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
    hit=edge&(gray<142)
    n,_,stats,_=cv.connectedComponentsWithStats(hit.astype(np.uint8),8)
    return n>1 and int(stats[1:,4].max(initial=0))>=9


def _shared_frame(a, b, scope):
    """Protect a dark line on `a` that continues outside the edit and that `b` also draws.

    Two scans of one page rarely agree pixel for pixel, so the second edition
    only has to show a dark line within a couple of pixels.
    """
    ink=a<142
    n,labels,stats,_=cv.connectedComponentsWithStats(ink.astype(np.uint8),8)
    edge=scope&~cv.erode(scope.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
    ring=_expand(scope,6)&~scope
    witness=_expand(b<150,2)
    keep=np.zeros(scope.shape,bool)
    for i in np.unique(labels[edge & ink]):
        if i==0:continue
        x,y,w,h,area=stats[i]
        if area<14 or max(w,h)<12:continue
        sl=np.s_[y:y+h,x:x+w]
        c=labels[sl]==i
        if np.count_nonzero(c&ring[sl])<8 or np.count_nonzero(c&~scope[sl])<12:continue
        inside=c&scope[sl]
        if not inside.any() or np.mean(witness[sl][inside])<.85:continue
        keep[sl]|=c
    # Cover the line's own antialiased fringe.
    return keep|(_expand(keep,2)&(a<235))


def _glyph_support(payload, shape, scope, sl):
    """Detector glyph mask for one side, or None when it no longer fits the scope."""
    if not isinstance(payload,dict) or not payload:return None
    from .koharu_mask_codec import decode_mask
    try:
        raw=decode_mask(payload,shape)>0
        grid=payload['canvas']
        step=max(shape[0]/max(1,grid[0]),shape[1]/max(1,grid[1]))
    except (KeyError,TypeError,ValueError,cv.error):
        return None
    total=int(raw.sum())
    if total<12:return None
    inside=raw&scope
    count=int(inside.sum())
    if count<.70*total or count>.86*scope.sum():return None
    return raw[sl],int(np.clip(round(3*step),3,8))


def _same_glyphs(og, cg, mo, md):
    """Untranslated lettering keeps the same strokes in both editions."""
    union=int((mo|md).sum())
    if not union or (mo&md).sum()<.55*union:return False
    old=(og<128)&_expand(mo,3); new=(cg<128)&_expand(md,3)
    if old.sum()<12 or new.sum()<12:return False
    return bool(np.mean(_expand(new,2)[old])>.88 and np.mean(_expand(old,2)[new])>.88)


def _shared_rules(a, b, scope):
    """Long thin strokes drawn identically on both editions, such as a speech rule."""
    ink=(a<200)&scope
    joined=cv.morphologyEx(ink.astype(np.uint8),cv.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n,labels,stats,_=cv.connectedComponentsWithStats(joined,8)
    witness=_expand(b<215,2)
    keep=np.zeros(scope.shape,bool)
    for i,(x,y,w,h,area) in enumerate(stats[1:],1):
        if max(w,h)<24 or max(w,h)<6*max(1,min(w,h)):continue
        sl=np.s_[y:y+h,x:x+w]
        c=labels[sl]==i
        if np.mean(witness[sl][c])>.9:keep[sl]|=c
    return _expand(keep,2)&scope


def _over_artwork(image, glyph, scope):
    ring=_expand(glyph,14)&~_expand(glyph,5)&scope
    if ring.sum()<64:ring=_expand(glyph,14)&~_expand(glyph,5)
    if ring.sum()<64:return False
    px=image[ring]
    gray=cv.cvtColor(px[None],cv.COLOR_RGB2GRAY)[0]
    return float(np.mean((gray<200)|(np.ptp(px,axis=1)>25)))>.2


def _artwork_plan(src, cn, region, row):
    """Lettering over artwork: clear the old glyph with its rim and redraw the new one."""
    from .roundtrip_paired_lama_layer import _local_plan
    p=_local_plan(src,cn,region,row,smart_outline=True,faithful_face=True,face_variant='restore')
    l,t,r,b=p['rect']
    alpha=p['opacity']
    color=np.rint(p['premul']/np.maximum(alpha,1e-8)).clip(0,255).astype(np.uint8)
    opacity=(np.rint(alpha*255)/255).astype(np.float32)
    layer=np.repeat(color[...,None],3,axis=2)
    layer[opacity==0]=0
    return InkPlan(p['clean'],opacity,layer,'outlined',(l,t,r-l,b-t))


def _glyph_zone(gray, glyph, scope, reach):
    """Pixels that belong to the detected lettering, including its stroke fringes."""
    near=_expand(glyph,reach)
    ink=gray<200
    n,labels,stats,_=cv.connectedComponentsWithStats(ink.astype(np.uint8),8)
    overlap=np.bincount(labels[glyph&ink],minlength=n)
    area=stats[:,4]
    owned=(overlap>=.5*np.maximum(area,1))&(overlap>0)
    owned[0]=False
    strokes=owned[labels]
    zone=near|_expand(strokes,2)
    # A long drawing line that merely grazes the lettering stays on the page.
    foreign=(overlap<.5*np.maximum(area,1))&(area>=40)
    foreign[0]=False
    zone&=~(foreign[labels]&~glyph)
    return zone&scope, strokes


def _flat_proof(source, clear, *, bright=False, scope=None):
    orig=cv.cvtColor(source,cv.COLOR_RGB2GRAY)
    valid=(~clear if scope is None else (~clear & scope)).astype(np.float32)
    safe=valid*((orig>=230) if bright else (orig<=13))
    def context(side, fraction):
        def local(v):return cv.boxFilter(v,-1,(side,side),normalize=True,borderType=cv.BORDER_REFLECT101)
        coverage=local(valid); proportion=local(safe)
        paper=local(safe*orig.astype(np.float32))/np.maximum(.001,proportion)
        found=(coverage>fraction)&(proportion>=.985*coverage)
        if bright:found&=paper>=244
        return found,paper
    proof,paper=context(35,.34 if scope is None else .18)
    # Dense text can exhaust nearer witnesses. Wider evidence uses the same
    # strict purity threshold, so colored/toned artwork does not qualify.
    wide,value=context(45,.26 if scope is None else .13) if bright else context(81,.23)
    paper=np.where(wide&~proof,value,paper)
    proof|=wide
    return proof,np.clip(np.rint(paper),243 if bright else 0,255 if bright else 13).astype(np.uint8)


def _white_glyph_seed(gray, scope, *, donor=False):
    floor=157 if donor else 143
    contrast=55 if donor else 41
    baseline=cv.morphologyEx(gray,cv.MORPH_OPEN,cv.getStructuringElement(cv.MORPH_ELLIPSE,(9,9)))
    candidate=(gray>=floor)&(gray.astype(np.int16)-baseline>=contrast)&scope
    n,labels,stats,_=cv.connectedComponentsWithStats(candidate.astype(np.uint8))
    chosen=[i for i,(_,_,w,h,a) in enumerate(stats[1:],1)
            if 2<=a<=2700 and max(w,h)<=94 and max(w,h)<=max(2,min(w,h))*20]
    return np.isin(labels,chosen)


def _black_holes_in_rim(mask, gray):
    # White outlines around filled black typography enclose substantial black
    # interiors; white letters on dark backgrounds tend to have thin cores.
    closed=cv.morphologyEx(mask.astype(np.uint8),cv.MORPH_CLOSE,np.ones((3,3),np.uint8))
    outer,_=cv.findContours(closed,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
    filled=np.zeros(mask.shape,np.uint8)
    cv.drawContours(filled,outer,-1,1,cv.FILLED)
    return float(np.count_nonzero((filled>0)&~mask&(gray<65))/max(1,int(mask.sum())))


def _choose_auto(a,b,o,d,color):
    if np.ptp(color)>35:return 'color'
    ma,mb=float(np.median(a[o])),float(np.median(b[d]))
    if max(ma,mb)<132:
        x=_white_glyph_seed(a,o); y=_white_glyph_seed(b,d,donor=True)
        if all(.014<=count<=.31 for count in (x.sum()/o.sum(),y.sum()/d.sum())):
            if max(_black_holes_in_rim(x,a),_black_holes_in_rim(y,b))<.60:return 'white'
    return 'outlined' if ma<184 else 'plain'


def plan(src, cn, old_scope, donor_scope, row, region=None):
    """Reject unreliable glyph support, not large verified rectangles. RGB data."""
    old_scope=np.asarray(old_scope,dtype=bool); donor_scope=np.asarray(donor_scope,dtype=bool)
    union=old_scope|donor_scope
    x,y,w,h=cv.boundingRect(union.astype(np.uint8))
    from .roundtrip_area_budget import budget_error_message, within_roi_budget
    if w < 6 or h < 6:
        raise ValueError('LaMa 选区过小。')
    if not within_roi_budget(w,h):
        raise ValueError(budget_error_message('LaMa 选区'))
    # Local arrays keep temporary allocations proportional to a text group.
    # Retain real surrounding pixels for the outline guard. Cropping exactly to
    # the reviewed rectangle makes all pixels in scope and defeats that guard.
    x0,y0=max(0,x-64),max(0,y-64)
    x1,y1=min(src.shape[1],x+w+64),min(src.shape[0],y+h+64)
    x,y,w,h=x0,y0,x1-x0,y1-y0
    sl=np.s_[y:y+h,x:x+w]
    o,d=old_scope[sl],donor_scope[sl]
    if o.sum()<24 or d.sum()<24:raise ValueError('清字框或译字框过小。')
    a,b=src[sl],cn[sl]
    glyphs=None
    if region is not None and row.get("_paired_verified"):
        go=_glyph_support(region.get('cleanup_glyph_mask'),src.shape[:2],old_scope,sl)
        gd=_glyph_support(region.get('donor_glyph_mask'),src.shape[:2],donor_scope,sl)
        if go is not None and gd is not None:glyphs=(go,gd)
    cg,og=cv.cvtColor(b,cv.COLOR_RGB2GRAY),cv.cvtColor(a,cv.COLOR_RGB2GRAY)
    if _same_raster(a,b,o&d) or (glyphs is not None and _same_glyphs(og,cg,glyphs[0][0],glyphs[1][0])):
        raise ValueError('供图字形与原图过于相似，可能未翻译；保留原字。')
    color=np.asarray(row.get('color',[24,24,24]),dtype=np.float32)
    if color.shape!=(3,) or not np.isfinite(color).all() or np.any((color<0)|(color>255)):
        raise ValueError('字色无效。')
    style=row.get('ink_style','auto')
    if style not in ('auto','color','outlined','plain','white'):
        raise ValueError('未知 LaMa 取字方式。')
    scoped_paper=None
    if style=='auto':
        style=_choose_auto(og,cg,o,d,color)
        if glyphs is not None and style in ('plain','outlined') and (
                style=='outlined' or _over_artwork(a,glyphs[0][0],o) or _over_artwork(b,glyphs[1][0],d)):
            try:
                return _artwork_plan(src,cn,region,row)
            except (KeyError,TypeError,ValueError,cv.error) as exc:
                if style=='plain':
                    raise ValueError(f'文字压在画面上，无法可靠分离：{exc}') from exc
    if style=='color':
        if np.ptp(color)<=35:raise ValueError('请用字色指定足够饱和的拟声颜色。')
        hue=int(cv.cvtColor(color.astype(np.uint8).reshape(1,1,3),cv.COLOR_RGB2HSV)[0,0,0])
        def hue_mask(img,s):
            v=cv.cvtColor(img,cv.COLOR_RGB2HSV).astype(np.int16)
            t=np.abs(v[:,:,0]-hue)
            return (np.minimum(t,180-t)<=14)&(v[:,:,1]>=s)&(v[:,:,2]>38)
        seed=_filter(hue_mask(a,65)&o,o)
        support=_filter(hue_mask(b,79)&d,d)
        clean=_expand(seed,3)&o
        core=_expand(support,1)&hue_mask(b,49)&d
        halo=_expand(support,4)&d&~core&(b.min(2)>205)&(np.ptp(b,axis=2)<=24)&(cg.astype(float)-og>12)
        op=np.where(core,1.,np.where(halo,.78,0.)).astype(np.float32);rgb=b.copy()
    elif style=='white':
        # A white glyph surrounded by original paper/bright clothing needs a
        # different contour, not the dark-balloon rule. Reject these mixed scopes.
        if any(np.median(v)>155 or np.mean(v>=235)>.29 for v in (og[o],cg[d])):
            raise ValueError('这不是稳定的深底白字：大字与明亮画面相连，请拆框细描字形，先保留原图。')
        old=_white_glyph_seed(og,o)
        new=_white_glyph_seed(cg,d,donor=True)
        # Positive light strokes in either edition must have local contrast.
        # This neither copies a white Chinese panel nor the black bubble itself.
        # The edge guard checks the strokes, not the bubble contour outside them.
        for seed,scope in ((old,o),(new,d)):
            edge=scope&~cv.erode(scope.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
            if np.count_nonzero(seed&edge)>max(5,int(seed.sum()*.035)):
                raise ValueError('白字贴近复核框边，先调整清字框或取字框。')
        if old.sum()<14 or new.sum()<14:
            raise ValueError('白字与背景难以区分，未找到可靠的原字及译字。')
        clean=_expand(old,3)&o
        core=_expand(new,1)&d&(cg>104)
        rim=_expand(new,2)&d&~core&(cg<74)
        op=np.where(core,1.,np.where(rim,.65,0.)).astype(np.float32)
        rgb=b.copy()
    elif style=='outlined':
        # Estimate old outlined contours separately from the donor. If white joins
        # the illustration, require a tighter reviewed region rather than paint it all.
        neutral=np.repeat(og[:,:,None],3,axis=2)
        try:
            clear,_=conservative_outline_mask(neutral,o.astype(np.uint8)*255,padding=4)
        except ValueError as exc:
            if isinstance(row['clear'][0],(tuple,list)) and o.sum()<=44000 and .06 < np.mean(og[o]>220)<.65:
                clear=o.astype(np.uint8)*255
            else:raise ValueError(f'白描边与画面难以分离，请缩小旧字框或勾出旧字轮廓：{exc}') from exc
        clean=(clear>0)&o
        if exact_gray(a):
            flat,_=_flat_proof(a,clean)
            clean|=_expand(clean,3)&o&flat
        if np.median(cg[d])>138:
            core=outline_donor_core(cg,d)
            # Matting draws a thin white stroke around the ink, never a white patch.
            support=_expand(core,5)&d
            shade=np.where(_expand(core,1),np.clip((175.-cg.astype(np.float32))/140.,0,1),0)
            rgb=np.repeat(np.rint(248-224*shade).astype(np.uint8)[...,None],3,axis=2)
            dist=cv.distanceTransform((~core).astype(np.uint8),cv.DIST_L2,5)
            op=(np.clip((5.5-dist)/1.8,0,1)*support).astype(np.float32)
        else:
            donorgray=np.repeat(cg[:,:,None],3,axis=2)
            try: coremask,_=conservative_outline_mask(donorgray,d.astype(np.uint8)*255,threshold=226,padding=1)
            except ValueError as exc:raise ValueError(f'中文白描边无法独立提取，请精确调整取字框：{exc}') from exc
            op=(coremask>0).astype(np.float32);rgb=donorgray
    else:
        if any(np.mean(v>=235)>.24 and np.mean(v<=70)>.23 for v in (og[o],cg[d])):
            raise ValueError('框内同时含大面积深色和亮区，浅底规则可能吞掉画线；请缩窄范围。')
        # In a verified paired page, a matching line anchored outside the
        # edit can be a speech-balloon border crossing a tight review shape.
        # Remove it from both inputs to the ink extractor, never from the page.
        if glyphs is not None:
            # The detector already located the lettering on both editions.
            # Balloon borders and artwork inside the rectangle are not ink.
            (mo,ro),(md,rd)=glyphs
            zone_o,strokes_o=_glyph_zone(og,mo,o,ro)
            zone_d,strokes_d=_glyph_zone(cg,md,d,rd)
            guard_o,guard_d=o&~zone_o,d&~zone_d
            guard_o=guard_o|_shared_rules(og,cg,o)
            guard_d=guard_d|_shared_rules(cg,og,d)
            for gray,glyph,strokes,scope in ((og,mo,strokes_o,o),(cg,md,strokes_d,d)):
                edge=scope&~cv.erode(scope.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
                cut=edge&(glyph|strokes)&(gray<142)
                outside=glyph&~scope&(gray<142)
                if np.count_nonzero(cut)>=9 and np.count_nonzero(outside)>=9:
                    raise ValueError('笔画贴到复核框边缘，可能截掉文字；请扩大或调整这一个框。')
        else:
            guard_o=_shared_frame(og,cg,o) if row.get("_paired_verified") else np.zeros_like(o)
            guard_d=_shared_frame(cg,og,d) if row.get("_paired_verified") else np.zeros_like(d)
            og_edge=np.where(guard_o,255,og).astype(np.uint8)
            cg_edge=np.where(guard_d,255,cg).astype(np.uint8)
            if _touched_text_edge(og_edge,o) or _touched_text_edge(cg_edge,d):
                raise ValueError('笔画贴到复核框边缘，可能截掉文字；请扩大或调整这一个框。')
        ds,db,dcore=base_and_clear(b,(d&~guard_d).astype(np.uint8)*255,color.tolist())
        os,_,ocore=base_and_clear(a,(o&~guard_o).astype(np.uint8)*255,color.tolist())
        clean=np.zeros(o.shape,bool);clean[os]=ocore&o[os]
        if exact_gray(a):
            flat,_=_flat_proof(a,clean,bright=True)
            padded=clean|(_expand(clean,4)&o&flat&~guard_o)
            if padded.sum()<=.80*o.sum():clean=padded
            if row.get("_paired_verified"):
                # In narrow bright bubbles, nearby art outside a reviewed
                # shape is not a paper witness. Estimate the local white level
                # only from unaffected paper inside that shape, after LaMa.
                proven,tone=_flat_proof(a,clean,bright=True,scope=o&~guard_o)
                scoped_paper=(clean&proven,tone)
        op=np.zeros(o.shape,np.float32);op[ds]=lifted_alpha(b[ds],db,color)*dcore*d[ds]
        rgb=np.broadcast_to(color.astype(np.uint8),b.shape)
    if clean.sum()<16 or (op>.45).sum()<16:
        raise ValueError('未找到可靠的旧字或中文字层，保留原图。')
    if clean.sum()>.84*o.sum() or (op>.1).sum()>.80*d.sum():
        raise ValueError('提取范围疑似碰到背景，请为旧字和译字分别缩窄。')
    return InkPlan(clean,op,rgb,style,(x,y,w,h),scoped_paper)


def run_lama(src, clear, *, crop_margin=None):
    from .lama_manga_runtime import inpaint_koharu_text
    # Folirina inpainting service is BGR. Explicit mask-only commit verified again below.
    filled,diagnostics=inpaint_koharu_text(np.ascontiguousarray(src[:,:,::-1]),clear.astype(np.uint8)*255,force_model=True,**({} if crop_margin is None else {"crop_margin":crop_margin}))
    if not diagnostics.get('real_inference'):raise RuntimeError('没有实际运行 LaMa；未写入结果。')
    return filled[:,:,::-1].copy(),diagnostics


def combine(src, plans, *, inpaint=None):
    """Batch verified regions in one runner invocation; report exact physical support."""
    ink_auth=np.zeros(src.shape[:2],bool); clear=np.zeros_like(ink_auth)
    for _,p in plans:
        x,y,w,h=p.rect;sl=np.s_[y:y+h,x:x+w]; write=p.clean|(p.opacity>0)
        if np.any(ink_auth[sl]&write):raise ValueError('LaMa 审核框互相重叠，拒绝合成。')
        ink_auth[sl]|=write;clear[sl]|=p.clean
    filled,stats=(inpaint or run_lama)(src,clear)
    if filled.shape!=src.shape or filled.dtype!=src.dtype or np.any(filled[~clear]!=src[~clear]):
        raise ValueError('LaMa 超出清字蒙版，已拒绝写入。')
    raw_chroma=0;black_cleanup=0
    is_gray=exact_gray(src)
    if is_gray:
        raw_chroma=int(np.count_nonzero((np.ptp(filled,axis=2)>0)&clear))
        gray=cv.cvtColor(filled,cv.COLOR_RGB2GRAY);filled[clear]=gray[clear,None]
        outlined=np.zeros_like(clear); plain=np.zeros_like(clear)
        for _,p in plans:
            x,y,w,h=p.rect
            if p.style=='outlined':outlined[y:y+h,x:x+w]|=p.clean
            if p.style=='plain':plain[y:y+h,x:x+w]|=p.clean
        if outlined.any():
            proof,dark=_flat_proof(src,clear)
            stable=outlined&proof
            black_cleanup=int(np.count_nonzero(stable&(gray>dark)))
            filled[stable]=dark[stable,None]
        if plain.any():
            proof,paper=_flat_proof(src,clear,bright=True)
            stable=plain&proof
            filled[stable]=paper[stable,None]
        for _,p in plans:
            if p.scoped_paper is not None:
                x,y,w,h=p.rect;sl=np.s_[y:y+h,x:x+w]
                mask,tone=p.scoped_paper
                filled[sl][mask]=tone[mask,None]
    out=filled.copy();layers=[]
    for key,p in plans:
        x,y,w,h=p.rect;sl=np.s_[y:y+h,x:x+w];mix=p.opacity[...,None]
        # Preserve the grayscale invariant also where colored source may have JPEG tint.
        layer=p.layer
        if is_gray and p.style!='color':
            layer=np.repeat(cv.cvtColor(layer,cv.COLOR_RGB2GRAY)[...,None],3,axis=2)
        out[sl]=np.rint(out[sl]*(1-mix)+layer*mix).clip(0,255).astype(np.uint8)
        layers.append(dict(id=key,mode='lama_ink',style=p.style,old_mask_pixels=int(p.clean.sum()),
          donor_ink_pixels=int(np.count_nonzero(p.opacity)),authorized_px=int(np.count_nonzero(p.clean|(p.opacity>0))),
          changed_px=int(np.count_nonzero((out[sl]!=src[sl]).any(2)&(p.clean|(p.opacity>0)))),
          backend=stats.get('backend','lama-manga'),real_inference=bool(stats.get('real_inference')),
          page_repair_chromatic_pixels_removed=raw_chroma,page_proven_black_level_corrected=black_cleanup))
    if np.any(out[~ink_auth]!=src[~ink_auth]):raise ValueError('独立字层越界，拒绝合成。')
    return out,ink_auth,layers
