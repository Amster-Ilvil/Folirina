"""Recover vertical donor glyphs that straddle an original text-box edge."""
import cv2 as cv
import numpy as np

from .roundtrip_composite import mask_for
from .roundtrip_geometry import bounds, is_polygon
from .roundtrip_flat_lettering import lifted_alpha


def _bounded_bottom_cell(part, source_paper, edge, floor, roof):
    """A tall linked column is safe only if it ends in one evidenced cell.

    Dilation can join two correctly spaced characters, so total component
    height is not the bound. Retain the original edge-contact requirement
    and require a full quiet margin after a compact, aligned exterior cell.
    """
    iy, ix = np.where(part[floor:edge])
    oy, ox = np.where(part[edge:roof])
    if iy.size < 50 or oy.size < 36:
        return False
    # The long component reaches the inside limit and ends *before* the
    # outside limit: no extrapolation of a line with an unseen end.
    if iy.min() > 1 or int(oy.max()) > roof-edge-3:
        return False
    ai,bi = int(ix.min()),int(ix.max())+1
    ao,bo = int(ox.min()),int(ox.max())+1
    wi,wo = bi-ai,bo-ao
    ho = int(oy.max()-oy.min())+1
    if not (8 <= wo <= 32 and 8 <= ho <= min(20, 1.35*wo)
            and .72*wi <= wo <= 1.25*wi and abs(ai+bi-ao-bo) <= max(4,.34*wi)):
        return False
    # Reject sparse scratches, a thin vertical rail, and background blobs.
    row_ink = np.bincount(oy,minlength=roof-edge)
    if (np.count_nonzero(row_ink) < .75*ho or oy.size < .19*wo*ho
            or oy.size > .78*wo*ho or np.count_nonzero(row_ink >= max(4,.35*wo)) < 4):
        return False
    # Dilation may connect marks at one corner. The exact strokes should
    # actually follow the same x track across the cut.
    inside_edge = np.any(part[edge-2:edge],axis=0)
    outside_edge = np.any(part[edge:edge+2],axis=0)
    if np.count_nonzero(inside_edge&outside_edge) < 3:
        return False
    stop = edge+int(oy.max())+3
    corridor = source_paper[edge:stop,max(0,ao-1):bo+1]
    return bool(corridor.size and np.mean(corridor) >= .92)


def _eligible(original, donor, bubble, authorized, blocked, edge, *, downward):
    # Internal evidence deliberately crosses the trim line; new support is
    # only admitted if connected to it. Working arrays are cropped to the
    # original column span, so this never pads sideways into another line.
    h,w=original.shape[:2]
    floor,roof=max(0,edge-22),min(h,edge+22)
    within=np.zeros((h,w),bool)
    within[floor:roof]=True
    rows=np.arange(h)[:,None]
    outside=rows>=edge if downward else rows<edge
    outside=outside&within
    inside=~outside&within
    gray=lambda f:cv.cvtColor(f,cv.COLOR_RGB2GRAY)
    s,d=gray(original),gray(donor)
    neutral=(np.ptp(original,2)<=20)&(np.ptp(donor,2)<=20)
    strong=(d<=148)&neutral&bubble&within
    # On the unknown side, require actual new dark lettering on intact
    # light source paper. Never transplant matching artwork or black matte.
    strong &= (~outside) | ((s>=212)&~authorized&~blocked)
    linked=cv.dilate(strong.astype(np.uint8),np.ones((3,3),np.uint8))>0
    _,cc,stats,_=cv.connectedComponentsWithStats(linked.astype(np.uint8))
    selected=np.zeros_like(strong)
    for i,(x,y,cw,ch,n) in enumerate(stats[1:],1):
        if not (y<edge<y+ch) or cw>max(36,ch*5) or (cw<=4 and ch>=12):continue
        part=(cc==i)&strong
        if ch>39:
            if not downward or not _bounded_bottom_cell(
                    part,(s>=212)&neutral&bubble&~(authorized|blocked),edge,floor,roof):
                continue
        if (part&outside).sum()>=7 and (part&inside).sum()>=8:
            # Require actual edge contact, not a dilation artificially
            # connecting separate marks on opposite sides of blank rows.
            if np.any(part[max(0,edge-2):edge]) and np.any(part[edge:min(h,edge+2)]):
                selected|=part
    if not (selected&outside).any():return None
    fringe=cv.dilate(selected.astype(np.uint8),np.ones((5,5),np.uint8))>0
    eligible=outside&bubble&neutral&fringe&~(authorized|blocked)&(s>=204)&(d.astype(int)<s.astype(int)-12)
    if not eligible.any():return None
    paper=np.broadcast_to(np.uint8(np.median(original[eligible | (outside&bubble&(s>=235))],axis=0)),donor.shape)
    opacity=np.where(eligible,lifted_alpha(donor,paper,[24,24,24]),0)
    return opacity if (opacity>.22).sum()>=8 else None


def _retire_edge_stub(original, donor, rendered, bubble, authority, blocked, edge, *, downward):
    """Retire the confirmed exterior stub of an already-erased old glyph."""
    s,d,r=(cv.cvtColor(im,cv.COLOR_RGB2GRAY) for im in (original,donor,rendered))
    h,w=s.shape
    yy=np.arange(h)[:,None]
    exterior=(yy>=edge) if downward else (yy<edge)
    narrow=np.abs(yy-edge+.5)<18
    neutral=(np.ptp(original,2)<23)&(np.ptp(donor,2)<23)
    candidates=(s<135)&narrow&neutral&bubble
    _,labels,stats,_=cv.connectedComponentsWithStats(candidates.astype(np.uint8))
    old=np.zeros_like(candidates)
    for i,(x,y,cw,ch,area) in enumerate(stats[1:],1):
        if not (y<edge<y+ch and 3<=cw<=38 and 3<=ch<=29 and 8<=area<=340):
            continue
        part=labels==i
        inner=part&~exterior&authority
        outer=part&exterior&~authority&~blocked
        if inner.sum()<4 or not 4<=outer.sum()<=145 or outer.sum()<.15*(part&exterior).sum():
            continue
        if np.mean(r[inner]>=208)<.65 or np.mean(d[outer]>=218)<.92:
            continue
        # Reject shared panel lines or facing translated strokes as ambiguity.
        if np.mean((d>=216)[part])<.83:
            continue
        shell=(cv.dilate(part.astype(np.uint8),np.ones((9,9),np.uint8))>0)&~part&bubble&neutral
        witnesses=shell&(s>=235)&(d>=223)
        if witnesses.sum()<18:
            continue
        old|=outer
    rim=(cv.dilate(old.astype(np.uint8),np.ones((5,5),np.uint8))>0)
    hit=rim&exterior&bubble&~(authority|blocked)&neutral&(d>=225)&(s.astype(int)+12<d)
    if not hit.any():
        return None
    near=(cv.dilate(hit.astype(np.uint8),np.ones((13,13),np.uint8))>0)&~hit
    paper=near&bubble&neutral&(s>=240)&(d>=225)
    if paper.sum()<18:
        return None
    return hit,np.uint8(np.rint(np.median(original[paper],axis=0)))


def recover(src, aligned, result, authority, coverage, registry, reviews, entries):
    """Amend a freshly composited page, without changing review geometry."""
    by_key={r['id']:r for r in registry}
    entry={r['id']:r for r in entries}
    h,w=src.shape[:2]
    for row in reviews:
        ident=row['id']; reg=by_key.get(ident,{})
        rect=reg.get('shape',reg.get('bbox_xyxy'))
        outline=reg.get('export_outline')
        if (not row.get('_seam_safe') or row['kind']!='flat_lettering' or row.get('whole_area')
            or row.get('origin')!='koharu' or rect!=row['clear'] or rect!=row['donor']
            or is_polygon(rect) or not is_polygon(outline) or reg.get('export_kind')!='koharu_bubble'):
            continue
        x,y,u,v=rect
        if v-y<max(30,.8*(u-x)) or u-x<12:continue
        top,bottom=max(0,y-23),min(h,v+23)
        sl=np.s_[top:bottom,x:u]
        # Build the geometry with its real page context. The rectangular
        # crop is not the authorization region; only inside the saved bubble.
        lx,ly,rx,ry=max(0,x-6),max(0,top-6),min(w,u+6),min(h,bottom+6)
        def local(p):
            if is_polygon(p):return [[a-lx,b-ly] for a,b in p]
            return [p[0]-lx,p[1]-ly,p[2]-lx,p[3]-ly]
        q=mask_for((ry-ly,rx-lx),local(outline))
        cut=np.s_[top-ly:bottom-ly,x-lx:u-lx]
        safe=(cv.distanceTransform(q,cv.DIST_L2,5)[cut]>=5.)&coverage[sl]
        blocked=np.zeros(safe.shape,bool)
        for other in registry:
            if other['id']==ident:continue
            p=other.get('shape',other.get('bbox_xyxy'))
            if not p:continue
            a,b,c,d=bounds(p)
            if a>=u or c<=x or b>=bottom or d<=top:continue
            if is_polygon(p):blocked|=mask_for(q.shape,local(p))[cut]>0
            else:blocked[max(0,b-top):min(bottom,d)-top,max(0,a-x):min(u,c)-x]=True
        incumbent=authority[sl]
        planes=[_eligible(src[sl],aligned[sl],safe,incumbent,blocked,edge,downward=down)
                for edge,down in ((y-top,False),(v-top,True)) if 0<edge<bottom-top]
        masks=[op for op in planes if op is not None]
        j=entry[ident]
        patch=result[sl]
        hit=np.zeros_like(safe)
        if masks:
            a=np.maximum.reduce(masks)
            hit=a>0
            if np.any(hit&~safe):raise RuntimeError('延伸笔画越出了核验气泡。')
            weighted=a[hit,None]
            patch[hit]=np.uint8(np.rint(patch[hit]*(1-weighted)+24*weighted))
            incumbent|=hit
        erase_count=0
        total=hit.copy()
        for edge,down in ((y-top,False),(v-top,True)):
            if not 0<edge<bottom-top:continue
            pending=_retire_edge_stub(src[sl],aligned[sl],patch,safe,incumbent,blocked,edge,downward=down)
            if pending is None:continue
            gone,paper=pending
            patch[gone]=paper;incumbent|=gone;total|=gone
            erase_count+=int(gone.sum())
        if not total.any():continue
        j['edge_continuation_px']=int(hit.sum())
        if erase_count:j['edge_old_ink_retired_px']=erase_count
        j['authorized_px']+=int(total.sum())
        j['changed_px']+=int(np.any(patch[total]!=src[sl][total],axis=1).sum())
        hit=total
        ys,xs=np.nonzero(hit)
        j['edge_continuation_bbox']=[x+int(xs.min()),top+int(ys.min()),x+int(xs.max())+1,top+int(ys.max())+1]
