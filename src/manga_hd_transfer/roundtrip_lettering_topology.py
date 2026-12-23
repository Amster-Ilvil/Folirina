"""Separate verified source containers from geometry of registered translated ink."""
from __future__ import annotations

import cv2 as cv
import numpy as np


def source_containers(regions):
    """Collect container polygons, not detector rectangle apertures."""
    guides=[]
    for region in regions:
        poly=region.get('export_outline')
        if not poly or region.get('focus_review'):continue
        pts=np.asarray(poly,dtype=np.int32)
        if pts.ndim!=2 or pts.shape[1]!=2 or len(pts)<3:continue
        x,y,w,h=cv.boundingRect(pts)
        if min(w,h)<12:continue
        guides.append((pts,(x,y,w,h)))
    return guides


def matching_container(contour, guides):
    """A donor loop must align with a verified source contour's position/size.

    Matching compares boxes as a cheap prefilter, then overlap of filled
    polygons. A glyph cavity inside a large balloon cannot pass the area and
    symmetric coverage checks; one missing spur won't defeat the match.
    """
    x,y,w,h=cv.boundingRect(contour)
    for p,(a,b,c,d) in guides:
        inter=max(0,min(x+w,a+c)-max(x,a))*max(0,min(y+h,b+d)-max(y,b))
        if not inter or inter/max(w*h,c*d)<.58:continue
        left,top=min(x,a),min(y,b)
        right,bottom=max(x+w,a+c),max(y+h,b+d)
        if (right-left)*(bottom-top)>5_000_000:continue
        dims=(bottom-top,right-left)
        donor=np.zeros(dims,np.uint8)
        original=np.zeros_like(donor)
        cv.drawContours(donor,[contour],0,1,cv.FILLED,offset=(-left,-top))
        cv.fillPoly(original,[p-[left,top]],1)
        overlap=cv.countNonZero(cv.bitwise_and(donor,original))
        if overlap/max(1,cv.countNonZero(donor),cv.countNonZero(original))>=.65:
            return True
    return False


def structural_rims(gray, alpha, guides, candidate_faces):
    """Protect matched contour lines; never mask the glyphs inside a container."""
    from .roundtrip_ink_fill import lettering_container_hole
    rings=np.zeros(gray.shape,np.uint8)
    contours,hierarchy=cv.findContours(np.uint8((gray<175)&(alpha>.14)),
                                       cv.RETR_TREE,cv.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:return rings>0
    tree=hierarchy[0]
    for i,parent in enumerate(tree[:,3]):
        if parent<0:continue
        c=contours[i]
        known=matching_container(c,guides)
        if not known and not lettering_container_hole(contours,tree,i):continue
        if not known and candidate_faces is not None:
            x,y,w,h=cv.boundingRect(c)
            pocket=cv.drawContours(np.zeros((h,w),np.uint8),contours,i,1,cv.FILLED,offset=(-x,-y))>0
            if (pocket&candidate_faces[y:y+h,x:x+w]).sum()>.25*pocket.sum():
                continue
        cv.drawContours(rings,contours,i,1,5)
    return rings>0

def prune_container_sealed_faces(gray, alpha, guides, faces, groups):
    """Disallow a white cavity sealed only by a verified thin container rim.

    The raw donor can connect two outlined radicals with a balloon boundary.
    Treating all holes of that connected component as white lettering paints
    the non-stroke gap. Use the source-backed guide and a topology witness:
    a narrow rim segment can be removed, the pocket must open/merge into
    paper, and at least one sibling white stroke must remain closed. The
    actual glyph plane is not morphologically opened.
    """
    false=np.zeros(gray.shape,bool); seals=false.copy(); preserve=false.copy()
    if faces is None or not faces.any() or not guides:
        return faces,groups,false,seals,preserve
    raw=(gray<175)&(alpha>.14)
    rim_band=np.zeros(gray.shape,np.uint8)
    for polygon,(_,_,w,h) in guides:
        tolerance=max(5,min(16,round(.020*min(w,h))+3))
        cv.polylines(rim_band,[polygon],True,1,2*tolerance+1)
    band=rim_band>0
    free=np.pad(np.uint8(~raw),1,constant_values=1)
    cv.floodFill(free,None,(0,0),2,flags=4)
    _,labels,stats,_=cv.connectedComponentsWithStats(np.uint8(free[1:-1,1:-1]==1),connectivity=4)
    h,w=gray.shape
    candidates=[]
    for i,(x,y,bw,bh,n) in enumerate(stats[1:],1):
        if n<25:continue
        roi=np.s_[max(0,y-3):min(h,y+bh+3),max(0,x-3):min(w,x+bw+3)]
        hole=labels[roi]==i
        accepted=hole&faces[roi]
        if accepted.sum()<.80*n:continue
        ids,cnt=np.unique(groups[roi][accepted],return_counts=True)
        gid=int(ids[np.argmax(cnt)])
        if not gid:continue
        border=(cv.dilate(np.uint8(hole),np.ones((5,5),np.uint8))>0)&raw[roi]
        candidates.append((gid,i,roi,hole,border,int(n)))
    if not candidates or not any(np.any(border&band[roi]) for _,_,roi,_,border,_ in candidates):
        return faces,groups,false,seals,preserve
    rejected=set()
    for k in (3,5,7):
        opened=cv.morphologyEx(np.uint8(raw),cv.MORPH_OPEN,
                                cv.getStructuringElement(cv.MORPH_ELLIPSE,(k,k)))>0
        witness=np.pad(np.uint8(~opened),1,constant_values=1)
        cv.floodFill(witness,None,(0,0),2,flags=4)
        _,pieces,props,_=cv.connectedComponentsWithStats(np.uint8(witness[1:-1,1:-1]==1),connectivity=4)
        closed=set(); opened_candidates=[]
        for gid,i,roi,hole,border,n in candidates:
            if i in rejected:continue
            vals,cnt=np.unique(pieces[roi][hole],return_counts=True)
            j=int(vals[np.argmax(cnt)])
            expanded=j==0 or props[j,cv.CC_STAT_AREA]>max(3*n,n+400)
            if not expanded:
                closed.add(gid);continue
            if cnt.max()<.92*n:continue
            cut=border&~opened[roi]
            cut_count=int(cut.sum())
            if cut_count<max(6,k) or cut_count>.35*border.sum():continue
            on_guide=cut&band[roi]
            if on_guide.sum()<.80*cut_count:continue
            # A real frame bridge is a supported, elongated thin segment,
            # not a few antialiased corners of an otherwise thick glyph.
            _,segments,segstats,_=cv.connectedComponentsWithStats(np.uint8(on_guide),connectivity=8)
            bridge=np.zeros_like(cut)
            for j,(_,_,sw,sh,sn) in enumerate(segstats[1:],1):
                if sn>=max(8,2*k) and max(sw,sh)>=max(9,2*k+1) and sn<=.6*sw*sh:
                    bridge|=segments==j
                elif sn>=2*k+4 and max(sw,sh)>=3*max(1,min(sw,sh)):
                    bridge|=segments==j
            if bridge.sum()<.75*on_guide.sum():continue
            # The cavity rim only reaches the inner half of a thicker
            # antialiased connector. Remove its full witness-approved
            # thickness nearby; a partial cut could leave the loop closed
            # for the ordinary RGB rendering path.
            reach=cv.dilate(np.uint8(bridge),np.ones((2*k+1,2*k+1),np.uint8))>0
            bridge |= reach & raw[roi] & ~opened[roi] & band[roi]
            opened_candidates.append((gid,i,roi,hole,bridge))
        for gid,i,roi,hole,bridge in opened_candidates:
            if gid not in closed:continue
            rejected.add(i)
            false[roi]|=hole
            seals[roi]|=bridge
            # Preserve the verified robust stroke on both sides of the
            # removed connector. Releasing a false face must not expose
            # the actual adjacent thick glyph to the frame-removal stage.
            near=(cv.dilate(np.uint8(hole),np.ones((2*k+1,2*k+1),np.uint8))>0)
            preserve[roi]|=opened[roi]&near&~bridge
    if not false.any():return faces,groups,false,seals,preserve
    # The mask of a white face may include the 1px black contour. Only
    # remove the false cavity and its immediate boundary, never a sibling.
    trim=(cv.dilate(np.uint8(false),np.ones((3,3),np.uint8))>0)&raw
    keep=faces&~false&~trim
    return keep,np.where(keep,groups,0).astype(groups.dtype),false,seals,preserve


def automatic_outline_paper(gray, alpha, guides, candidate_faces):
    """Find balloon/caption paper for automatic stroke styling only.

    Broken borders around punctuation are reconstructed only in a temporary
    analysis mask. Require real border support and several independent ink
    masses on paper; an ordinary letter counter is not a text container.
    """
    raw=(gray<175)&(alpha>.14)
    paper=np.zeros(gray.shape,np.uint8)
    for polygon,_ in guides:
        cv.fillPoly(paper,[polygon],1)
    if not raw.any():return paper>0
    binary=np.uint8(raw)
    distance=cv.distanceTransform(np.uint8(~raw),cv.DIST_L2,5)
    kernel_limit=max(5,min(15,(round(min(gray.shape)/115)|1)))
    sizes=[1]+[k for k in (5,9,13,15) if k<=kernel_limit]
    for size in sizes:
        seal=(binary if size==1 else
              cv.morphologyEx(binary,cv.MORPH_CLOSE,
                  cv.getStructuringElement(cv.MORPH_ELLIPSE,(size,size))))
        contours, hierarchy=cv.findContours(seal,cv.RETR_TREE,cv.CHAIN_APPROX_SIMPLE)
        if hierarchy is None:continue
        tree=hierarchy[0]
        for i, contour in enumerate(contours):
            parent=tree[i,3]
            if parent<0:continue
            x,y,w,h=cv.boundingRect(contour)
            area=cv.contourArea(contour)
            if min(w,h)<38 or area<4200 or area>.6*gray.size:continue
            immediate_parent=parent
            depth=1
            while tree[parent,3]>=0:
                parent=tree[parent,3];depth+=1
            if depth%2!=1:continue
            win=np.s_[y:y+h,x:x+w]
            bound=cv.drawContours(np.zeros((h,w),np.uint8),contours,i,1,cv.FILLED,offset=(-x,-y))>0
            px=bound.sum()
            if not px or np.count_nonzero(paper[win]&bound)>.985*px:continue
            if candidate_faces is not None and np.count_nonzero(candidate_faces[win]&bound)>.22*px:continue
            rim=cv.drawContours(np.zeros((h,w),np.uint8),contours,i,1,1,offset=(-x,-y))>0
            if (distance[win][rim]<=2.5).mean()<.76:continue
            strokes=bound&raw[win]
            density=float(strokes.sum()/px)
            if not .025<=density<=.48:continue
            # Exclude the border itself. Use unclosed ink so bridging
            # punctuation cannot turn a row of letters into a single island.
            interior=cv.erode(np.uint8(bound),np.ones((7,7),np.uint8),borderType=cv.BORDER_CONSTANT,borderValue=0)>0
            _,_,stats,centers=cv.connectedComponentsWithStats(np.uint8(interior&strokes),connectivity=8)
            n=stats[:,cv.CC_STAT_AREA]
            useful=(n>=max(12,.0007*px))&(n<=.14*px)&(np.minimum(stats[:,2],stats[:,3])>=3)
            useful[0]=False
            if useful.sum()<4:continue
            axis=0 if w>=h else 1
            if np.ptp(centers[useful,axis])<.32*max(w,h):continue
            if useful.sum()<7 and min(w,h)<64 and area<11000:continue
            outer=contours[immediate_parent]
            _,_,ow,oh=cv.boundingRect(outer)
            # The repaired inner contour bends around letters touching the
            # border. Use its matching outer shell when the dimensions and
            # area agree. Reject parent ink joined to a wider neighboring
            # balloon or independent SFX (its shell is too large).
            if (ow<=1.18*w and oh<=1.18*h and
                    cv.contourArea(outer)<=1.38*area):
                cv.drawContours(paper,contours,immediate_parent,1,cv.FILLED)
            else:
                paper[win][bound]=1
    return cv.dilate(paper,np.ones((5,5),np.uint8))>0





def _small_existing_rim(source, donor, box):
    """A missed small balloon with a closely matching original-source rim."""
    x,y,u,v=box;h,w=source.shape[:2]
    bw,bh=u-x,v-y
    if min(bw,bh)<12 or max(bw,bh)>180:return None
    pad=max(24,round(.8*max(bw,bh)))
    l,t,r,b=max(0,x-pad),max(0,y-pad),min(w,u+pad),min(h,v+pad)
    win=np.s_[t:b,l:r]
    original=cv.cvtColor(source[win],cv.COLOR_RGB2GRAY)
    raw=cv.cvtColor(donor[win][...,:3],cv.COLOR_RGB2GRAY)<142
    near=cv.dilate(np.uint8(original<142),np.ones((5,5),np.uint8))>0
    for k in (3,5):
        sealed=cv.morphologyEx(np.uint8(raw),cv.MORPH_CLOSE,np.ones((k,k),np.uint8))
        contours,tree=cv.findContours(sealed,cv.RETR_TREE,cv.CHAIN_APPROX_SIMPLE)
        if tree is None:continue
        for j,c in enumerate(contours):
            if tree[0,j,2]<0:continue
            area=cv.contourArea(c)
            xx,yy,ww,hh=cv.boundingRect(c)
            if not (.82*bw*bh<=area<=3.5*bw*bh and ww>=1.18*bw and hh>=1.02*bh):
                continue
            if cv.pointPolygonTest(c,((x+u)//2-l,(y+v)//2-t),False)<0:continue
            rim=cv.drawContours(np.zeros(raw.shape,np.uint8),contours,j,1,3)>0
            line=rim&raw
            if line.sum()<40 or np.mean(near[line])<.85:continue
            outer=cv.drawContours(np.zeros(raw.shape,np.uint8),contours,j,1,cv.FILLED)
            inner=cv.erode(outer,np.ones((9,9),np.uint8))>0
            _,_,stats,_=cv.connectedComponentsWithStats(np.uint8(inner&raw),connectivity=8)
            ink=stats[1:,cv.CC_STAT_AREA]
            if np.count_nonzero(ink>=12)<2 or np.sum(ink)<40:continue
            return c.reshape(-1,2)+[l,t]
    return None

def added_donor_guides(source, donor, regions, guides):
    """Use existing source-vs-return evidence to detect a newly drawn frame."""
    if source is None:return []
    from .roundtrip_translation_guide import added_outline, open_region
    out=[]
    # A newly drawn guide is an inference, unlike an original detected
    # container. Test independent glyph faces *before* accepting this
    # inference: a compact SFX can have a closed, concave outer contour
    # with several inner strokes which a generic frame finder mistakes for
    # a small speech balloon. Do not let that circular classification
    # erase the black keyline and the white stroke body.
    from .roundtrip_lettering_defaults import opaque_white_faces
    raw_faces=opaque_white_faces(donor[...,:3],containers=guides)
    for region in regions:
        if not open_region(region):continue
        box=region.get('bbox_xyxy')
        if not box:continue
        candidate=added_outline(source,donor[...,:3],box,return_contour=True,include_existing=True)
        if not isinstance(candidate,np.ndarray):
            candidate=_small_existing_rim(source,donor,box)
        if isinstance(candidate,np.ndarray):
            c=candidate.astype(np.int32)
            x,y,w,h=cv.boundingRect(c)
            if w>0 and h>0:
                win=np.s_[y:y+h,x:x+w]
                shell=cv.drawContours(np.zeros((h,w),np.uint8),[c],0,1,cv.FILLED,offset=(-x,-y))>0
                f=raw_faces[win]&shell
                # Direct overlap of a verified white-face group with the
                # actual SFX scope, not just a large white pixel count.
                a,b,u,v=box
                yy,xx=np.ogrid[y:y+h,x:x+w]
                hit=f&(xx>=a)&(xx<u)&(yy>=b)&(yy<v)
                if (hit.sum()>=.24*max(1,(u-a)*(v-b)) and
                        (f.sum()>=.32*shell.sum() or
                         (guides and f.sum()>=.12*shell.sum()))):
                    continue
            if not matching_container(c,[*guides,*out]):
                out.append((c,cv.boundingRect(c)))
    return out

def verified_donor_paper(gray, alpha, guides, *, donor_rgb=None, regions=()):
    """Infer only conventional broad paper with distributed internal text.

    Unverified glyph cavities must not become a guide merely because their
    candidate white-face classifier gives a low score. Analysis requires
    fragmented text on near-convex paper as well as original border support.
    """
    # The same outlined letter may resemble a conventional paper cavity
    # when its disconnected counters look like tiny writing. An independent
    # donor face is stronger evidence than this inferred (not source-backed)
    # container hypothesis. Never let the latter veto the former.
    from .roundtrip_lettering_defaults import opaque_white_faces
    rgb = donor_rgb if donor_rgb is not None else cv.cvtColor(gray, cv.COLOR_GRAY2RGB)
    candidate_faces = opaque_white_faces(rgb, containers=guides)
    candidate=automatic_outline_paper(gray,alpha,(),None)
    contours,_=cv.findContours(np.uint8(candidate),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
    paper=np.zeros(gray.shape,np.uint8)
    inferred=[]
    for contour in contours:
        area=cv.contourArea(contour)
        hull=cv.convexHull(contour)
        if area<4200 or area<.90*cv.contourArea(hull):continue
        if matching_container(contour,guides):continue
        box=cv.boundingRect(contour)
        x,y,w,h=box
        win=np.s_[y:y+h,x:x+w]
        inside=cv.drawContours(np.zeros((h,w),np.uint8),[contour],0,1,cv.FILLED,offset=(-x,-y))>0
        # The provisional closed paper may overlap an already confirmed
        # glyph chamber even where the candidate's dilated outline does
        # not match its true shell. Refuse to infer a destructive guide.
        # A matched white face inside a larger open-lettering envelope
        # is stronger than a speculative paper cavity. Conversely, a
        # newly added actual balloon surrounds its text; do not veto that
        # larger enclosing paper even when the raw face detector errs.
        local_face=np.count_nonzero(inside & candidate_faces[win])
        if local_face>.35*inside.sum():
            for r in regions:
                if r.get('export_kind') not in ('tight_sfx','tight_text','tight_reviewed') or r.get('export_outline'):continue
                shape=r.get('shape') or r.get('bbox_xyxy')
                if shape is None:continue
                b=np.asarray(shape,np.int32)
                if b.ndim>1:b=np.r_[b.min(axis=0),b.max(axis=0)+1]
                l,t,u,v=b
                inter=max(0,min(x+w,u)-max(x,l))*max(0,min(y+h,v)-max(y,t))
                # A rotated returned glyph can lie partly beyond its old
                # detector rectangle. A substantial overlap is sufficient
                # when most of this proposed *paper* is independently
                # verified glyph face and the source region is open SFX.
                if inter>=.42*w*h and w*h<=1.10*(u-l)*(v-t):break
            else:r=None
            if r is not None:continue
        raw=(gray[win]<175)&(alpha[win]>.14)
        inner=cv.erode(np.uint8(inside),np.ones((11,11),np.uint8))>0
        if not inner.any():continue
        density=np.count_nonzero(inner&raw)/np.count_nonzero(inner)
        if not .025<=density<=.22:continue
        # The upstream paper witness already requires multiple disconnected
        # text masses and their distribution across its long axis.
        inferred.append((contour.reshape(-1,2),box))
        paper[win][inside]=1
    return inferred,paper>0


def donor_container_mask(donor, alpha, guides, faces, shells=None, *, inferred_paper=None, regions=()):
    """Suppress donor-only container strokes without clipping text to a box.

    The source polygon or a paper cavity validated by several distinct text
    masses supplies the structural evidence. Match ink along its perimeter,
    not the entire detector rectangle. A detached neighboring letter never
    becomes a container solely because its contour happens to be hollow.
    """
    gray=cv.cvtColor(donor[...,:3],cv.COLOR_RGB2GRAY)
    strong=(gray<175)&(alpha>.14)
    mask=np.zeros(gray.shape,bool)
    if not strong.any():return mask
    h,w=gray.shape
    _,labels,stats,_=cv.connectedComponentsWithStats(np.uint8(strong),connectivity=8)
    if inferred_paper is None:
        _,inferred_paper=verified_donor_paper(gray,alpha,guides,donor_rgb=donor[...,:3],regions=regions)
    detected,_=cv.findContours(np.uint8(inferred_paper),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
    inferred=[(c.reshape(-1,2),cv.boundingRect(c)) for c in detected]
    # Filled inferred-paper geometry has a 2px analysis dilation. The
    # tolerance incorporates it; source polygons themselves are not eroded.
    for polygon,(x,y,bw,bh) in [*guides,*inferred]:
        if min(bw,bh)<12:continue
        tolerance=max(4,min(14,round(.025*min(bw,bh))+3))
        pad=max(tolerance+6,min(40,round(.09*min(bw,bh))))
        l,t,u,v=max(0,x-pad),max(0,y-pad),min(w,x+bw+pad),min(h,y+bh+pad)
        win=np.s_[t:v,l:u]
        points=polygon-[l,t]
        rim=np.zeros((v-t,u-l),np.uint8)
        cv.polylines(rim,[points.astype(np.int32)],True,1,1)
        rim=rim>0
        band=cv.dilate(np.uint8(rim),cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*tolerance+1,)*2))>0
        ink=strong[win]&band
        # Permit split or gapped edges, but require collective border
        # support well beyond the footprint of an ordinary glyph.
        represented=cv.dilate(np.uint8(ink),cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*tolerance+1,)*2))>0
        if np.count_nonzero(rim&represented)<.55*np.count_nonzero(rim):continue
        counts=np.bincount(labels[win][ink],minlength=len(stats))
        chosen=[]
        isolated=[]
        perimeter=int(rim.sum())
        for j in np.flatnonzero(counts):
            if j==0:continue
            sx,sy,sw,sh,n=stats[j]
            # A small independent glyph inside paper may approach the rim
            # at one or two extremities, especially in tiny speech balloons.
            # It does not become structural just by spanning a fraction of
            # that small box: require its actual ink to follow the rim.
            if counts[j]<.60*n and sw<.80*bw and sh<.85*bh:continue
            if (counts[j]>=max(10,.055*(bw+bh)) and
                ((counts[j]>=.72*n and max(sw,sh)>=.18*min(bw,bh)) or sw>=.46*bw or sh>=.46*bh)):
                component=ink&(labels[win]==j)
                support=np.count_nonzero(rim&(cv.dilate(np.uint8(component),
                    cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*tolerance+1,)*2))>0))
                if support<max(14,.09*perimeter):continue
                chosen.append(j)
                if counts[j]>=.90*n and support>=.42*perimeter:
                    isolated.append(j)
        if not chosen:continue
        strokes=ink&np.isin(labels[win],chosen)
        # Split a wide letter that is physically attached to a thin rim.
        # The matched guide authorizes narrow structure only. Preserve
        # thick cores without turning the whole connected component into
        # a deletion mask.
        distance=cv.distanceTransform(np.uint8(strong[win]),cv.DIST_L2,5)
        values=distance[strokes]
        width=max(1.5,min(4.,float(np.quantile(values,.85))))
        thick=distance>=max(3.1,width+1.4)
        protected=cv.dilate(np.uint8(thick),cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*int(np.ceil(width+1))+1,)*2))>0
        # A detached, well-supported complete frame remains a frame even
        # when its line weight is heavier than the usual thin bubble rim.
        if isolated:
            protected &= ~np.isin(labels[win],isolated)
        if shells is not None:
            local_shell=shells[win]>0
            if faces is not None:
                # Recovered contour may retain a skinny connected frame tail.
                # Keep its verified keyline/chamber, not the remote tail.
                chamber_near=cv.dilate(np.uint8(faces[win]),np.ones((15,15),np.uint8))>0
                local_shell &= chamber_near
            protected |= local_shell
        if faces is not None:
            protected |= cv.dilate(np.uint8(faces[win]),np.ones((5,5),np.uint8))>0
        strokes &= ~protected
        # Include antialiased outline edge, but never neighboring strong ink.
        edge=cv.dilate(np.uint8(strokes),np.ones((5,5),np.uint8))>0
        remove=(strokes|(edge&~strong[win]))&~protected
        mask[win]|=remove
        # Complete a verified thin boundary component rather than letting a
        # polygon simplification or a corner outside the guide clip its ink.
        # Do not expand a component containing a proved glyph face/shell.
        # This includes short detached pieces with nearly all their ink on
        # the validated perimeter and a line-like low occupancy.
        guide_distance=cv.distanceTransform(np.uint8(~rim),cv.DIST_L2,5)
        for j in np.flatnonzero(counts):
            if j==0:continue
            sx,sy,sw,sh,n=map(int,stats[j])
            local=labels[win]==j
            removed_count=int(np.count_nonzero(local&remove))
            verified=j in chosen and removed_count>=.45*n
            dist_samples=guide_distance[local]
            fragment=((counts[j]>=.85*n or (counts[j]>=.62*n and n<=.22*sw*sh)) and
                      max(sw,sh)>=max(12,.12*min(bw,bh)) and
                      n<=.34*sw*sh and len(dist_samples) and
                      np.median(dist_samples)<=max(2.5,.68*tolerance))
            if not (verified or fragment):continue
            # Inspect the entire connected stroke, even the tail extending
            # outside the detector's simplified boundary.
            pad2=3
            a,b,c,d=max(0,sx-pad2),max(0,sy-pad2),min(w,sx+sw+pad2),min(h,sy+sh+pad2)
            fullwin=np.s_[b:d,a:c]
            component=labels[fullwin]==j
            if (faces is not None and np.any(component&faces[fullwin])) or (
                shells is not None and np.any(component&(shells[fullwin]>0))):
                continue
            if np.count_nonzero(component)!=n:continue
            colors=np.ptp(donor[fullwin][...,:3],axis=2)[component]
            if np.median(colors)>18:continue
            depth=cv.distanceTransform(np.uint8(component),cv.DIST_L2,5)
            sample=depth[component]
            if np.quantile(sample,.95)>4.5 or sample.max()>6.:continue
            if n>.46*sw*sh:continue
            # Qualification is independent from a user's old selection box.
            # Include faint antialiased border pixels next to this verified
            # complete stroke; do not paint neighboring solid text away.
            fringe=cv.dilate(np.uint8(component),np.ones((5,5),np.uint8))>0
            mask[fullwin]|=component|(fringe&~strong[fullwin])
        if donor.shape[2]==4:
            # Opaque white bubble paper is distinct from independent white
            # letters in RGBA. Remove only near-white connected background
            # filling a large fraction of this verified polygon.
            inside=cv.fillPoly(np.zeros(rim.shape,np.uint8),[points.astype(np.int32)],1)>0
            white=(donor[win][...,:3].min(2)>=230)&(alpha[win]>.01)&inside
            n,lab,st,_=cv.connectedComponentsWithStats(np.uint8(white),connectivity=8)
            for j in range(1,n):
                if st[j,cv.CC_STAT_AREA]>.44*inside.sum():
                    mask[win]|=(lab==j)&~protected
    if regions and mask.any():
        mask &= ~_letter_branches_at_rims(strong, labels, stats, mask, guides, regions)
        # The branch-preservation path can also save a thin continuation
        # of a real frame, particularly if an SFX touches that frame.
        # Remove only independently supported straight remnants and
        # genuine disconnected slivers of a boundary already removed.
        # A verified glyph face protects its actual keyline throughout.
        mask |= _residual_frame_strokes(strong,labels,stats,mask,guides,faces)
    return mask


def _residual_frame_strokes(strong,labels,stats,removed,guides,faces):
    h,w=strong.shape
    out=np.zeros_like(strong)
    if not guides or not removed.any():return out
    if faces is None:faces=np.zeros_like(strong)
    glyph_near=cv.dilate(np.uint8(faces),np.ones((13,13),np.uint8))>0
    depth=cv.distanceTransform(np.uint8(strong),cv.DIST_L2,5)
    # Reuse verified guide provenance: merely being long or near an old
    # detector rectangle is never enough to erase an open text stroke.
    for poly,(x,y,bw,bh) in guides:
        if min(bw,bh)<12:continue
        pad=max(8,min(18,round(.045*min(bw,bh))+7))
        l,t,u,v=max(0,x-pad),max(0,y-pad),min(w,x+bw+pad),min(h,y+bh+pad)
        win=np.s_[t:v,l:u]
        guide=np.zeros((v-t,u-l),np.uint8)
        cv.polylines(guide,[poly-[l,t]],True,1,1)
        distance=cv.distanceTransform(np.uint8(guide==0),cv.DIST_L2,5)
        rim=distance<=max(5,min(12,round(.04*min(bw,bh))+5))
        local=strong[win]&~removed[win]&~glyph_near[win]&rim
        if not local.any():continue
        near_removed=cv.dilate(np.uint8(removed[win]&strong[win]&rim),np.ones((11,11),np.uint8))>0
        if not near_removed.any():continue
        # Rectilinear panel borders can be physically attached to a glyph.
        # Find long truly straight runs away from the accepted face. Only
        # narrow ink at the confirmed guide survives this prefilter.
        length=max(14,min(30,round(.09*max(bw,bh))))
        straight=np.zeros_like(local)
        for kernel in (np.ones((length,1),np.uint8),np.ones((1,length),np.uint8)):
            straight|=cv.morphologyEx(np.uint8(local),cv.MORPH_OPEN,kernel)>0
        if straight.any():
            reach=cv.dilate(np.uint8(straight),np.ones((5,5),np.uint8))>0
            line=reach&local&(depth[win]<=2.8)
            # Existing removal must have operated along this same connected
            # donor boundary, so unrelated long punctuation isn't clipped.
            chosen=np.unique(labels[win][line])
            for ident in chosen:
                if ident and np.any((labels[win]==ident)&removed[win]&rim):
                    out[win]|=line&(labels[win]==ident)
        # An isolated few-pixel shard must actually belong to a mostly
        # erased original connected frame component and still touch the
        # removed outline. No global cleanup of small glyphs or dots.
        rem=local&~out[win]
        _,pieces,ps,_=cv.connectedComponentsWithStats(np.uint8(rem),connectivity=8)
        for i,(_,_,ww,hh,n) in enumerate(ps[1:],1):
            if n>36 or n<2 or min(ww,hh)>8 or n>.68*ww*hh:continue
            piece=pieces==i
            if (piece&near_removed).sum()<.35*n or np.median(distance[piece])>7.:continue
            ids=np.unique(labels[win][piece]);ids=ids[ids>0]
            if len(ids)!=1:continue
            ident=ids[0]
            inherited=(np.count_nonzero((labels[win]==ident)&removed[win])
                       >=.45*stats[ident,cv.CC_STAT_AREA])
            if not inherited:
                # Fragmented antialiased borders may have a detached
                # tiny link between two separately erased source-backed
                # rim segments. Require both neighbors, a thin shard and
                # guide proximity; a dangling punctuation dot is not one.
                vicinity=cv.dilate(np.uint8(piece),np.ones((7,7),np.uint8))>0
                neighbors=np.unique(labels[win][vicinity&removed[win]&rim])
                neighbors=neighbors[(neighbors>0)&(neighbors!=ident)]
                if n>24 or np.median(distance[piece])>5.5 or len(neighbors)<2:continue
            out[win]|=piece
    # Remove antialiased halo only beside the newly proved spur. Never
    # remove any different neighboring strong stroke or protected glyph.
    fringe=cv.dilate(np.uint8(out),np.ones((3,3),np.uint8))>0
    return out|(fringe&~strong&~glyph_near)


def _letter_branches_at_rims(strong, labels, stats, removed, guides, regions):
    """A connected frame may also contain an actual impinging glyph.

    A nearby text box is evidence for a branch, never a clipping aperture:
    select compact, dense ink lying beyond a narrowly estimated frame band
    and recover that branch's original antialiased neighborhood. A long
    frame stroke that only crosses a detector rectangle has no such seed.
    """
    h,w=strong.shape
    preserve=np.zeros_like(strong)
    if not guides:return preserve
    center=np.zeros((h,w),np.uint8)
    for polygon,_ in guides:cv.polylines(center,[polygon],True,1,1)
    dist=cv.distanceTransform(np.uint8(center==0),cv.DIST_L2,5)
    for r in regions:
        if r.get('export_kind') not in ('tight_sfx','tight_text','tight_reviewed') or r.get('export_outline'):continue
        shape=r.get('shape') or r.get('bbox_xyxy')
        if shape is None:continue
        a=np.asarray(shape,np.int32)
        if a.ndim>1:a=np.r_[a.min(axis=0),a.max(axis=0)+1]
        x,y,u,v=map(int,a);x,y,u,v=max(0,x),max(0,y),min(w,u),min(h,v)
        if x>=u or y>=v:continue
        scope=np.s_[y:v,x:u]
        candidates=np.unique(labels[scope][strong[scope]&removed[scope]])
        for j in candidates:
            if j<=0:continue
            bx,by,bw,bh,n=map(int,stats[j])
            if min(bw,bh)<16 or n<55:continue
            # Keep source-backed outline on its own path. A support seed
            # must lie outside the guide's registration tolerance, with
            # both axes significant and multiple actual ink pixels.
            seed=(labels[scope]==j)&(dist[scope]>4.)&strong[scope]
            sy,sx=np.nonzero(seed)
            if len(sx)<18 or np.ptp(sx)<5 or np.ptp(sy)<8:continue
            density=len(sx)/((np.ptp(sx)+1)*(np.ptp(sy)+1))
            if density<.105:continue
            # Restrict the reconstructed branch to the compact seed's true
            # footprint; a frame running along it cannot become the glyph.
            l,t,z,b=max(0,x+sx.min()-3),max(0,y+sy.min()-3),min(w,x+sx.max()+4),min(h,y+sy.max()+4)
            win=np.s_[t:b,l:z]
            origin=np.zeros((b-t,z-l),np.uint8)
            origin[sy+y-t,sx+x-l]=1
            near=cv.dilate(origin,cv.getStructuringElement(cv.MORPH_ELLIPSE,(9,9)))>0
            branch=near&(labels[win]==j)&(dist[win]>1.5)
            if not branch.any():continue
            # Restore fringe only close to the recovered ink, not the
            # frame on/along its source guide centerline.
            fringe=cv.dilate(np.uint8(branch),np.ones((3,3),np.uint8))>0
            preserve[win]|=branch | (fringe&~strong[win]&(dist[win]>1.5))
    return preserve


def text_only_donor(donor, regions, *, source=None):
    """White-backed rendering paths work from a private lettering-only copy."""
    from .roundtrip_full_sheet import white_matte
    from .roundtrip_lettering_defaults import opaque_white_faces,recover_crossing_white_faces
    if not regions:return donor
    guides=source_containers(regions)
    guides=[*guides,*added_donor_guides(source,donor,regions,guides)]
    _,alpha=white_matte(donor)
    gray=cv.cvtColor(donor[...,:3],cv.COLOR_RGB2GRAY)
    inferred,paper=verified_donor_paper(gray,alpha,guides,donor_rgb=donor[...,:3],regions=regions)
    guides=[*guides,*inferred]
    faces,groups=opaque_white_faces(donor[...,:3],containers=guides,return_groups=True)
    # RGB white matte only; explicit RGBA opacity is not inferred.
    false_faces=np.zeros(gray.shape,bool);thin_seals=false_faces.copy();keep_strokes=false_faces.copy()
    if donor.shape[2]==3:
        faces,groups,false_faces,thin_seals,keep_strokes=prune_container_sealed_faces(gray,alpha,guides,faces,groups)
    structure=structural_rims(gray,alpha,guides,faces)
    faces,groups,structure,shells=recover_crossing_white_faces(
        donor[...,:3],faces,groups,structure,containers=guides,return_shells=True)
    faces &= ~false_faces
    removed=donor_container_mask(donor,alpha,guides,faces,shells,inferred_paper=paper,regions=regions)
    removed &= ~keep_strokes
    if thin_seals.any():
        fringe=cv.dilate(np.uint8(thin_seals),np.ones((3,3),np.uint8))>0
        removed |= thin_seals | (fringe & (gray>=175))
    if not removed.any():return donor
    copy=donor.copy()
    copy[removed]=0 if donor.shape[2]==4 else 255
    return copy
