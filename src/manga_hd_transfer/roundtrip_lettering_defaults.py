"""Automatic rendering policies for editable imported lettering layers."""
from __future__ import annotations

import cv2 as cv
import numpy as np


def automatic_white_outline(region, core_rgb, alpha, owned, palette):
    """Return a default white rim only for neutral black, open lettering.

    Black ink already on known paper in a balloon/caption needs no halo.
    An explicit outline width (including zero) is resolved by the caller.
    """
    if (not region or region.get('export_kind') not in ('tight_text', 'tight_sfx', 'tight_reviewed')
            or region.get('export_outline') or 'outline' in palette
            or palette.get('sides', 'auto') != 'auto'):
        return 0
    seed = owned & (alpha >= .55)
    if seed.sum() < 8:
        return 0
    if 'face' in palette:
        color = [int(palette['face'][x:x+2], 16) for x in (1, 3, 5)]
        if max(color) > 50:
            return 0
    elif np.mean(core_rgb[seed].max(axis=1) <= 50) < .84:
        return 0

    return _rim_width(seed,region.get('export_kind'))


def _rim_width(seed, kind=None):
    # Uniform rim: clamp(0.09 em, 2, 4) px (SFX up to 5), where em is
    # the glyph size estimated from the ink extent.  The old
    # stroke-radius*0.65 rule made neighbouring glyphs jump between
    # widths; a fixed fraction of the font size stays even down a
    # vertical column and across horizontal rows.
    from .roundtrip_sfx_backing import estimate_em, outline_width_for_em
    return outline_width_for_em(estimate_em(seed), kind)


def automatic_rim_seed(region, rgb, alpha, owned, palette, paper, face_hint):
    """Classify original strokes, never the composite colors or the whole box.

    A box can contain unfilled black lettering, genuine hollow letters, and
    screen tone. A small counter in one component must not disable a rim on
    its siblings. The same decision applies with white backing toggled off.
    """
    if (not region or region.get('export_kind') not in ('tight_text','tight_sfx','tight_reviewed')
            or 'outline' in palette or palette.get('sides','auto')!='auto'):
        return np.zeros_like(owned),0
    custom=palette.get('face')
    if custom and max(int(custom[i:i+2],16) for i in (1,3,5))>50:
        return np.zeros_like(owned),0
    # Split on solid ink, then attach antialias coverage only to its
    # nearest solid stroke. JPEG fringe bridges cannot make two letters
    # share a paper/face decision merely because they touch in the matte.
    glyph=owned & (alpha>.14)
    solid=glyph & (alpha>=.40)
    count, labels, stats, _=cv.connectedComponentsWithStats(np.uint8(solid),connectivity=8)
    if count>1 and np.any(glyph&~solid):
        from scipy.ndimage import distance_transform_edt
        dist,near=distance_transform_edt(~solid,return_indices=True)
        fringe=glyph&~solid&(dist<=3.)
        labels[fringe]=labels[near[0][fringe],near[1][fringe]]
    seed=np.zeros_like(glyph)
    strong_seed=np.zeros_like(glyph)
    face_skipped=[]  # (win, part, weight): solid parts rejected only as
    # possible hollow-face keylines; rescued below when they turn out to
    # be one radical of an otherwise seeded solid glyph (e.g. 沿, whose
    # right side encloses counters that look like a white face).
    orphan=bool(region.get('_unassigned_style'))
    for i,(x,y,w,h,n) in enumerate(stats[1:],1):
        if n<4:continue
        if orphan and (n<12 or min(w,h)<3 or n<.12*w*h or
                       max(w,h)>.24*min(glyph.shape)):
            # Unassigned sparse frame lines and JPEG speckle are not glyphs.
            continue
        y0,x0=max(0,y-3),max(0,x-3)
        win=np.s_[y0:min(glyph.shape[0],y+h+3),x0:min(glyph.shape[1],x+w+3)]
        part=labels[win]==i
        weight=part&(alpha[win]>=.52)
        n_ink=int(weight.sum())
        if n_ink<3:continue
        # Classify the strong stroke as a whole: do not outline only the
        # part of a dialogue radical that happens to cross a balloon edge.
        if np.count_nonzero(weight&paper[win])>.18*n_ink:continue
        if not custom and np.mean(rgb[win][weight].max(axis=1)<=66)<.76:continue
        if face_hint is not None and np.any(face_hint[win]):
            # A dark island surrounded by a verified white-faced glyph
            # is its existing outline/counter, not a separate solid word.
            # Leave it to the dedicated inner-rim stage (which can inspect
            # actual keyline thickness), rather than add a second outer
            # halo and fill the character's true negative space.
            if np.count_nonzero(weight & face_hint[win])>=.60*n_ink:
                face_skipped.append((win,part,weight));continue
            contours,_=cv.findContours(np.uint8(part),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
            shell=cv.drawContours(np.zeros(part.shape,np.uint8),contours,-1,1,cv.FILLED)>0
            face=face_hint[win]&shell&~part
            if face.sum()>=max(18,.30*n_ink):
                # A credible outlined white face already has a keyline.
                face_skipped.append((win,part,weight));continue
        seed[win]|=part
        strong_seed[win]|=weight
    if face_skipped and seed.any():
        # Sibling rescue: a solid glyph whose counter-enclosing radical
        # was rejected as a hollow face (沿 right side) must still get a
        # rim on that radical, or the white edge breaks along the glyph.
        # A genuinely hollow glyph has no seeded sibling strokes nearby,
        # so it stays unseeded.  Proximity is relative to the part size.
        dist=cv.distanceTransform(np.uint8(~seed),cv.DIST_L2,cv.DIST_MASK_PRECISE)
        for win,part,weight in face_skipped:
            ys,xs=np.nonzero(part)
            if not len(ys):continue
            reach=max(5.,.30*max(ys.max()-ys.min()+1,xs.max()-xs.min()+1))
            if float(dist[win][part].min())<=reach:
                seed[win]|=part;strong_seed[win]|=weight
    return seed,_rim_width(strong_seed,region.get('export_kind')) if strong_seed.any() else 0


def _matched_strip_siblings(gray, neutral, contours, tree, result, groups, containers):
    """Recover a white stroke chamber separated from its external rim by a
    neighbor. It must match a confirmed sibling's own shape AND narrow
    shared wall. Triangular/irregular character apertures and real paper
    never become faces only because they share a parent.
    """
    for i,outer in enumerate(contours):
        if tree[i,2]<0:continue
        x,y,w,h=cv.boundingRect(outer); area=cv.contourArea(outer)
        if min(w,h)<12 or area<120 or w*h>2_500_000:continue
        if matching_container_local(outer,containers):continue
        roi=np.s_[y:y+h,x:x+w];shift=(-x,-y)
        agreed=result[roi]
        if agreed.sum()<.14*area:continue
        children=[];j=int(tree[i,2])
        while j>=0:
            c=contours[j];a=cv.contourArea(c)
            if 16<=a<=.18*area:
                _,(rw,rh),_=cv.minAreaRect(c)
                short,long=sorted((rw,rh)); hull=cv.contourArea(cv.convexHull(c))
                if short>=5 and long>=1.55*short and hull and a/hull>=.90 and a/(short*long)>=.80 and tree[j,2]<0:
                    m=cv.drawContours(np.zeros((h,w),np.uint8),contours,j,1,cv.FILLED,offset=shift)>0
                    if np.count_nonzero(m&(gray[roi]>=185)&neutral[roi])>=.60*a:
                        children.append((j,a,short,long,m,bool(np.count_nonzero(m&agreed)>=.75*m.sum())))
            j=int(tree[j,0])
        peers=[e for e in children if e[5]]
        if not peers:continue
        # The parent must carry multiple independently confirmed chambers,
        # not a single paper contour with one outlined character.
        n,_,stats,_=cv.connectedComponentsWithStats(np.uint8(agreed),connectivity=4)
        if np.count_nonzero(stats[1:,cv.CC_STAT_AREA]>=max(14,.006*area))<2:continue
        distance=cv.distanceTransform(np.uint8(~agreed),cv.DIST_L2,5)
        for j,a,short,long,m,known in children:
            if known:continue
            if not any(.60<=a/z<=1.60 and .65<=short/b<=1.50 and .65<=long/c<=1.50
                       for _,z,b,c,_,_ in peers):continue
            rim=cv.drawContours(np.zeros((h,w),np.uint8),contours,j,1,1,offset=shift)>0
            if np.quantile(distance[rim],.25)>max(2.5,.48*short):continue
            # A closed compact white stroke, not a guessed result-image
            # region. Preserve its AA rim and let compositing keep black ink.
            result[roi]|=m
            if groups is not None:groups[roi][m]=i+1


def matching_container_local(contour, containers):
    from .roundtrip_lettering_topology import matching_container
    return matching_container(contour, containers)


def _is_uniform_strip_chamber(mask, accepted=None):
    """True for a stroke chamber cut by a divider, False for a pocket.

    A genuine narrow face chamber is the slice of a glyph stroke between
    two roughly parallel walls (a keyline and a divider, or two
    dividers), so its width along its long axis is near-constant, and
    it shares that thin divider wall with an already accepted face
    chamber of the same glyph.  The background pocket enclosed where
    neighbouring glyph outlines touch is a wedge tapering to where the
    outlines meet, and it sits *outside* both glyphs: the nearest
    accepted face is a full keyline thickness away across the whole
    shared border.  Brightness cannot separate the two on a white
    donor sheet -- both are paper-white -- but width-profile
    consistency (the SWT stroke-width witness) plus the shared-wall
    distance can.  Conservative by design: this only gates a rescue
    path, so a rejected chamber simply keeps the verdict of the main
    per-chamber gates.
    """
    ys,xs=np.nonzero(mask)
    if len(xs)<12:
        return False
    pts=np.column_stack([xs,ys]).astype(np.float64)
    pts-=pts.mean(axis=0)
    cov=np.cov(pts.T)
    vals,vecs=np.linalg.eigh(cov)
    long_axis=vecs[:,int(np.argmax(vals))]
    proj=pts@long_axis
    span=float(proj.max()-proj.min())
    if span<6:
        return False
    # Width profile: pixel count per unit bin along the long axis.
    bins=np.arange(proj.min(),proj.max()+1.0,1.0)
    profile,_=np.histogram(proj,bins=bins)
    profile=profile[profile>0].astype(np.float64)
    if len(profile)<5:
        return False
    if profile.mean()<=0:
        return False
    # Elongation from the profile itself: length over mean width.
    if len(profile)/profile.mean()<1.7:
        return False
    if float(profile.std()/profile.mean())>.30:
        return False
    if accepted is not None and np.any(accepted):
        # Shared-wall witness: a quarter of the chamber rim must lie
        # within a divider thickness of an accepted face.  A pocket
        # outside the glyphs is a full keyline away everywhere.
        dist=cv.distanceTransform(np.uint8(~accepted),cv.DIST_L2,5)
        rim=mask&~(cv.erode(np.uint8(mask),np.ones((3,3),np.uint8))>0)
        if rim.any() and float(np.quantile(dist[rim],.25))>.45*profile.mean()+1.:
            return False
    return True


def opaque_white_faces(donor, blocked=None, *, containers=(), return_groups=False):
    """Recover the white face of outlined glyphs from the donor, not the plate.

    A drawn outline carries at least one sizeable white stroke chamber whose
    boundary runs near the outer stroke rim. Joining radicals (or neighbouring
    letters) makes the *far* side of a chamber deep, so measure the near
    quarter rather than rejecting by maximum wall thickness. Tiny disconnected
    ink islands inside a letter are counters, not a reason to paint its face
    transparent. Large container cavities and solid-bold counters are not faces.
    """
    gray=cv.cvtColor(donor,cv.COLOR_RGB2GRAY)
    # Compare the exact RGB channel range using elementwise ufuncs.
    # This avoids reducing millions of length-three vectors per page.
    high=np.maximum(np.maximum(donor[...,0],donor[...,1]),donor[...,2])
    low=np.minimum(np.minimum(donor[...,0],donor[...,1]),donor[...,2])
    neutral=(high-low)<24
    solid=gray<175
    contours,hierarchy=cv.findContours(np.uint8(solid),cv.RETR_TREE,cv.CHAIN_APPROX_SIMPLE)
    result=np.zeros_like(solid)
    groups=np.zeros(gray.shape,np.int32) if return_groups else None
    if hierarchy is None:return (result,groups) if return_groups else result
    from .roundtrip_lettering_topology import matching_container
    from .roundtrip_ink_fill import nested_glyph_counter_cluster
    tree=hierarchy[0]
    h,w=gray.shape
    budget=max(300_000,4*h*w)
    accepted_foreground=set()
    accepted_outers=set()
    ambiguous_paper=set()
    for i,outer in enumerate(contours):
        if tree[i,2]<0:continue
        x,y,bw,bh=cv.boundingRect(outer)
        area=cv.contourArea(outer)
        if min(bw,bh)<4 or area<12 or bw*bh>min(2_500_000,budget):
            continue
        if x<=0 or y<=0 or x+bw>=w or y+bh>=h:continue
        # Nested foreground islands have their own glyph contours. Both can
        # be examined without mistaking the containing white cavity for ink.
        depth=0
        parent=tree[i,3]
        nested=False
        uncertain_parent=False
        while parent>=0:
            depth+=1
            nested |= int(parent) in accepted_foreground
            uncertain_parent |= int(parent) in ambiguous_paper
            parent=tree[parent,3]
        if depth%2:continue
        if matching_container(outer,containers):continue
        budget-=bw*bh
        shape=(bh,bw);shift=(-x,-y)
        roi=np.s_[y:y+bh,x:x+bw]
        silhouette=cv.drawContours(np.zeros(shape,np.uint8),contours,i,1,cv.FILLED,offset=shift)
        distance=cv.distanceTransform(np.pad(silhouette,1),cv.DIST_L2,5)[1:-1,1:-1]
        # Estimate ratio to the short dimension, not a fixed maximum stroke
        # size. Large outlined SFX obey the same geometry as small ones.
        slim=max(4.8,2.+.121*min(bw,bh))
        candidates=[]
        chambers_with_ink=[]
        j=tree[i,2]
        while j>=0:
            a=cv.contourArea(contours[j]);candidate=j
            j=tree[j,0]
            if a<max(2,min(8,.009*area)) or a>.95*area:continue
            if matching_container(contours[candidate],containers):continue
            inside=cv.drawContours(np.zeros(shape,np.uint8),contours,candidate,1,cv.FILLED,offset=shift)>0
            fill=inside & (gray[roi]>=185) & neutral[roi]
            if fill.sum()<max(2,min(8,.028*area),.41*a):continue
            rim=cv.drawContours(np.zeros(shape,np.uint8),contours,candidate,1,1,offset=shift)>0
            samples=distance[rim]
            near=float(np.quantile(samples,.15))
            if near>slim and a<.034*area:continue
            child=tree[candidate,2];islands=[]; holes=[]
            outlined_islands=0
            while child>=0:
                aa=cv.contourArea(contours[child])
                if aa>=max(7,min(12,.012*a)):
                    islands.append(aa)
                    genuine_inner=False
                    descendant=tree[child,2]
                    while descendant>=0:
                        harea=cv.contourArea(contours[descendant])
                        if harea>=1:
                            holes.append((descendant,harea))
                        # Count independent outlined islands, not raw nested
                        # contours: tiny raster/AA pinholes within one dark
                        # divider cannot turn a thin outlined glyph's broad
                        # face into a speech balloon. Preserve the full list
                        # for subtracting its real negative spaces below.
                        if harea>=max(9.,.05*aa):
                            genuine_inner=True
                        descendant=tree[descendant,0]
                    outlined_islands+=int(genuine_inner)
                child=tree[child,0]
            # A broad white container carrying several independent outlined
            # objects is not one glyph. A compact chamber with nested black
            # strokes can still be a white letter face.
            compact_counters=nested_glyph_counter_cluster(contours,tree,candidate) if len(islands)>=4 else False
            # A broad compound white stroke may contain several counter
            # outlines, e.g. radicals joined in one sweeping keyline. It is
            # not distributed printed text on paper when the main chamber
            # itself is markedly concave and almost all its perimeter runs
            # uniformly close to the same outer shell. Keep convex paper
            # (including three independent nested words) subject to the
            # ordinary independent-island rejection.
            hull=max(1.,cv.contourArea(cv.convexHull(contours[candidate])))
            outer_hull=max(1.,cv.contourArea(cv.convexHull(outer)))
            compound_shell=(a>.55*area and a/hull<.88 and area/outer_hull<.94
                            and near<=slim and np.quantile(samples,.85)<=1.65*max(1.,near))
            suspect=(not compact_counters and not compound_shell and (len(islands)>=7 or
                     (len(islands)>=3 and len(holes)>=2 and
                      (max(islands)>.20*a or sum(islands)>.44*a
                       or (outlined_islands>=3 and a>.74*area)))))
            payload=(candidate,a,near,inside,holes,islands)
            if suspect:chambers_with_ink.append(payload)
            else:candidates.append(payload)
        if not candidates:continue
        accepted_area=sum(a for _,a,_,_,_,_ in candidates)
        if accepted_area<max(6,.10*area):continue
        near_group=[near for _,a,near,_,_,_ in candidates
                    if a>=max(6,.018*area) and near<=slim]
        if not near_group:continue
        typical=min(near_group)
        short=min(bw,bh)
        near_limit=(max(2.05,.078*short+.28) if uncertain_parent else max(3.1,.091*short+.5))
        strong=sum(a>=max(16,.025*area) and near<=max(3.,1.5*typical) for _,a,near,_,_,_ in candidates)
        if nested and strong<2:continue
        if strong>=2:candidates.extend(chambers_with_ink)
        # Estimate the black-wall thickness to confirmed sibling chambers
        # as well as to the outside perimeter. An interior radical can be
        # far from the outside while sharing a narrow wall with the same glyph.
        shared_distance=None
        if strong>=2 and typical<=max(3.8,.075*short):
            remaining=silhouette.copy()
            for _,a,near,face,_,_ in candidates:
                if a>=.022*area and near<=1.50*typical:
                    remaining[face]=0
            shared_distance=cv.distanceTransform(np.pad(remaining,1),cv.DIST_L2,5)[1:-1,1:-1]
        # Thick filled glyphs also have holes (中, 國, etc.). When no chamber
        # consistently follows a thin outer rim, require stronger evidence
        # than a simple paper hole: multiple substantial outlined chambers,
        # in a connected form with an elongation or a nested stem.
        elong=max(bw,bh)/short
        thick_group=strong>=2 and accepted_area>=.24*area and elong>=1.45
        selected=[]
        for candidate,a,near,inside,holes,islands in candidates:
            # A single wide white chamber with a uniformly thin surrounding
            # keyline can be the whole face of a glyph even without siblings.
            bwht=a/area
            # Small outlined punctuation has a substantial, consistently
            # narrow rim; area alone can land just below a rounding cutoff.
            uniform_rim=False
            if bwht>=.50 and typical<=slim and typical<=.15*short:
                rim=cv.drawContours(np.zeros(shape,np.uint8),contours,candidate,1,1,offset=shift)>0
                outer_dist=distance[rim]
                uniform_rim=np.quantile(outer_dist,.85)<=1.5*max(1.,near)
            simple_chamber=((bwht>=.54 or uniform_rim) and not holes and
                            (not islands or sum(islands)<.22*a) and typical<=slim)
            if typical>near_limit and not (thick_group or simple_chamber or (nested and strong>=2)):continue
            if (not nested and strong>=2 and a<.045*area
                    and near>max(4.2,1.55*typical+.2)):
                continue
            if near>max(2.8,1.80*typical+1.5) and not (.24*area<a and strong>=2):
                if shared_distance is None or a<.032*area:continue
                rim=cv.drawContours(np.zeros(shape,np.uint8),contours,candidate,1,1,offset=shift)>0
                if np.quantile(shared_distance[rim],.25)>2.65*typical:continue
            # Small isolated print floating inside an obvious large paper
            # region should not force that paper region opaque.
            if (len(candidates)==1 and len(islands)==1 and holes
                and islands[0]<.24*a and a>.65*area):
                ambiguous_paper.add(int(candidate))
                continue
            if a<max(4,.008*area) and near>max(2.4,1.2*typical):continue
            selected.append((candidate,a,inside,holes))
        # Draw each full enclosed chamber. Keep counters separate from the
        # white face, even when an internal stroke bisects one radical.
        for candidate,a,inside,holes in selected:
            for child,harea in holes:
                if harea<1:continue
                # Counter of an already outlined glyph, not its white face:
                # subtract it from the backing so the aperture stays open.
                counter=cv.drawContours(np.zeros(shape,np.uint8),contours,child,1,cv.FILLED,offset=shift)>0
                # The contour stops on the counter wall. One pixel of fringe
                # beside a small counter, and two beside a large one, is the
                # antialias that otherwise stays as a pale rim. The radius
                # follows the hole, so a thin face is not given a fixed bite.
                radius=2 if harea>=120 else 1
                kernel=cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*radius+1,2*radius+1))
                counter=cv.dilate(np.uint8(counter),kernel)>0
                inside &= ~counter
            result[roi]|=inside
            if groups is not None:groups[roi][inside]=i+1
            accepted_foreground.add(int(candidate))
            accepted_outers.add(int(i))
    # Complete narrow face chambers of an already verified hollow glyph.
    # Dense radicals (e.g. the right side of a white-faced glyph) split
    # the face into thin horizontal/vertical chambers; the per-chamber
    # wall/area gates above reject the narrowest ones, leaving grey
    # transparent strips inside an otherwise white glyph.  A bright
    # neutral chamber enclosed by the SAME outer keyline that already
    # contributed accepted face is part of that face, whatever its
    # width -- the same contour-nesting witness, applied per glyph.
    # Chambers of outers with no accepted face (solid counters, paper)
    # are never touched.  Nesting alone is not enough, though: where
    # neighbouring glyph outlines touch, the background pocket between
    # them is enclosed by the same outer keyline and is just as bright
    # on the donor sheet.  Only a uniform-width strip chamber (a stroke
    # slice between parallel walls) is completed; wedge-shaped pockets
    # and counters stay transparent so the plate shows through.
    for i,outer in enumerate(contours):
        if i not in accepted_outers or tree[i,2]<0:
            continue
        x,y,bw,bh=cv.boundingRect(outer)
        area=cv.contourArea(outer)
        if area<40:
            continue
        roi=np.s_[y:y+bh,x:x+bw];shift=(-x,-y)
        j=int(tree[i,2])
        while j>=0:
            candidate=j;j=int(tree[j,0])
            if candidate in accepted_foreground:
                continue
            a=cv.contourArea(contours[candidate])
            if a<3 or a>.30*area:
                continue
            if matching_container(contours[candidate],containers):
                continue
            inside=cv.drawContours(np.zeros((bh,bw),np.uint8),contours,candidate,1,cv.FILLED,offset=shift)>0
            bright=inside&(gray[roi]>=185)&neutral[roi]
            if bright.sum()<max(3,.55*a):
                continue
            if np.count_nonzero(bright&result[roi])>=.80*bright.sum():
                continue
            if not _is_uniform_strip_chamber(inside,result[roi]):
                continue
            # Keep real counters/dividers inside the chamber open.
            child=tree[candidate,2]
            while child>=0:
                if cv.contourArea(contours[child])>=1:
                    counter=cv.drawContours(np.zeros((bh,bw),np.uint8),contours,child,1,cv.FILLED,offset=shift)>0
                    counter=cv.dilate(np.uint8(counter),np.ones((3,3),np.uint8))>0
                    inside&=~counter
                child=int(tree[child,0])
            add=inside&(gray[roi]>=160)&neutral[roi]
            result[roi]|=add
            if groups is not None:groups[roi][add]=i+1
            accepted_foreground.add(int(candidate))
    # An independent rounded stroke can have a thick keyline relative to
    # its short dimension. It resembles a filled glyph counter in isolation.
    # Nearby already-verified outlined strokes of matching geometry make
    # the otherwise ambiguous capsule a recoverable white stroke.
    _contextual_capsule_faces(gray,neutral,contours,tree,result,groups,containers)
    _matched_strip_siblings(gray,neutral,contours,tree,result,groups,containers)
    if blocked is not None:result &= ~blocked
    if groups is not None:
        groups[~result]=0
        return result,groups
    return result




def _contextual_capsule_faces(gray, neutral, contours, tree, result, groups, containers):
    """Recover a detached thick-outlined short stroke beside confirmed faces.

    A single convex elongated shell and a concentric, similarly aligned
    white chamber with uniform wall thickness distinguish a capsule from
    internal counters of bold ideographs. Independent nearby white-stroke
    evidence is required; learned page labels or OCR strings are not used.
    """
    if not result.any():
        return
    from .roundtrip_lettering_topology import matching_container
    # Freeze the prior evidence: candidates cannot recursively confirm one
    # another and turn an arbitrary row of solid counters into white strokes.
    distance_to_peer=cv.distanceTransform(np.uint8(~result),cv.DIST_L2,5)
    h,w=gray.shape
    for i,outer in enumerate(contours):
        j=int(tree[i,2])
        if tree[i,3]>=0 or j<0 or tree[j,0]>=0 or tree[j,2]>=0:
            continue
        x,y,bw,bh=cv.boundingRect(outer)
        if min(bw,bh)<7 or bw*bh>min(250_000,.025*h*w):
            continue
        if x<=0 or y<=0 or x+bw>=w or y+bh>=h:
            continue
        area=cv.contourArea(outer);inside_area=cv.contourArea(contours[j])
        if area<40 or not .30<=inside_area/max(area,1)<=.70:
            continue
        if area<.92*cv.contourArea(cv.convexHull(outer)) or inside_area<.88*cv.contourArea(cv.convexHull(contours[j])):
            continue
        (cx,cy),(aw,ah),_=cv.minAreaRect(outer)
        (ix,iy),(cw,ch),_=cv.minAreaRect(contours[j])
        short,long=sorted((aw,ah));inner_short,inner_long=sorted((cw,ch))
        if (short<5 or long/short<1.90 or inner_short<3 or inner_long/inner_short<1.75
                or not .48<=inner_short/short<=.82 or not .60<=inner_long/long<=.91):
            continue
        if np.hypot(cx-ix,cy-iy)>.13*short:
            continue
        if matching_container(outer,containers) or matching_container(contours[j],containers):
            continue
        win=np.s_[y:y+bh,x:x+bw]
        shape=(bh,bw);shift=(-x,-y)
        shell=cv.drawContours(np.zeros(shape,np.uint8),contours,i,1,cv.FILLED,offset=shift)>0
        cavity=cv.drawContours(np.zeros(shape,np.uint8),contours,j,1,cv.FILLED,offset=shift)>0
        if np.any(result[win]&cavity):
            continue
        if np.count_nonzero(cavity&(gray[win]>=185)&neutral[win])<.65*inside_area:
            continue
        rim=cv.drawContours(np.zeros(shape,np.uint8),contours,j,1,1,offset=shift)>0
        thickness=cv.distanceTransform(np.pad(np.uint8(shell),1),cv.DIST_L2,5)[1:-1,1:-1]
        lo,mid,hi=np.percentile(thickness[rim],(10,50,90))
        if lo<1.5 or hi>1.45*lo or hi>.36*short or inner_short<1.8*mid:
            continue
        if distance_to_peer[win][shell].min()>max(7.,2.65*mid):
            continue
        result[win]|=cavity
        if groups is not None:
            groups[win][cavity]=i+1

def atomic_face_owners(groups, ink_owner, alpha, structural, unassigned, *, protected_owners=()):
    """Assign the complete keyline's accepted chambers, or none of them.

    A per-pixel distance to ink cuts the same glyph face between two boxes.
    Vote from contour ink, then reject an ambiguous group as a whole rather
    than alter either neighbor. Disjoint chambers keep their own topology;
    the label is shared only to make their application atomic.
    """
    out=np.zeros(groups.shape,np.int32)
    kernel=np.ones((3,3),np.uint8)
    yy,xx=np.nonzero(groups)
    if not len(yy):return out
    _, labels=np.unique(groups[yy,xx],return_inverse=True)
    n=int(labels.max())+1
    left=np.full(n,groups.shape[1]); top=np.full(n,groups.shape[0])
    right=np.zeros(n,dtype=int); bottom=right.copy()
    for target,values,op in ((left,xx,np.minimum),(top,yy,np.minimum),
                             (right,xx,np.maximum),(bottom,yy,np.maximum)):
        op.at(target,labels,values)
    gids=np.zeros(n,dtype=np.int32)
    gids[labels]=groups[yy,xx]
    for gid,x,y,u,v in zip(gids,left,top,right,bottom):
        win=np.s_[max(0,y-2):v+3,max(0,x-2):u+3]
        chamber=groups[win]==gid
        if np.any(chamber & structural[win]):
            continue
        boundary=(cv.dilate(np.uint8(chamber),kernel)>0)&~chamber&~structural[win]
        # The detector is an editing aid, not permission to render ink.
        # Unassigned solid keyline ink must vote too; otherwise entire
        # outlined SFX outside the original boxes lose their white face.
        # Require stronger evidence for an orphan rim than for a reviewed
        # owner so residual JPEG matte cannot claim an entire chamber.
        sample=boundary&(ink_owner[win]>0)&(
            ((ink_owner[win]!=unassigned)&(alpha[win]>=.22))|
            ((ink_owner[win]==unassigned)&(alpha[win]>=.30)))
        if not sample.any():continue
        values,counts=np.unique(ink_owner[win][sample],return_counts=True)
        preferred=int(np.argmax(counts))
        owner=int(values[preferred])
        if counts[preferred] < .65*counts.sum():continue
        if owner==unassigned:
            # A detector-free rectangular frame can have the same very thin
            # wall as a hollow letter. Reject only page-spanning, nearly
            # rectangular empty chambers, with no glyph-shaped interior
            # detail. This is independent of fixed pixel sizes and retains
            # the genuine large irregular keylines of open lettering.
            extent_y,extent_x=chamber.shape
            if np.count_nonzero(chamber)>.10*groups.size and max(
                    extent_x/groups.shape[1],extent_y/groups.shape[0])>.72:
                cs,_=cv.findContours(np.uint8(chamber),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
                if len(cs)==1:
                    c=cs[0]
                    (_, _),(rw,rh),_=cv.minAreaRect(c)
                    if min(rw,rh)>0 and cv.contourArea(c)>.94*rw*rh and (
                            max(rw,rh)/min(rw,rh)>2.1):
                        continue
            if protected_owners and np.any(sample & np.isin(ink_owner[win],protected_owners)):
                continue
        foreign=(ink_owner[win]>0)&(ink_owner[win]!=owner)&(
            (ink_owner[win]!=unassigned)|(alpha[win]>=.42))
        # A joined panel outline, neighbouring keyline or antialiased divider
        # can put a few foreign stroke pixels inside an otherwise coherent
        # white chamber. Never reject the whole backing on that evidence
        # alone. Preserve each existing stroke's ownership and only share its
        # own backing with that stroke; distinct competing chambers still
        # defer the whole group below.
        foreign_core=chamber&foreign&(alpha[win]>=.42)
        mixed=False
        if foreign_core.any():
            inside_ink=chamber&(alpha[win]>=.42)
            protected=np.isin(ink_owner[win],protected_owners) if protected_owners else np.zeros_like(chamber)
            if np.any(foreign_core&protected) or owner in protected_owners:continue
            if foreign_core.sum()>.20*max(1,inside_ink.sum()):continue
            mixed=True
        # A small chamber with its own strong rim cannot be appropriated by a
        # high vote from a larger sibling. Check adjacent foreign rim here.
        if np.any(sample&foreign):
            _,parts,_,_=cv.connectedComponentsWithStats(np.uint8(chamber),connectivity=4)
            for component in range(1,int(parts.max())+1):
                ring=cv.dilate(np.uint8(parts==component),kernel)>0
                touch=ring&sample
                if np.any(touch) and np.count_nonzero(touch&foreign)>.25*np.count_nonzero(touch):
                    break
            else:
                out[win][chamber]=owner
                if mixed:
                    # The white behind a pre-existing foreign stroke belongs
                    # to that stroke, not a later compositing layer.
                    spill=chamber&foreign&(alpha[win]>=.14)
                    out[win][spill]=ink_owner[win][spill]
            continue
        out[win][chamber]=owner
        if mixed:
            spill=chamber&foreign&(alpha[win]>=.14)
            out[win][spill]=ink_owner[win][spill]
    return out


def verified_outline_apertures(donor, automatic_faces):
    """Closed negative spaces of already verified outlined lettering.

    A bright chamber nested in a dark island surrounded by an already
    verified white glyph face is a true character aperture, not another
    opaque white stroke. A very small, deeply inset gap between multiple
    confirmed white strokes of the same shell is another such aperture.
    Preserve those spaces in all fill modes, while ordinary solid glyph
    counters can still be filled deliberately. The raw contour tree and
    verified face evidence are both required, so unrelated lettering in a
    genuine balloon is not reclassified solely by its nesting depth.
    """
    if automatic_faces is None or not np.any(automatic_faces):
        return np.zeros(donor.shape[:2],bool)
    gray=cv.cvtColor(donor,cv.COLOR_RGB2GRAY)
    raw=gray<175
    contours,hierarchy=cv.findContours(np.uint8(raw),cv.RETR_TREE,cv.CHAIN_APPROX_SIMPLE)
    result=np.zeros(raw.shape,bool)
    if hierarchy is None:return result
    tree=hierarchy[0]
    for island,outer in enumerate(contours):
        first=int(tree[island,2])
        if first<0:continue
        # Process only a dark foreground contour.
        depth=0;parent=island
        while tree[parent,3]>=0:
            depth+=1;parent=int(tree[parent,3])
        if depth%2:continue
        x,y,w,h=cv.boundingRect(outer)
        if min(w,h)<4 or w*h>2_500_000:continue
        win=np.s_[y:y+h,x:x+w];shift=(-x,-y)
        shell=cv.drawContours(np.zeros((h,w),np.uint8),contours,island,1,cv.FILLED,offset=shift)>0
        faces=automatic_faces[win]
        if not np.any(shell&faces):continue
        dark=shell & raw[win];ndark=int(dark.sum())
        surrounding=(cv.dilate(np.uint8(shell),np.ones((5,5),np.uint8))>0)&~shell
        nested=(depth>=2 and ndark>=8 and np.count_nonzero(dark & faces)>=.60*ndark
                and (not surrounding.any() or np.count_nonzero(surrounding & faces)>=.35*surrounding.sum()))
        # When the letter outline is one joined connected skeleton, its
        # genuine white strokes and small internal gaps are sibling holes.
        # Estimate the *actual* stroke wall width solely from the confirmed
        # sizeable white siblings, not from a fixed pixel size.
        if not nested:
            area=cv.contourArea(outer)
            if area<80 or np.count_nonzero(shell&faces)<.26*shell.sum():continue
            distance=cv.distanceTransform(np.pad(np.uint8(shell),1),cv.DIST_L2,5)[1:-1,1:-1]
            witnesses=[]
        children=[];j=first
        while j>=0:
            hole=cv.drawContours(np.zeros((h,w),np.uint8),contours,j,1,cv.FILLED,offset=shift)>0
            white=hole & ~raw[win]
            n=int(white.sum())
            known=np.count_nonzero(white&faces)/max(1,n)
            if n>=3:
                if nested:
                    if known<=.20:result[win]|=white&~faces
                else:
                    a=cv.contourArea(contours[j])
                    rim=cv.drawContours(np.zeros((h,w),np.uint8),contours,j,1,1,offset=shift)>0
                    if rim.any():
                        near=float(np.quantile(distance[rim],.15))
                        if known>=.80 and a>=max(12,.03*area):
                            witnesses.append((a,near))
                        elif known<=.10 and a<=.018*area:
                            children.append((a,near,white))
            j=int(tree[j,0])
        if not nested and len(witnesses)>=2:
            typical=float(np.median([v for _,v in witnesses]))
            ring_k=cv.getStructuringElement(cv.MORPH_ELLIPSE,(7,7))
            for _,near,white in children:
                if near>max(3.,1.80*typical):
                    ring=(cv.dilate(np.uint8(white),ring_k)>0)&~white
                    if ring.any() and np.count_nonzero(ring&faces)>=.35*ring.sum():
                        result[win]|=white&~faces
    return result


def explicit_white_topology(donor, blocked=None, *, containers=(), automatic_faces=None,
                            protected_apertures=None):
    """Recover the white face of outlined glyphs from the donor, not the plate.

    A drawn outline carries at least one sizeable white stroke chamber whose
    boundary runs near the outer stroke rim. Joining radicals (or neighbouring
    letters) makes the *far* side of a chamber deep, so measure the near
    quarter rather than rejecting by maximum wall thickness. Tiny disconnected
    ink islands inside a letter are counters, not a reason to paint its face
    transparent. Large container cavities and solid-bold counters are not faces.
    """
    gray=cv.cvtColor(donor,cv.COLOR_RGB2GRAY)
    # Compare the exact RGB channel range using elementwise ufuncs.
    # This avoids reducing millions of length-three vectors per page.
    high=np.maximum(np.maximum(donor[...,0],donor[...,1]),donor[...,2])
    low=np.minimum(np.minimum(donor[...,0],donor[...,1]),donor[...,2])
    neutral=(high-low)<24
    solid=gray<175
    contours,hierarchy=cv.findContours(np.uint8(solid),cv.RETR_TREE,cv.CHAIN_APPROX_SIMPLE)
    # Explicit fill may accept more evidence than Auto, but never lose a
    # face already verified by the scalable automatic topology. In
    # particular a large outlined glyph must not silently hit a legacy
    # manual-path area ceiling.
    result=(opaque_white_faces(donor,blocked=blocked,containers=containers)
            if automatic_faces is None else np.asarray(automatic_faces,dtype=bool).copy())
    if protected_apertures is None:protected_apertures=verified_outline_apertures(donor,result)
    if hierarchy is None:return result
    from .roundtrip_lettering_topology import matching_container
    from .roundtrip_ink_fill import nested_glyph_counter_cluster
    tree=hierarchy[0]
    h,w=gray.shape
    for i,outer in enumerate(contours):
        if tree[i,2]<0 or matching_container(outer,containers):continue
        x,y,bw,bh=cv.boundingRect(outer)
        area=cv.contourArea(outer)
        if min(bw,bh)<8 or area<30 or area>45_000 or bw*bh>75_000:
            continue
        if x<=0 or y<=0 or x+bw>=w or y+bh>=h:continue
        # Nested foreground islands have their own glyph contours. Both can
        # be examined without mistaking the containing white cavity for ink.
        depth=0
        parent=tree[i,3]
        while parent>=0:
            depth+=1
            parent=tree[parent,3]
        if depth%2:continue
        shape=(bh,bw);shift=(-x,-y)
        roi=np.s_[y:y+bh,x:x+bw]
        silhouette=cv.drawContours(np.zeros(shape,np.uint8),contours,i,1,cv.FILLED,offset=shift)
        distance=cv.distanceTransform(np.pad(silhouette,1),cv.DIST_L2,5)[1:-1,1:-1]
        slim=max(4.8,min(17.,2.+.086*min(bw,bh)))
        candidates=[]
        chambers_with_ink=[]
        j=tree[i,2]
        while j>=0:
            a=cv.contourArea(contours[j]);candidate=j
            j=tree[j,0]
            if a<16 or a>.91*area or matching_container(contours[candidate],containers):continue
            inside=cv.drawContours(np.zeros(shape,np.uint8),contours,candidate,1,cv.FILLED,offset=shift)>0
            fill=inside & (gray[roi]>=185) & neutral[roi]
            if fill.sum()<max(12,.61*a):continue
            rim=cv.drawContours(np.zeros(shape,np.uint8),contours,candidate,1,1,offset=shift)>0
            samples=distance[rim]
            near=float(np.quantile(samples,.25))
            if near>slim:continue
            child=tree[candidate,2];islands=[]; outlined_islands=0
            while child>=0:
                aa=cv.contourArea(contours[child])
                if aa>=12:
                    islands.append(aa)
                    outlined_islands += tree[child,2] >= 0
                child=tree[child,0]
            # Highly distributed characters signal panel/balloon white paper,
            # while small nested black dividers retain their original pixels.
            compact_counters=nested_glyph_counter_cluster(contours,tree,candidate) if len(islands)>=4 else False
            if not compact_counters and len(islands)>=3 and (outlined_islands>=2 or len(islands)>=7 or
                    max(islands)>.035*a or sum(islands)>.095*a):
                chambers_with_ink.append((a,near,inside))
                continue
            # Face pixels may include inner strokes: this is a backing mask,
            # rendered *behind* the donor so those strokes cannot turn white.
            candidates.append((a,near,inside))
        if not candidates:continue
        accepted_area=sum(a for a,_,_ in candidates)
        if accepted_area<max(20,.19*area):continue
        # A joined outline may contain a complex radical in one chamber and
        # simple white strokes in others. Several substantial sibling stroke
        # chambers are positive evidence independently of the complex one.
        # A paper balloon has just one large parent chamber, no such siblings.
        if sum(a>=max(24,.035*area) and near<=.85*slim for a,near,_ in candidates)>=2:
            candidates.extend(chambers_with_ink)
        for a,near,inside in candidates:
            if a>=max(18,.017*area) or near<=.88*slim:
                result[roi]|=inside
    _matched_strip_siblings(gray,neutral,contours,tree,result,None,containers)
    result &= ~protected_apertures
    if blocked is not None:result &= ~blocked
    return result


def interior_counter_centers(face):
    """Put white behind inner counters but do not touch their black rims."""
    contours, _ = cv.findContours(np.uint8(face), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    neutral = np.zeros_like(face, dtype=np.uint8)
    cv.drawContours(neutral, contours, -1, 1, cv.FILLED)
    holes = (neutral != 0) & ~face
    inner = np.zeros_like(holes)
    _, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(holes), connectivity=4)
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if area < 9:
            continue
        window = np.s_[y:y+h, x:x+w]
        pocket = labels[window] == i
        dist = cv.distanceTransform(np.pad(np.uint8(pocket), 1), cv.DIST_L2, 5)[1:-1, 1:-1]
        peak = float(dist.max())
        if peak >= 2:
            _, (a, b), _ = cv.minAreaRect(np.column_stack(np.nonzero(pocket)[::-1]).astype(np.float32))
            elongated = max(a, b) > 2.4 * max(1., min(a, b))
            rim = (min(4.4, max(2.3, .46*peak)) if elongated else
                   min(5.2, max(3.5, .62*peak)))
            inner[window] |= pocket & (dist > rim)
    return inner


def recover_crossing_white_faces(donor, faces, groups, structural, *, containers=(), return_shells=False):
    """Recover outlined letters physically joined to a thin container line.

    A balloon rim can connect to one dark stroke and turn the entire glyph
    into the balloon's outer contour. The normal hierarchy then rejects every
    white chamber. Separate thin connector strokes ONLY in a topology witness
    image, not in the actual donor. Accept the detached glyph only when the
    original container evidence and genuinely enclosed original white cavities
    corroborate it. Keep the full original ink and the source guides intact.

    Extra group IDs are allocated after the ordinary contour ownership pass,
    so they cannot be mistaken for indices into the original contour tree.
    """
    def result(f,g,s,shells=None):
        return (f,g,s,shells) if return_shells else (f,g,s)
    if not structural.any():
        return result(faces,groups,structural)
    gray=cv.cvtColor(donor,cv.COLOR_RGB2GRAY)
    solid=gray<175
    if not np.any(structural&solid):
        return result(faces,groups,structural)
    h,w=gray.shape
    # Flood fill in the unmodified donor. An apparent chamber created by
    # opening or an open slot may not gain an opaque white backing.
    outside=np.pad(np.uint8(~solid),1,constant_values=1)
    cv.floodFill(outside,None,(0,0),2,flags=4)
    raw_holes=outside[1:-1,1:-1]==1
    if not raw_holes.any():
        return result(faces,groups,structural)
    _,raw_labels,raw_stats,_=cv.connectedComponentsWithStats(np.uint8(raw_holes),connectivity=4)
    out=faces.copy()
    labels=groups.copy()
    protection=structural.copy()
    shells=np.zeros_like(groups) if return_shells else None
    next_id=int(groups.max())+1
    original_structural=structural
    # Larger images need a slightly wider separation witness. Prefer a
    # clean compact keyline from the moderate opening, then rescue thinner
    # keylines at the smaller scale. Existing verified cavities are immutable.
    k0=max(5,min(9,round(min(h,w)/285)|1))
    kernels=sorted(set((k0,5,3)),reverse=True)
    for k in kernels:
        opened=cv.morphologyEx(np.uint8(solid),cv.MORPH_OPEN,
              cv.getStructuringElement(cv.MORPH_ELLIPSE,(k,k)))>0
        witness=np.where(opened[...,None],donor,255).astype(np.uint8)
        recovered,ids=opaque_white_faces(witness,containers=containers,return_groups=True)
        if not np.any(recovered&~out):
            continue
        contours,_=cv.findContours(np.uint8(cv.cvtColor(witness,cv.COLOR_RGB2GRAY)<175),
                                    cv.RETR_TREE,cv.CHAIN_APPROX_SIMPLE)
        removed=solid&~opened&original_structural
        for gid in np.unique(ids):
            if gid<=0 or gid>len(contours):
                continue
            c=contours[int(gid)-1]
            x,y,bw,bh=cv.boundingRect(c)
            if min(bw,bh)<10 or bw*bh>min(1_500_000,.35*h*w):
                continue
            pad=max(6,k+3)
            l,t,u,v=max(0,x-pad),max(0,y-pad),min(w,x+bw+pad),min(h,y+bh+pad)
            win=np.s_[t:v,l:u]
            m=ids[win]==gid
            px=int(m.sum())
            if px<40 or np.count_nonzero(m&out[win])>.55*px:
                continue
            shell=cv.drawContours(np.zeros(m.shape,np.uint8),contours,int(gid)-1,1,
                                  cv.FILLED,offset=(-l,-t))>0
            if np.count_nonzero(shell&m)<.98*px:
                continue
            # Require real line evidence, not every bold text counter changed
            # by the morphology. A few pixels clipped from an ordinary
            # glyph cannot by themselves create a new white glyph.
            if np.count_nonzero(shell&original_structural[win])<max(12,.025*px):
                continue
            near=cv.dilate(np.uint8(shell),np.ones((7,7),np.uint8))>0
            link=removed[win]&~shell&near
            if link.sum()<max(5,.015*max(bw,bh)):
                continue
            bright=m&(gray[win]>=185)
            if bright.sum()<30 or np.count_nonzero(bright&raw_holes[win])<.95*bright.sum():
                continue
            # Expand to complete original enclosed chambers rather than
            # allowing a morphological witness to leave a half-filled core.
            selected=np.zeros_like(m)
            local_raw=raw_labels[win]
            for rid in np.unique(local_raw[bright]):
                if rid<=0:
                    continue
                area=int(raw_stats[rid,cv.CC_STAT_AREA])
                hit=local_raw==rid
                if np.count_nonzero(hit&m)<.78*area:
                    continue
                if np.count_nonzero(hit&shell)<.96*area:
                    continue
                selected|=hit
            if selected.sum()<max(30,.78*bright.sum()):
                continue
            candidate=selected|(m&solid[win])
            candidate &= shell
            candidate &= ~out[win]
            if candidate.sum()<30:
                continue
            # Protect the rest of the balloon frame. Only the separated
            # lettering silhouette is released for style, never page paper.
            protection[win][shell]=False
            out[win]|=candidate
            labels[win][candidate]=next_id
            if shells is not None:
                shells[win][shell]=next_id
            next_id+=1
    return result(out,labels,protection,shells)

def recover_scaled_peer_faces(donor, owners, allocation, regions, alpha, faces, groups, structural):
    """Same imported lettering run, same shape at a different size.

    A thick stroke can cross a fixed near-edge threshold because its glyph
    is scaled up. Propagate verified white face topology only between
    closely matching *whole* isolated single-chamber shapes already owned
    by the same open-text layer. Do not propagate between unrelated words,
    genuine container outlines or manually split owners.
    """
    if faces is None or not faces.any():return faces,groups
    gray=cv.cvtColor(donor,cv.COLOR_RGB2GRAY)
    solid=(gray<175)&(alpha>.14)
    contours,h=cv.findContours(np.uint8(solid),cv.RETR_TREE,cv.CHAIN_APPROX_SIMPLE)
    if h is None:return faces,groups
    tree=h[0]
    valid={allocation[r['id']] for r in regions if r['id'] in allocation and
           r.get('export_kind')=='tight_sfx' and not r.get('export_outline')}
    samples={}
    for i,c in enumerate(contours):
        j=int(tree[i,2])
        if tree[i,3]>=0 or j<0 or tree[j,0]>=0 or tree[j,2]>=0:continue
        x,y,w,bh=cv.boundingRect(c);a=cv.contourArea(c)
        if min(w,bh)<8 or max(w,bh)>200 or not 35<=a<=12000:continue
        win=np.s_[y:y+bh,x:x+w];shift=(-x,-y)
        shape=cv.drawContours(np.zeros((bh,w),np.uint8),contours,i,1,cv.FILLED,offset=shift)>0
        ink=shape&solid[win]
        if np.count_nonzero(ink&structural[win])>.03*ink.sum():continue
        ids,count=np.unique(owners[win][ink],return_counts=True)
        if len(ids)!=1 or ids[0] not in valid:continue
        hole=cv.drawContours(np.zeros((bh,w),np.uint8),contours,j,1,cv.FILLED,offset=shift)>0
        white=hole & (gray[win]>=225)
        if white.sum()<12 or not .12<=white.sum()/max(1,shape.sum())<=.72:continue
        if np.count_nonzero(white&faces[win])>.80*white.sum():known=True
        elif np.any(white&faces[win]):continue
        else:known=False
        normalized=cv.resize(np.uint8(ink),(48,48),interpolation=cv.INTER_NEAREST)>0
        samples.setdefault(int(ids[0]),[]).append((i,j,win,ink,white,normalized,known,w,bh,a))
    new_group=int(groups.max())+1
    for entries in samples.values():
        peers=[e for e in entries if e[6]]
        if not peers:continue
        for i,j,win,ink,white,mask,known,w,h,a in entries:
            if known:continue
            for k,_,_,p,_,pm,_,pw,ph,pa in peers:
                if not .22<=a/pa<=4.5 or not .75<=(w/h)/(pw/ph)<=1.33:continue
                iou=np.count_nonzero(mask&pm)/max(1,np.count_nonzero(mask|pm))
                if iou<.65 or cv.matchShapes(contours[i],contours[k],cv.CONTOURS_MATCH_I1,0.)>.085:continue
                # Same silhouette at a related scale, no container/foreign
                # owner. Reuse its closed chamber including anti-aliased
                # edge but no strokes are erased.
                hole=cv.drawContours(np.zeros(ink.shape,np.uint8),contours,j,1,cv.FILLED,offset=(-win[1].start,-win[0].start))>0
                faces[win]|=hole
                groups[win][hole]=new_group
                new_group+=1
                break
    return faces,groups
