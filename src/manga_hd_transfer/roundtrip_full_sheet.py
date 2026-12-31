"""Whole translated sheet composition, independent of detector apertures."""
from __future__ import annotations

import cv2 as cv
import numpy as np

from .roundtrip_ink_palette import composite_outline, outline_width, pigment, style_rgba, validated_palette, outlined_face_inner_stroke, contrast_clean_matte
from .roundtrip_style_preferences import resolved_fill_mode
from .roundtrip_solid_pigment import protect_solid_black_negative_space
from .roundtrip_lettering_defaults import atomic_face_owners, automatic_rim_seed, explicit_white_topology, interior_counter_centers, opaque_white_faces, recover_crossing_white_faces
from .roundtrip_ink_fill import (bounded_white_fill, explicit_letter_counters,
                                validated_ink_face)

UNASSIGNED = "__translated_page_unassigned__"


def white_matte(donor):
    """Transparent-bottom matte of a white-backed translated sheet.

    Returns straight (unmixed, decontaminated) RGB and float alpha.
    The donor paper itself is truly transparent: near-white paper and
    the faint JPEG/resampling haze around glyphs get alpha exactly 0,
    so counters, inter-glyph gaps and everything outside the glyphs
    show the clean plate unchanged.  Only glyph cores and their real
    antialias fringe (weak coverage hugging a strong core) keep alpha.
    White faces/backing are deliberate overlays added later by the
    hollow/connected-backing logic, never paper leaking through here.
    """
    if donor.ndim != 3 or donor.shape[2] not in (3, 4) or donor.dtype != np.uint8:
        raise ValueError("Expected an RGB or RGBA 8-bit translated page.")
    if donor.shape[2] == 4:
        return donor[..., :3].copy(), donor[..., 3].astype(np.float32) / 255.
    floor = np.minimum(np.minimum(donor[..., 0], donor[..., 1]), donor[..., 2])
    ink = 255 - floor
    # Paper dead zone: a white sheet scanned/JPEGged/resampled is not
    # exactly 255, but coverage of <=2/255 is paper, not lettering.
    keep = ink > 2
    # Weak coverage far from any glyph core is compression ringing /
    # resampling haze, not antialiasing: unmixing it would paint a
    # dark/saturated veil over the plate around every column.  Real
    # AA fringe sits within ~2px of a core and is kept untouched.
    weak = keep & (ink < 18)
    if weak.any():
        core = ink >= 36
        if core.any():
            from scipy.ndimage import distance_transform_edt
            dist = distance_transform_edt(~core)
            haze = weak & (dist > 2.5)
            if haze.any():
                # A large weak-only component is pale lettering/fill
                # with no strong core anywhere; never erase it whole.
                count, labels, stats, _ = cv.connectedComponentsWithStats(
                    weak.astype(np.uint8), connectivity=8)
                if count > 1:
                    has_core = np.zeros(count, bool)
                    near = weak & (dist <= 2.5)
                    has_core[np.unique(labels[near])] = True
                    pale = (~has_core) & (stats[:, 4] >= 300)
                    pale[0] = False
                    if pale.any():
                        haze &= ~pale[labels]
                keep &= ~haze
    out = np.zeros_like(donor)
    out[keep] = np.rint(
        (donor[keep].astype(np.float32) - floor[keep, None]) * 255. / ink[keep, None]
    ).astype(np.uint8)
    alpha = np.where(keep, ink.astype(np.float32) / 255., 0.)
    return out, alpha


def transparent_rgba(donor):
    """The translated sheet as a true transparent-bottom RGBA layer."""
    rgb, alpha = white_matte(donor)
    return np.dstack((rgb, np.rint(alpha * 255).astype(np.uint8)))


def _shape_window(shape, page):
    if shape is None:
        return None
    coords = np.asarray(shape, np.int32)
    polygon = coords.ndim == 2
    h, w = page
    if polygon:
        x, y = coords.min(axis=0)
        u, v = coords.max(axis=0) + 1
    else:
        x, y, u, v = coords
    x, y, u, v = max(0, x), max(0, y), min(w, u), min(h, v)
    if x >= u or y >= v:
        return None
    window = np.s_[y:v, x:u]
    if not polygon:
        return window, None, (u - x) * (v - y)
    mask = np.zeros((v-y, u-x), np.uint8)
    cv.fillPoly(mask, [coords - [x,y]], 1)
    return window, mask > 0, int(mask.sum())


def _allocation(labels, count, regions, edits, weak_label=0):
    # The winning overlap picks an editor owner, never a render crop.
    best = np.zeros(count, dtype=np.int32)
    by_component = np.zeros(count, dtype=np.int32)
    choices = []
    for region in regions:
        key = region["id"]
        edit = edits.get(key, {})
        raw = edit.get("donor")
        shape = raw if raw is not None else region.get("shape") or region.get("bbox_xyxy")
        area = _shape_window(shape, labels.shape)
        if area is None or (region.get("focus_review") and not edit.get("direct_excluded")):
            continue
        win, mask, size = area
        manual = edit.get("independent_donor") or edit.get("allow_donor_extension")
        choices.append((-bool(manual), size, str(key), key, win, mask))
    allocation = {}
    for i, (_, _, _, key, win, mask) in enumerate(sorted(choices, key=lambda p:p[:3]), 1):
        allocation[key] = i
        if edits.get(key,{}).get('split_ink_mask') is not None:continue
        sample = labels[win]
        values, hits = np.unique(sample if mask is None else sample[mask], return_counts=True)
        active = (values > 0) & (values != weak_label) & (hits > best[values])
        ids = values[active]
        best[ids] = hits[active]
        by_component[ids] = i
    # Every visible pixel is represented in the archive, even with zero boxes.
    allocation[UNASSIGNED] = len(choices) + 1
    by_component[1:][by_component[1:] == 0] = allocation[UNASSIGNED]
    return by_component[labels], allocation


def _attach_punctuation(labels, stats, owners, unowned, rgb, solid):
    """Let a narrowly spaced, matching ellipsis follow its glyph for editing.

    This only changes ownership, never alpha, position or the rendered input.
    Compact unowned dots may extend along either text axis; existing owners
    are never reassigned. JPEG haze is not part of this component list.
    """
    dots=[]
    for i,(x,y,w,h,n) in enumerate(stats[1:],1):
        if 2 <= min(w,h) <= max(w,h) <= 18 and n >= 4 and n >= .34*w*h:
            dots.append(i)
    if not dots:return
    dots=set(dots)
    swatches={}
    def component(i):
        x,y,w,h,_=stats[i]
        ph,pw=labels.shape
        win=np.s_[max(0,y-3):min(ph,y+h+3),max(0,x-3):min(pw,x+w+3)]
        return win,labels[win]==i
    def color(i):
        if i not in swatches:
            win,m=component(i)
            a=rgb[win][m&solid[win]].astype(np.float32)
            swatches[i]=np.median(a,axis=0)
        return swatches[i]
    claimed={}
    for i,(x,y,w,h,n) in enumerate(stats[1:],1):
        if n<32 or min(w,h)<10 or i in dots:continue
        win,mask=component(i)
        assigned=np.unique(owners[win][mask])
        if len(assigned)!=1 or assigned[0]==unowned:continue
        owner=int(assigned[0])
        for axis in (0,1):
            start=(x,y)[axis]; end=start+(w,h)[axis]
            center=(y,x)[axis]+(h,w)[axis]/2
            width=(h,w)[axis]
            for sign in (-1,1):
                edge=end if sign==1 else start
                taken=[]
                for step in range(4):
                    neighbors=[]
                    for j in dots.difference(taken):
                        a,b,u,v,count=stats[j]
                        dot_center=(b,a)[axis]+(v,u)[axis]/2
                        dot_start=(a,b)[axis]; dot_end=dot_start+(u,v)[axis]
                        gap=dot_start-edge if sign==1 else edge-dot_end
                        off=abs(dot_center-center)
                        if (0 <= gap <= max(5,min(16,.38*max(w,h))) and
                            off <= max(5,min(19,.40*width)) and max(u,v) <= max(6,.42*max(w,h))):
                            win2,m2=component(j)
                            if np.all(owners[win2][m2]==unowned):
                                if np.linalg.norm(color(j)-color(i))<=53:
                                    neighbors.append((gap+.5*off,j,dot_start,dot_end))
                    if not neighbors:break
                    score,j,a,b=min(neighbors)
                    taken.append(j)
                    edge=b if sign==1 else a
                    weight=score+step*2
                    old=claimed.get(j)
                    if old is None or weight<old[0]:claimed[j]=(weight,owner)
    for i,(_,owner) in claimed.items():
        win,mask=component(i)
        owners[win][mask]=owner


def _pin_independent_owners(owners, allocation, labels, regions, edits, weak_label):
    """Detector scopes assign edit ownership only. Never trim the donor matte."""
    selected=[]
    for r in regions:
        key=r['id']
        if key not in allocation:continue
        edit=edits.get(key,{})
        if (edit.get('split_ink_mask') is not None or not
                (edit.get('allow_donor_extension') or edit.get('independent_donor'))):continue
        shape=edit.get("donor") or r.get("shape") or r.get("bbox_xyxy")
        area=_shape_window(shape,labels.shape)
        if area is None:continue
        win,mask,size=area
        selected.append((bool(edit.get('allow_donor_extension') or edit.get('independent_donor')),
                         -size,str(key),win,mask))
    # A rectangle identifies intent, not a pixel crop. Take a complete
    # imported connected stroke only when its majority lies in the explicit
    # scope; exact user-split masks are applied separately below.
    totals=np.bincount(labels.ravel())
    best=np.zeros(len(totals),np.int64)
    claimed=np.zeros(len(totals),np.int32)
    for manual,_,key,win,mask in sorted(selected,key=lambda x:x[:3]):
        a=labels[win]
        inside=(a>0)&(a!=weak_label)
        if mask is not None:inside &= mask
        hits=np.bincount(a[inside],minlength=len(totals))
        use=(hits>best)&(hits>=.50*totals)&(hits>=1)
        use[0]=False
        if 0<weak_label<len(use):use[weak_label]=False
        claimed[use]=allocation[key];best[use]=hits[use]
    select=claimed[labels]
    owners[select>0]=select[select>0]


def _window_of(mask, pad=0):
    # OpenCV scans an 8-bit bitmap without materializing all foreground
    # coordinates. Bounds remain half-open, including single-pixel masks.
    x,y,bw,bh = cv.boundingRect(np.uint8(mask))
    if not bw or not bh:
        return None
    h, w = mask.shape
    return (max(0, x-pad), max(0, y-pad), min(w, x+bw+pad), min(h, y+bh+pad))


# One immutable, content-keyed page topology. This deliberately excludes
# review-dependent ownership, style, placement and brush results: every
# render recomputes those using the current review edits.
import hashlib
import json
import threading

_TOPOLOGY_LOCK = threading.Lock()
_TOPOLOGY_CACHE = None
_TOPOLOGY_MAX_BYTES = 96 * 1024 * 1024


def _topology_key(source, donor, regions):
    digest = hashlib.sha256()
    for arr in (source, donor):
        digest.update(str((arr.shape, arr.dtype.str)).encode())
        digest.update(memoryview(np.ascontiguousarray(arr)).cast('B'))
    def numeric(value):
        if isinstance(value,np.generic):
            return {'__numpy_scalar__':value.dtype.str,'value':value.item()}
        if isinstance(value,np.ndarray):
            return {'__numpy_array__':value.dtype.str,'shape':value.shape,'value':value.tolist()}
        raise TypeError(type(value).__name__)
    try:
        digest.update(json.dumps(regions, sort_keys=True, separators=(',', ':'),
                                 ensure_ascii=False,default=numeric).encode('utf-8'))
    except (TypeError, ValueError, RecursionError):
        # Unknown extension metadata must not block the renderer.
        # It is safer to skip reuse than to guess an unstable cache key.
        return None
    return digest.digest()


def _copy_topology(values):
    # downstream ownership may modify the planes; never share a mutable
    # copy of those with the persistent cache or another worker.
    import copy
    return tuple(v.copy() if isinstance(v, np.ndarray) else copy.deepcopy(v)
                 for v in values)


def _sheet_topology(source, donor, regions):
    global _TOPOLOGY_CACHE
    key = _topology_key(source, donor, regions)
    with _TOPOLOGY_LOCK:
        cached = _TOPOLOGY_CACHE
    if key is not None and cached is not None and cached[0] == key:
        return _copy_topology(cached[1])
    h, w = source.shape[:2]
    rgb, alpha = white_matte(donor)
    # Detect and suppress verified container rims before glyph ownership.
    # Recover intersecting keylines from the original donor first.
    from .roundtrip_lettering_topology import source_containers, structural_rims, donor_container_mask, automatic_outline_paper, verified_donor_paper, added_donor_guides, prune_container_sealed_faces
    guides=source_containers(regions)
    guides=[*guides,*added_donor_guides(source,donor,regions,guides)]
    donor_rgb=donor[...,:3]
    gray=cv.cvtColor(donor_rgb,cv.COLOR_RGB2GRAY)
    inferred,inferred_paper=verified_donor_paper(gray,alpha,guides,donor_rgb=donor_rgb,regions=regions)
    guides=[*guides,*inferred]
    auto_faces=auto_groups=None
    recovered_shells=None
    if donor.shape[2]==3:
        auto_faces,auto_groups=opaque_white_faces(donor_rgb,containers=guides,return_groups=True)
    auto_faces,auto_groups,false_faces,thin_seals,keep_strokes=prune_container_sealed_faces(
        gray,alpha,guides,auto_faces,auto_groups)
    structural=structural_rims(gray,alpha,guides,auto_faces)
    if auto_faces is not None:
        auto_faces,auto_groups,structural,recovered_shells=recover_crossing_white_faces(
            donor_rgb,auto_faces,auto_groups,structural,containers=guides,return_shells=True)
    if auto_faces is not None and false_faces.any():
        auto_faces &= ~false_faces
        auto_groups[false_faces]=0
    removed=donor_container_mask(donor,alpha,guides,auto_faces,recovered_shells,inferred_paper=inferred_paper,regions=regions)
    # A prior false face protected its own closing piece of frame. Remove
    # that verified thin bridge and its antialias fringe now, not the glyph.
    removed &= ~keep_strokes
    if thin_seals.any():
        fringe=cv.dilate(np.uint8(thin_seals),np.ones((3,3),np.uint8))>0
        removed |= thin_seals | (fringe & (gray>=175))
    paper=automatic_outline_paper(gray,alpha,guides,auto_faces)
    alpha[removed | (false_faces & (alpha<.06))]=0
    structural |= false_faces
    # Never render a removed rim even if a style (outline/fill) crosses it.
    # White boundaries around verified glyphs remain under their own control.
    structural |= removed
    # A near-white JPEG haze can span a whole panel. It still renders as
    # supplied, but must not join independent glyphs into one editable layer.
    # Assign weak coverage to its nearest solid stroke only along AA edges.
    solid=(alpha >= (18/255)) if donor.shape[2] == 3 else (alpha > 0)
    count, labels, stats, _ = cv.connectedComponentsWithStats(solid.astype(np.uint8), connectivity=8)
    if count > 1 and np.any((alpha > 0) & ~solid):
        from scipy.ndimage import distance_transform_edt
        dist,near=distance_transform_edt(~solid,return_indices=True)
        fringe=(alpha > 0) & ~solid & (dist <= 2.25)
        labels[fringe]=labels[near[0][fringe],near[1][fringe]]
    # Remaining weak samples have no edit owner; keep a distinct donor layer
    # so there is still exact full-canvas reconstruction.
    unlabelled=(alpha > 0) & (labels == 0)
    if unlabelled.any():
        labels[unlabelled]=count
        count+=1
    values = (rgb, alpha, guides, gray, auto_faces, auto_groups, structural,
              paper, solid, count, labels, stats, bool(unlabelled.any()), false_faces, recovered_shells)
    def array_bytes(value):
        if isinstance(value,np.ndarray):return value.nbytes
        if isinstance(value,dict):return sum(array_bytes(v) for v in value.values())
        if isinstance(value,(list,tuple)):return sum(array_bytes(v) for v in value)
        return 0
    size = array_bytes(values)
    # A single page only, with a hard array-storage limit. Do not hold
    # a second page while editing a different project.
    with _TOPOLOGY_LOCK:
        _TOPOLOGY_CACHE = None
        if key is not None and size <= _TOPOLOGY_MAX_BYTES:
            _TOPOLOGY_CACHE = (key, _copy_topology(values))
    return values


def prepare(base, donor, regions, reviews, *, source=None, reused_pixels=0, prior_aliases=None):
    """Create direct-render/archive-compatible planes on the final page canvas.

    Alpha-bearing donor input represents a genuine straight-RGBA lettering
    layer. Flattened/stencil inputs must be passed as their white-backed RGB.
    """
    source = base if source is None else source
    if base.shape != source.shape or base.shape[:2] != donor.shape[:2] or base.shape[2] != 3:
        raise ValueError("The lettering layer must already be aligned to the page canvas.")
    h, w = base.shape[:2]
    (rgb, alpha, guides, gray, auto_faces, auto_groups, structural,
     paper, solid, count, labels, stats, has_unlabelled, false_faces, recovered_shells) = _sheet_topology(source, donor, regions)
    donor_rgb=donor[..., :3]
    edits = {d["id"]:d for d in reviews}
    region_map = {r["id"]:r for r in regions}
    owners, allocation = _allocation(labels, count, regions, edits, count-1 if has_unlabelled else 0)
    from .roundtrip_editable_ownership import apply_exact_masks, refine, rejoin_verified_outline
    seam_locked=refine(owners,allocation,labels,stats,regions,edits,alpha,allocation[UNASSIGNED])
    # Recover actual outlined glyphs before assigning their independent
    # paint layers. This is the same verified topology used for auto-fill.
    if auto_groups is not None and regions:
        rejoin_verified_outline(owners,allocation,gray,alpha,auto_groups,regions,edits,
                                allocation[UNASSIGNED],seam_locked=seam_locked)
    _attach_punctuation(labels,stats,owners,allocation[UNASSIGNED],donor[..., :3],solid)
    _pin_independent_owners(owners,allocation,labels,regions,edits,count-1 if has_unlabelled else 0)
    apply_exact_masks(owners,allocation,alpha,edits,allocation[UNASSIGNED])
    from .roundtrip_editable_ownership import coalesce_redundant_sfx, coalesce_duplicate_text_sfx
    aliases=coalesce_redundant_sfx(owners,allocation,alpha,regions,edits,locked=seam_locked,prior_aliases=prior_aliases)
    # Same-box text+SFX duplicate: one owner, SFX style policy, both routes.
    dup_aliases,dup_edits=coalesce_duplicate_text_sfx(owners,allocation,alpha,regions,edits,locked=seam_locked)
    aliases.update(dup_aliases)
    if dup_edits:edits={**edits,**dup_edits}
    from .roundtrip_lettering_defaults import recover_scaled_peer_faces
    auto_faces,auto_groups=recover_scaled_peer_faces(
        donor_rgb,owners,allocation,regions,alpha,auto_faces,auto_groups,structural)
    # An over-wide redundant SFX detector can have no donor ink of its
    # own, while a tight sibling owns the actual outlined glyph. Resolve
    # the empty detector to the *single* dominant outlined child, not a
    # second copied layer or a union with enclosed dialogue. This allows
    # its older explicit fill/outline request to reach the true layer.
    if auto_faces is not None and auto_groups is not None:
        from .roundtrip_editable_ownership import redundant_empty_outline_aliases
        resolved, inherited=redundant_empty_outline_aliases(
            owners,allocation,alpha,auto_faces,auto_groups,regions,edits,aliases)
        aliases.update(resolved)
        edits={**edits,**inherited}
    # Re-use a single page topology witness for every independently
    # styled layer. Verified negative apertures must survive both the
    # explicit body and the deliberately stronger ordinary counter fill.
    from .roundtrip_lettering_defaults import verified_outline_apertures
    aperture_mask=verified_outline_apertures(donor_rgb,auto_faces) if donor.shape[2]==3 else np.zeros_like(alpha,dtype=bool)
    excluded = [key for key in allocation if key != UNASSIGNED and
                (edits.get(key, {}).get("direct_excluded") or edits.get(key, {}).get("no_paste"))]
    for key in excluded:
        hidden = owners == allocation[key]
        alpha[hidden] = 0
        owners[hidden] = 0
    # A user can opt in to source restoration on unchecked boxes. The
    # imported clean plate is immutable; derive a separate effective
    # plate from exact source coordinates. No translated layer is baked
    # into it, so rechecking regenerates from the clean plate.
    restored_original_pixels=0
    restored_original_ids=[]
    if any(e.get('direct_excluded') and e.get('restore_excluded_original') for e in edits.values()):
        from .roundtrip_exclusion_restore import masks as exclusion_masks
        restore,donor_hide,restored_original_ids=exclusion_masks(base.shape,regions,list(edits.values()))
        if restore.any():
            base=base.copy()
            restored_original_pixels=int(np.count_nonzero(restore & np.any(base!=source,axis=2)))
            base[restore]=source[restore]
        # A raster fragment with no editable owner inside the unchecked
        # donor shape should not leak into the restored source. Leave all
        # genuinely owned, still-selected independent layers untouched.
        stray=donor_hide&(owners==allocation[UNASSIGNED])
        alpha[stray]=0
        owners[stray]=0
    core_owners = owners.copy()
    source_alpha = alpha.copy()
    core_rgb = rgb.copy()
    peaks = None
    nearest = None
    explicit_faces = None
    face_owner = None
    auto_face_owner = None
    base_layers, scopes, faces, fills, outlines = {}, {}, {}, {}, {}
    ids = []
    styled_layers = {}
    direct_mask = np.zeros(alpha.shape,np.float32)
    direct_premul = np.zeros((*alpha.shape,3),np.float32)
    donor_rgb = donor[..., :3]
    for key in (UNASSIGNED, *(k for k in allocation if k != UNASSIGNED)):
        index=allocation[key]
        owned = core_owners == index
        box = _window_of(owned)
        if box is None:
            continue
        ids.append(key)
        edit = edits.get(key, {})
        palette = validated_palette(edit.get("ink_palette") or {})
        dark_white=palette.get("contrast")=="dark_white"
        mode = resolved_fill_mode(edit)
        face = validated_ink_face(edit.get("ink_face", "original"))
        if dark_white:
            palette={};mode="auto";face="original"
        if face in ("white", "white_rim") and "face" not in palette:
            palette["face"] = "#FFFFFF"
        if mode in ("white", "solid_white"):
            palette.setdefault("counter", "#FFFFFF")
        solid_black=(mode=="hollow" and face=="original" and
                     palette=={"face":"#000000"} and edit.get("white_outline_px")==0)
        contrast_mode=palette.get("contrast") in ("adaptive","block")
        requested_width = edit.get("white_outline_px")
        radius = outline_width(requested_width, palette)
        x, y, u, v = box
        win = np.s_[y:v,x:u]
        scoped = owned[win]
        region = region_map.get(key)
        rim_region=region
        if key==UNASSIGNED and regions:
            # Missed open lettering can remain on the unassigned page layer.
            # A detector aperture does not decide its visual style. The
            # compact-stroke and paper guards reject frame art and matte.
            rim_region={'export_kind':'tight_reviewed','_unassigned_style':True}
        # No automatic white edge in repaste: rim/backing/halo only from
        # an explicit width, palette or manual backing switch.
        automatic_candidate = False
        auto_rim = 0
        rim_seed = None
        # Unassigned translated ink is also a real layer. Apply the same
        # verified white-face topology outside detection boxes; keep it
        # unassigned for editing rather than inventing a detector region.
        auto_fill = (mode == "auto" and "counter" not in palette
                     and donor.shape[2] == 3 and (region is not None or key == UNASSIGNED))
        scopes[key] = (win, scoped)
        if key != UNASSIGNED:
            base_layers[key] = dict(box_xyxy=list(box),
                                    anchor_xy=[(x+u)/2, (y+v)/2],
                                    alpha=(source_alpha[win]*scoped),
                                    rgb=core_rgb[win].copy())
        # Determine automatic face eligibility once, independently of the
        # two style switches. Turning off fill must not turn on a new rim.
        explicit_fill = mode in ("white","solid_white")
        complete_face = None
        if (auto_fill or explicit_fill or solid_black or automatic_candidate or (radius and region)
                or (face in ("white","white_rim") and region)) and auto_faces is not None:
            if auto_face_owner is None:
                auto_face_owner=atomic_face_owners(auto_groups,core_owners,source_alpha,
                                                   structural,allocation[UNASSIGNED],
                                                   protected_owners=tuple(allocation[k] for k,e in edits.items()
                                                        if k in allocation and (e.get('split_ink_mask') is not None
                                                        or e.get('independent_donor') or e.get('allow_donor_extension'))))
            complete_face=auto_face_owner==index
            if solid_black and complete_face.any() and donor.shape[2] == 3:
                complete_face = protect_solid_black_negative_space(
                    complete_face, owned, source_alpha, donor_rgb)
            if region and region.get('export_outline'):
                ink_count=int(np.count_nonzero(scoped & (source_alpha[win] >= .55) & ~structural[win]))
                if int(complete_face.sum())<max(16,round(.075*ink_count)):
                    complete_face=None
        if automatic_candidate:
            paper_scope=paper[win]|structural[win]
            local_seed,auto_rim=automatic_rim_seed(rim_region,core_rgb[win],source_alpha[win],scoped,
                                       palette,paper_scope,(auto_face_owner[win]>0) if auto_face_owner is not None else None)
            if auto_rim:
                rim_seed=np.zeros_like(owned)
                rim_seed[win]=local_seed
                radius=auto_rim
        # Silhouette backing for outlined/hollow lettering: the verified
        # face only covers enclosed chambers, so old lettering kept by
        # the clean plate shows through the open negative space between
        # strokes.  Close the glyph silhouette (ink+face) and clear any
        # residual outlined SFX still on the plate inside the box.
        backing_page=None; residual_page=None; residual_rgb=None
        backing_ink_page=None
        from .roundtrip_sfx_backing import (backing_enabled, hollow_evidence,
            silhouette_backing, clustered_silhouette_backing,
            clustered_connected_backing,
            residual_sfx_clear, auto_outline_width, estimate_em)
        ink_page=owned&(source_alpha>.14)&~structural
        if automatic_candidate and radius and rim_seed is not None and requested_width is None:
            # The legacy rim seed does not look at the plate: cancel the
            # automatic rim on light uniform paper, keep it on dark or
            # busy plates.  Explicit widths are never cancelled.
            from .roundtrip_sfx_backing import background_needs_outline
            if not background_needs_outline(ink_page[win],base[win])[0]:
                radius=0; rim_seed=None; auto_rim=0
        if automatic_candidate and not radius and requested_width is None and ink_page.any():
            strong=owned&(source_alpha>=.55)
            if strong.any() and float(np.mean(core_rgb[strong].max(axis=1)<=80))>=.70:
                radius=auto_outline_width(ink_page[win],base[win],
                                          rim_region.get('export_kind') if rim_region else None)
                auto_rim=radius
        backing_face=complete_face if complete_face is not None else np.zeros_like(owned)
        # A manual backing switch is an explicit repair instruction:
        # it must work on any selected frame (bubble outline, reviewed
        # or tight), not only on tight detector regions.  Automatic
        # backing keeps the region gate so bubbles are not slabbed.
        manual_backing=(edit.get('connected_backing') is True
                        or edit.get('sfx_backing') is True)
        backing_ok=(backing_enabled(edit) and not dark_white and donor.shape[2]==3
                    and (mode in ('auto','white','solid_white') or manual_backing)
                    and (manual_backing or region is None
                         or (region.get('export_kind') in ('tight_sfx','tight_text')
                             and not region.get('export_outline'))))
        if backing_ok:
            permit_page=(~structural)&((core_owners==0)|(core_owners==index)|
                         ((core_owners==allocation[UNASSIGNED])&(source_alpha<.14)))
            em=estimate_em(ink_page)
            if edit.get('sfx_backing') is True:
                backing_page=silhouette_backing(ink_page,backing_face,permit_page,em=em)
                backing_ink_page=ink_page
            elif edit.get('connected_backing') is False:
                # Manual opt-out of the connected slab; hollow-face
                # silhouette backing keeps its previous behaviour.
                backing_page,backing_ink_page=clustered_silhouette_backing(
                    ink_page,backing_face,permit_page)
                if not backing_page.any():
                    backing_page=None; backing_ink_page=None
            else:
                # Per-cluster evidence: hollow face or source keyline
                # silhouette gets connected backing per single column;
                # solid
                # lettering (even on a dark plate) keeps the per-glyph
                # thin rim only, never an inter-glyph white slab.
                expand=edit.get('connected_backing_px')
                backing_page,backing_ink_page=clustered_connected_backing(
                    ink_page,backing_face,base,permit_page,
                    donor_rgb=donor_rgb,
                    expand=int(expand) if expand is not None else None,
                    force=edit.get('connected_backing') is True)
                if not backing_page.any():
                    backing_page=None; backing_ink_page=None
            if region is not None and (region.get('export_kind')=='tight_sfx'
                                       or edit.get('sfx_backing') is True):
                bx,by,bu,bv=(int(t) for t in region['bbox_xyxy'])
                pad=int(max(10,round(.45*em)))
                cx0,cy0=max(0,bx-pad),max(0,by-pad)
                cx1,cy1=min(w,bu+pad),min(h,bv+pad)
                crop=np.s_[cy0:cy1,cx0:cx1]
                rmask,rrgb=residual_sfx_clear(base[crop],ink_page[crop],
                    [bx-cx0,by-cy0,bu-cx0,bv-cy0],em=em,permit=permit_page[crop])
                if rmask.any():
                    residual_page=np.zeros_like(owned); residual_page[crop]=rmask
                    residual_rgb=np.zeros_like(base); residual_rgb[crop]=rrgb
                    # Residual clearing is plate cleaning, not lettering:
                    # bake it into a derived plate so moving the glyph
                    # layer later cannot carry the inpaint patch away.
                    base=base.copy()
                    base[residual_page]=residual_rgb[residual_page]
        # The chamber is an indivisible translation-layer mask. Its geometry
        # extends the rendering ROI itself rather than being clipped by it.
        render_extent=owned | complete_face if (auto_fill or explicit_fill or solid_black) and complete_face is not None else owned
        if backing_page is not None:render_extent=render_extent|backing_page
        if residual_page is not None:render_extent=render_extent|residual_page
        x, y, u, v = _window_of(render_extent, max(5 if dark_white else 2, radius+2))
        local = np.s_[y:v,x:u]
        layer = owned[local]
        blocked=structural[local] if structural is not None else np.zeros_like(layer)
        style_layer = layer & ~blocked if palette or radius or auto_fill else layer
        wants_face_fill = (explicit_fill or
                           (mode == "auto" and "face" in palette and face == "original"))
        face_fill = None
        # Automatic fill paints only verified hollow faces opaque.
        # Solid glyphs' enclosed counters are negative space: they stay
        # transparent so the plate shows through instead of a flat
        # white/grey blank plugging the stroke interior.  Decided per
        # text cluster, like the silhouette backing above.
        if auto_fill and complete_face is not None:
            from .roundtrip_sfx_backing import clustered_face_fill
            topological_fill = clustered_face_fill(ink_page, complete_face)[local].copy()
        else:
            topological_fill = None
        if explicit_fill and donor.shape[2]==3 and explicit_faces is None:
            explicit_faces=explicit_white_topology(donor_rgb,containers=guides,automatic_faces=auto_faces,
                                                  protected_apertures=aperture_mask)
            explicit_faces &= ~false_faces
        if explicit_fill and explicit_faces is not None:
            if face_owner is None:
                from .roundtrip_outline_ownership import nearest_ink_owner
                face_owner = nearest_ink_owner(np.where(source_alpha>=.16,source_alpha,0),core_owners)
            topological_fill = explicit_faces[local] & (face_owner[local]==index) & ~blocked
            if complete_face is not None:
                topological_fill |= complete_face[local]&~blocked
        if mode == "underlay_cutout":
            from .roundtrip_ink_fill import underlay_cutout_matte
            halo_r=2 if edit.get("white_outline_px") is None else int(edit["white_outline_px"])
            matte=underlay_cutout_matte(donor_rgb,local,~blocked,radius=halo_r)
            write=(matte>0)&~blocked
            if write.any():
                m_a=matte[write]
                direct_mask[local][write]=np.maximum(direct_mask[local][write],m_a)
                direct_premul[local][write]=donor_rgb[local][write].astype(np.float32)*m_a[:,None]
                fills[key]=int(write.sum())
            continue
        if wants_face_fill:
            glyph_evidence = style_layer & (source_alpha[local] > .16)
            face_fill = bounded_white_fill(donor_rgb, local, ~blocked,
                                           glyphs=glyph_evidence,lettering_only=True)
            face_fill &= source_alpha[local] <= 67/255
            if mode == "auto" and face_fill.sum()<max(20,.20*glyph_evidence.sum()):
                face_fill = None
        if face_fill is not None:
            face_fill &= ((core_owners[local] == 0) | (core_owners[local] == index) |
                          (core_owners[local] == allocation[UNASSIGNED]))
        if topological_fill is not None:
            face_fill=topological_fill.copy() if face_fill is None else face_fill|topological_fill
        if face_fill is not None:
            face_fill &= ~(false_faces[local] | aperture_mask[local])
            # A later layer's opaque backing cannot obscure a pre-existing
            # foreign stroke. Atomic ownership already moves shared backing
            # pixels to the corresponding stroke owner; the only other
            # available matte belongs to genuinely empty/near-white pixels.
            own = core_owners[local]
            # Verified chambers may contain another frame's weak JPEG matte
            # (not its ink). It must not punch transparent spots into the
            # white backing. Strong foreign pigment is still protected.
            weak_verified=(topological_fill & (source_alpha[local]<.14)
                           if topological_fill is not None else np.zeros_like(face_fill))
            face_fill &= (own==0) | (own==index) | weak_verified | (
                (own==allocation[UNASSIGNED]) & (source_alpha[local]<.14))
        has_face_fill = face_fill is not None and face_fill.any()
        # Classification is per glyph, not a percentage of the detector
        # box. A verified outlined face is still valid beside a solid word.
        outlined_body = bool(has_face_fill)
        a = source_alpha[local] * style_layer
        render_palette = palette
        preservation_evidence=(topological_fill if topological_fill is not None and topological_fill.any()
                               else face_fill if outlined_body else None)
        if (preservation_evidence is None and mode=="hollow" and complete_face is not None
                and face in ("white","white_rim") and "face" not in (edit.get("ink_palette") or {})):
            # Removing the backing must not reinterpret an existing outlined
            # glyph as solid white pigment or erase its fine black dividers.
            preservation_evidence=complete_face[local]
        if preservation_evidence is not None and preservation_evidence.any() and "face" in palette and not solid_black:
            # A recovered white face is a backing, not a paint-over command.
            # Its original outline and any enclosed disconnected ink dividers
            # are authoritative. Keep their color, even when the face is
            # explicitly white or colored. Other solid marks may still take
            # the requested pigment.
            from .roundtrip_ink_fill import original_ink_keyline
            evidence = preservation_evidence
            # Only strong pigment makes a connected component. Associate AA
            # fringe afterwards, so JPEG paper does not join separate glyphs.
            strong = style_layer & (a >= .40)
            _, solid_labels, _, _ = cv.connectedComponentsWithStats(np.uint8(strong), connectivity=8)
            border = cv.dilate(np.uint8(evidence), np.ones((5,5),np.uint8))>0
            protected_ids = np.unique(solid_labels[strong & border])
            preserve = np.isin(solid_labels, protected_ids) & strong
            if preserve.any():
                from scipy.ndimage import distance_transform_edt
                distance, near = distance_transform_edt(~strong, return_indices=True)
                preserve |= style_layer & (distance<=3.) & preserve[near[0],near[1]]
            # Do not recolor structural and open motion strokes incident to
            # an already verified outline, even if they contain weak haze.
            tint_scope = style_layer & ~preserve
            styled_rgb = core_rgb[local].copy()
            styled_rgb[tint_scope] = pigment(palette,"face")
            if face == "white_rim" and "face" not in (edit.get("ink_palette") or {}):
                line,tint = original_ink_keyline(donor_rgb[local], a*tint_scope)
                styled_rgb[tint_scope] = np.rint(
                    255*(1-line[tint_scope,None])+tint*line[tint_scope,None]).astype(np.uint8)
            render_palette = dict(palette)
            render_palette.pop("face", None)
        elif face=="white_rim" and "face" not in (edit.get("ink_palette") or {}):
            # For genuinely solid lettering the preset recolors the interior
            # but keeps a thin original-pigment keyline on every stroke.
            from .roundtrip_ink_fill import original_ink_keyline
            line,tint=original_ink_keyline(donor_rgb[local],np.where(a>.14,a,0))
            styled_rgb=core_rgb[local].copy()
            styled_rgb[style_layer]=np.rint(
                255*(1-line[style_layer,None])+tint*line[style_layer,None]).astype(np.uint8)
            render_palette=dict(palette)
            render_palette.pop("face",None)
        else:
            styled_rgb = core_rgb[local]
        if "face" in render_palette and donor.shape[2] == 3 and not solid_black:
            # RGB white unmatting only bounds opacity; with explicit pigment,
            # normalize each selected component to restore its solid body.
            if peaks is None:
                peaks = np.zeros(count, np.float32)
                np.maximum.at(peaks, labels.ravel(), source_alpha.ravel())
            # A disconnected near-white JPEG speck must not be normalized
            # from 7% alpha to an opaque black dot merely because it is the
            # darkest pixel of its own one-pixel component. Clean the original
            # matte BEFORE normalization; only genuine strong populations may
            # receive full pigment normalization. Preserve raw base unchanged.
            a=contrast_clean_matte(donor_rgb[local],a)
            local_peaks=peaks[labels[local]]
            denom=np.where(local_peaks>=.25,local_peaks,1.)
            a=np.divide(a,denom,out=np.zeros_like(a),where=layer)

        if nearest is None and (radius or "counter" in palette):
            from .roundtrip_outline_ownership import nearest_ink_owner
            nearest=nearest_ink_owner(source_alpha,core_owners)
        allowed_empty=(core_owners[local] == 0)
        if donor.shape[2] == 3 and key != UNASSIGNED:
            # Near-white JPEG paper is archived for exact donor coverage but
            # is not another glyph. Let the nearest owned lettering style
            # over that residual matte, even inside an enclosed counter.
            allowed_empty |= ((core_owners[local] == allocation[UNASSIGNED])
                              & (source_alpha[local] < 18/255))
        if (rim_seed is not None or contrast_mode or (radius and requested_width is not None)) and donor.shape[2]==3:
            # Faint RGB matte can be assigned to a different rectangle.
            # It is not foreign ink; let the nearest solid text own that halo.
            # An explicit outline width is likewise a deliberate repair
            # instruction: without this, the permit stayed inside the
            # ownership footprint and the manual rim came out fragmented
            # while the automatic rim (rim_seed set) was complete.
            allowed_empty |= source_alpha[local] < .14
        if nearest is not None:
            allowed_empty &= nearest[local] == index
        near_face=None
        # Suppressing the backing does not also turn its keyline into a
        # different outline. Keep the same geometric authority in hollow mode.
        rim_face=face_fill if outlined_body else None
        if rim_face is None and mode=="hollow" and complete_face is not None:
            hint=complete_face[local]
            if hint.sum()>=max(20,.25*style_layer.sum()):
                rim_face=hint
        if rim_face is not None and rim_seed is None and not contrast_mode and requested_width is None:
            reach=max(6,radius+5)
            near_face=cv.dilate(np.uint8(rim_face),
                                cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*reach+1,2*reach+1)))>0
            # The same component can include long motion lines. Only letter
            # faces and their close rim should receive a new white stroke.
            allowed_empty &= near_face
        if rim_seed is not None:
            # Genuine paper stays unstyled. The original paper/ink remains
            # visible; this predicate affects only new white matte pixels.
            allowed_empty &= ~paper[local]
        permit = style_layer | (allowed_empty & ~blocked)
        if rim_seed is not None:
            permit &= ~(paper[local]|blocked)
        if palette.get("contrast")=="block":
            # The explicit white plate is a different operation from a
            # stroke/rim. Neither the nearest detector owner nor discarded
            # donor paper/container outlines can punch holes in it. Protect
            # other real ink (and its AA fringe) while allowing white backing
            # through genuinely empty or faint matte pixels. Its actual ink
            # envelope, not the old detection box, limits the new backing.
            foreign=(core_owners[local]!=0)&(core_owners[local]!=index)&(source_alpha[local]>=.14)
            permit=~foreign
        edge_pixels=np.zeros_like(layer) if radius else None
        counters=None
        if mode == "solid_white":
            own=core_owners[local]
            # The faint matte carries no other glyph. Treat it as available
            # for explicit fill even though it remains in the donor archive.
            weak=(own==allocation[UNASSIGNED]) & (source_alpha[local] <= .11)
            enclosed_permit=(style_layer | (own==0) | weak) & ~blocked
            counters=explicit_letter_counters(style_layer & (source_alpha[local]>.22),
                                              enclosed_permit)
            if near_face is not None:counters &= near_face
            counters &= ~aperture_mask[local]
        sty, color = style_rgba(donor_rgb[local], a, styled_rgb, render_palette, radius,
                               permit if counters is None else permit|counters,
                               keep_holes=mode != "hollow",
                               auto_inner=bool(auto_rim or (radius and rim_region is not None
                                  and rim_region.get('export_kind') in ('tight_sfx','tight_text','tight_reviewed')
                                  and not rim_region.get('export_outline'))),
                               glyph_seed=rim_seed[local] if rim_seed is not None else None,
                               topology=(a>.14) if rim_seed is not None else None,
                               counter_mask=counters,counter_exclude=aperture_mask[local],
                               outline_output=edge_pixels,
                               inner_glyph_seed=(rim_seed[local] & (a>=.52)) if rim_seed is not None else None,
                               inner_topology=(a>=.52) if rim_seed is not None else None,
                               clean_matte=donor.shape[2]==3)
        # A verified white-faced glyph may still contain dark nested
        # counters. The automatic exterior classifier intentionally skips its
        # existing black keyline; do not let that also cancel its inner rim.
        auto_face_rim = False
        if (palette.get("contrast")!="block" and complete_face is not None and
                (radius and palette.get("sides","auto") in ("inner","both")) and
                requested_width != 0 and (rim_region is not None and
                rim_region.get("export_kind") in ("tight_sfx","tight_text","tight_reviewed"))):
            extra=outlined_face_inner_stroke(a,core_rgb[local],complete_face[local],
                        permit & ~paper[local] & ~blocked,
                        width=None if auto_face_rim or palette.get("contrast")=="adaptive" else radius)
            composite_outline(sty,color,extra,pigment(palette,"outline"))
            if extra.any():
                if edge_pixels is None:edge_pixels=extra>0
                else:edge_pixels |= extra>0
        if auto_rim and requested_width is None and edge_pixels is not None and edge_pixels.any():
            # The rim was decided per text cluster; fade it out where the
            # plate under it is light paper so a neighbouring white
            # bubble/frill does not get a white slab.  Original ink
            # coverage is never reduced.
            from .roundtrip_sfx_backing import outline_plate_gate
            gate=outline_plate_gate(base[local])
            gated=np.maximum(a,sty*gate)
            sty=np.where(edge_pixels,gated,sty)
            restore=edge_pixels&(a>=sty)
            color[restore]=core_rgb[local][restore]
        if counters is not None:
            # Explicit fill stays opaque even when a weak original AA pixel
            # or the inner outline calculation would have left it dark.
            composite_outline(sty,color,counters.astype(np.float32),pigment(palette,"counter"))
        # Keep each styled layer independent until source-over. Overlap
        # between generated halos/fills must not erase a neighbor's layer.
        if "face" in palette:
            faces[key] = int(layer.sum())
        if edge_pixels is not None:
            outlines[key] = int(np.count_nonzero(edge_pixels))
        if "counter" in palette and mode != "hollow":
            fills[key] = int(np.count_nonzero((sty == 1) & ~style_layer))
        keep=layer & ~style_layer
        sty[keep]=source_alpha[local][keep]
        color[keep]=core_rgb[local][keep]
        if has_face_fill:
            if mode == "solid_white" and outlined_body:
                inner = interior_counter_centers(face_fill)
                own = core_owners[local]
                face_fill |= inner & ~blocked & ~aperture_mask[local] & ((own==0) | (own==index) |
                            ((own==allocation[UNASSIGNED]) & (source_alpha[local]<=.11)))
            face_color = pigment(palette,"face" if outlined_body and "face" in palette else "counter")
            # Every fill mode uses source-over with the backing BELOW existing
            # pigment. The contour mask can enclose inner black islands, and
            # can include pixels on their rims. Painting a mask into the RGBA
            # plane directly would destroy these strokes (including custom
            # face colors and white-rim presets).
            composite_outline(sty, color, face_fill.astype(np.float32), face_color)
            # Bright near-white JPEG matte is not intentional ink. Clear it
            # only away from real stroke edges, never on a dark divider.
            local_rgb=donor_rgb[local]
            # Force opaque white only on the face interior. The pixel beside
            # a keyline stays on the source coverage so the edge stays smooth.
            bright_matte=(local_rgb[...,0]>=230)&(local_rgb[...,1]>=230)&(local_rgb[...,2]>=230)
            near_ink = cv.dilate(np.uint8(~bright_matte), np.ones((3,3),np.uint8))>0
            pure_face = face_fill & bright_matte & ~near_ink
            sty[pure_face]=1.
            color[pure_face]=face_color
            fills[key]=int((face_fill|counters).sum()) if counters is not None else int(face_fill.sum())
        if dark_white:
            from .roundtrip_dark_white import render as dark_render
            owners_local=core_owners[local]
            dark_permit=((owners_local==0)|(owners_local==index)|
                         ((owners_local==allocation[UNASSIGNED])&(source_alpha[local]<.14)))&~blocked
            raw=source_alpha[local]*style_layer
            evidence=complete_face[local] if complete_face is not None else None
            sty,color,info=dark_render(donor_rgb[local],raw,core_rgb[local],base[local],
                                       dark_permit,sty,color,evidence,
                                       outline_px=requested_width)
            sty[keep]=source_alpha[local][keep];color[keep]=core_rgb[local][keep]
            fills[key]=(int(fills.get(key,0))+info['recovered']) if info['outlined'] else 0
            outlines[key]=info['outline_pixels'];faces[key]=info['face_pixels']
        elif (mode=="auto" and face=="original" and not (edit.get("ink_palette") or {})
              and edit.get("white_outline_px") is None and donor.shape[2]==3
              and not (radius and backing_page is None)):
            # With an automatic white rim already separating solid ink
            # from a dark plate, plate-contrast restyling must not
            # reinterpret a solid glyph's counter as a hollow face.
            # Hollow layers (backing_page set) still get reinforced.
            # Hollow white-face ink and solid black ink both fail on a dark
            # clean plate unless the plate itself decides the contrast.
            from .roundtrip_plate_contrast import restyle_dark_plate
            owners_local=core_owners[local]
            plate_permit=((owners_local==0)|(owners_local==index)|
                          ((owners_local==allocation[UNASSIGNED])&(source_alpha[local]<.14)))&~blocked
            raw=source_alpha[local]*style_layer
            evidence=complete_face[local] if complete_face is not None else None
            sty,color,info=restyle_dark_plate(donor_rgb[local],raw,core_rgb[local],base[local],
                                             plate_permit,sty,color,evidence)
            sty[keep]=source_alpha[local][keep];color[keep]=core_rgb[local][keep]
            if info["changed"]:
                fills[key]=int(fills.get(key,0))+info["filled"]
                outlines[key]=int(outlines.get(key,0))+info["outlined"]
                faces[key]=int(faces.get(key,0))+info["filled"]
        if backing_page is not None and backing_page[local].any():
            # Painted after the plate-contrast pass, which clears white
            # halos outside a hollow keyline; the silhouette is the
            # deliberate opaque body, composited behind the ink.
            from .roundtrip_ink_fill import glyph_white_outline
            backing_local=backing_page[local]&~blocked
            if residual_page is not None and residual_page[local].any():
                fills[key]=int(fills.get(key,0))+int(residual_page[local].sum())
            # Size the halo from the outlined glyphs' face chambers,
            # not the whole layer: neighbouring solid captions must
            # not widen it, and keyline-merged ink columns would read
            # as one huge glyph and top the width out.
            halo_ink=(complete_face[local]&backing_local
                      if complete_face is not None else ink_page[local])
            if not halo_ink.any():halo_ink=ink_page[local]
            halo_radius=radius if requested_width is not None else 0
            if halo_radius:
                from .roundtrip_sfx_backing import backing_halo_territory
                band=glyph_white_outline(
                    backing_local,
                    ~blocked & backing_halo_territory(backing_local),
                    halo_radius)
                if band.any():
                    # Rim only where the plate is actually dark; fade it
                    # out over light paper/frills instead of a white slab.
                    gray=cv.cvtColor(base[local],cv.COLOR_RGB2GRAY).astype(np.float32)
                    band=band*np.clip((190.-gray)/90.,0,1)
                    composite_outline(sty,color,band,pigment(palette,'outline'))
                    outlines[key]=int(outlines.get(key,0))+int(np.count_nonzero(band>.05))
            face_color=pigment(palette,'face' if 'face' in palette else 'counter')
            composite_outline(sty,color,backing_local.astype(np.float32),face_color)
            fills[key]=max(int(fills.get(key,0)),int(backing_local.sum()))
        hit_box=_window_of(sty>0)
        if hit_box is None:
            continue
        ax,ay,bx,by=hit_box
        trim=np.s_[ay:by,ax:bx]
        mask=sty[trim].copy()
        tint=np.rint(color[trim]).astype(np.uint8)
        canvas=np.s_[y+ay:y+by,x+ax:x+bx]
        styled_layers[key]=dict(box_xyxy=[x+ax,y+ay,x+bx,y+by],
                                alpha=mask,rgb=tint,
                                anchor_xy=[(box[0]+box[2])/2,(box[1]+box[3])/2])
        direct_premul[canvas]=direct_premul[canvas]*(1-mask[...,None])+tint*mask[...,None]
        direct_mask[canvas]=mask+direct_mask[canvas]*(1-mask)
    direct_rgb=rgb.copy()
    drawn=direct_mask>0
    direct_rgb[drawn]=np.rint(direct_premul[drawn]/direct_mask[drawn,None]).clip(0,255).astype(np.uint8)
    empty = np.zeros(alpha.shape, bool)
    return dict(cleaned=base, clear=np.any(base != source, axis=2),
                fix_mask=empty.copy(), fixes=[], plans=[], pending={}, guards={},
                direct=True, full_sheet=True, caption_owners=aliases, direct_alpha=direct_mask, direct_rgb=direct_rgb,
                direct_ids=ids, direct_blank=[], direct_no_erase=[],
                direct_excluded=excluded, direct_protected=empty,
                restored_original_ids=restored_original_ids,restored_original_pixels=restored_original_pixels,
                direct_fill_pixels=fills, direct_face_pixels=faces,
                direct_outline_pixels=outlines, direct_fill_masks={},
                direct_outline_owners=owners, direct_outline_allocation=allocation,
                direct_recovered_shells=recovered_shells,
                direct_ink_scopes=scopes, direct_independent_keys=set(),
                base_ink_layers=base_layers, styled_ink_layers=styled_layers, stroke_base_layers={},
                base_unowned_pixels=int(np.count_nonzero(owners == allocation[UNASSIGNED])),
                inference={"backend":"full-sheet","ownership":5},
                detection_reused_pixels=int(reused_pixels), detection_fix_actions=[])

