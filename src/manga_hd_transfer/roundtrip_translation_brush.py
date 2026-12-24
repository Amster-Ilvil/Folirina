"""Non-destructive edits in registered translation-page coordinates."""
from __future__ import annotations
import copy
import json
from pathlib import Path

import cv2 as cv
import numpy as np

PAINT_LAYER = "__translated_brush_paint__"
MAX_STROKES=256
MAX_POINTS=100_000


def empty(registered, width, height):
    return dict(version=1, aligned_sha256=registered['aligned_sha256'],
                return_sha256=registered['return_sha256'],
                width=int(width), height=int(height), actions=[])


def matches(payload, registered, width, height):
    return (isinstance(payload,dict) and payload.get('version')==1
            and payload.get('aligned_sha256')==registered.get('aligned_sha256')
            and payload.get('return_sha256')==registered.get('return_sha256')
            and payload.get('width')==width and payload.get('height')==height)


def validate(payload, registered, width, height):
    if payload is None:return None
    if not matches(payload,registered,width,height):
        raise ValueError('译图笔刷与当前配准不一致。')
    actions=payload.get('actions')
    if not isinstance(actions,list) or len(actions)>MAX_STROKES:
        raise ValueError('译图笔刷记录数量超限。')
    total=0
    for action in actions:
        if not isinstance(action,dict) or action.get('kind') not in ('erase','solid'):
            raise ValueError('无效的译图笔刷。')
        n=action.get('width');points=action.get('points')
        if type(n) is not int or not 1<=n<=512 or not isinstance(points,list) or not 1<=len(points)<=4096:
            raise ValueError('译图笔刷宽度或路径无效。')
        total+=len(points)
        for point in points:
            if (not isinstance(point,list) or len(point)!=2 or
                any(type(x) is not int or not 0<=x<cap for x,cap in zip(point,(width,height)))):
                raise ValueError('译图笔刷坐标超出页面。')
        if action['kind']=='solid':
            c=action.get('color')
            if not isinstance(c,list) or len(c)!=3 or any(type(x) is not int or not 0<=x<=255 for x in c):
                raise ValueError('译图纯色笔颜色无效。')
        # The white brush remains fixed on the result canvas, but a layer
        # moved after this stroke is composited above it. The ordering belongs
        # to the stroke (not its array index), so undo/repainting cannot
        # make a new stroke inherit an old stroke's z-order.
        if 'raised_layers' in action:
            raised=action['raised_layers']
            if (action['kind']!='solid' or not is_white(action.get('color')) or
                    not isinstance(raised,list) or len(raised)>2000 or
                    any(not isinstance(key,str) or len(key)>256 for key in raised) or
                    len(raised)!=len(set(raised))):
                raise ValueError('无效的结果笔刷图层顺序。')
        # Result-only white strokes carry the original canonical/display
        # rectangles of touched movable lettering. Validate before allocation;
        # historical payloads without this field are migrated on first move.
        if 'layer_poses' in action:
            poses=action['layer_poses']
            if (action['kind']!='solid' or not is_white(action.get('color')) or
                    not isinstance(poses,dict) or len(poses)>2000):
                raise ValueError('无效的结果笔刷图层坐标。')
            for key,pose in poses.items():
                if (not isinstance(key,str) or len(key)>256 or not isinstance(pose,list)
                    or len(pose)!=2 or any(not isinstance(r,list) or len(r)!=4 or
                        any(type(v) is not int for v in r) for r in pose)):
                    raise ValueError('无效的结果笔刷图层坐标。')
                a,b,c,d=pose[0];x,y,u,v=pose[1]
                if not (0<=a<c<=width and 0<=b<d<=height and
                        -100000<=x<u<=100000+width and -100000<=y<v<=100000+height and
                        u-x<=max(1,round(1.6*(c-a))) and v-y<=max(1,round(1.6*(d-b))) and
                        u-x>=max(1,round(.5*(c-a))) and v-y>=max(1,round(.5*(d-b)))):
                    raise ValueError('无效的结果笔刷图层坐标。')
    if total>MAX_POINTS:raise ValueError('译图笔刷路径过多。')
    return payload


def is_white(color):
    """Paper white in the white-return editor means transparent removal.

    Do not apply this rule to extracted lettering or automatic glyph faces:
    their opaque white alpha is genuine ink, not a user brush gesture.
    """
    return color is not None and tuple(color)==(255,255,255)


def add(payload, registered, width, height, kind, points, size, color=None, *, white_is_erase=True):
    p=copy.deepcopy(payload) if matches(payload,registered,width,height) else empty(registered,width,height)
    action=dict(kind=kind,points=[list(map(int,pt)) for pt in points],width=int(size))
    if kind=='solid':
        action['color']=list(map(int,color))
        if white_is_erase and is_white(action['color']):
            action['kind']='erase'
            action.pop('color')
    p['actions'].append(action)
    return validate(p,registered,width,height)


def from_record(record,registered,width,height,*,field='translation_brush'):
    p=record.get(field)
    if p is None or not matches(p,registered,width,height):return None
    return validate(p,registered,width,height)


def read_record(root,source,registered,width,height,*,field='translation_brush'):
    from . import roundtrip_service as service
    path=service.workspace_path(root,Path('复核记录')/f'{Path(source).stem}.json')
    if not path.is_file():return None
    try:record=json.loads(path.read_text(encoding='utf-8'))
    except (FileNotFoundError,json.JSONDecodeError):return None
    if not isinstance(record,dict):return None
    return from_record(record,registered,width,height,field=field)


def stroke_mask(action,width,height):
    """Exact original round-stroke raster, bounded to its local rectangle."""
    points=action['points'];size=action['width']
    xs,ys=zip(*points);pad=(size+1)//2+2
    x,y,u,v=max(0,min(xs)-pad),max(0,min(ys)-pad),min(width,max(xs)+pad+1),min(height,max(ys)+pad+1)
    sl=np.s_[y:v,x:u];stroke=np.zeros((v-y,u-x),np.uint8)
    pts=[(a-x,b-y) for a,b in points]
    radius=size//2
    for a,b in zip(pts,pts[1:]):cv.line(stroke,a,b,1,size,cv.LINE_8)
    for point in pts:cv.circle(stroke,point,radius,1,-1,cv.LINE_8)
    return sl,stroke>0


def planes(payload, *, white_is_erase=True):
    """Rasterize chronological round strokes, with the last stroke winning."""
    h,w=payload['height'],payload['width']
    touched=np.zeros((h,w),bool)
    paint=np.zeros((h,w),bool)
    rgb=np.zeros((h,w,3),np.uint8)
    for action in payload['actions']:
        sl,hit=stroke_mask(action,w,h)
        touched[sl][hit]=True
        opaque=action['kind']=='solid' and (not white_is_erase or not is_white(action['color']))
        paint[sl][hit]=opaque
        rgb[sl][hit]=action['color'] if opaque else 0
    return touched,paint,rgb


def preview_base(donor):
    """Convert straight RGBA to white display without touching source pixels."""
    if donor.shape[2]==4:
        a=donor[...,3:4].astype(np.float32)/255
        return np.rint(donor[...,:3]*a+255*(1-a)).astype(np.uint8)
    return donor.copy()


def preview_stroke(frame,action):
    """Update only the touched preview ROI; same last-stroke semantics as planes."""
    h,w=frame.shape[:2]
    sl,hit=stroke_mask(action,w,h)
    opaque=action['kind']=='solid' and not is_white(action['color'])
    frame[sl][hit]=action['color'] if opaque else 255
    return frame


def preview(donor,payload):
    """White preview of the edited registered translation, never the artwork."""
    out=preview_base(donor)
    for action in payload['actions']:
        preview_stroke(out,action)
    return out


def apply(prepared,payload):
    """Edit the translated layers, not the cleaned base.

    Apply after styling so an eraser cannot be undone by automatic face fill
    or rim generation. White brush strokes erase alpha; other pure-color
    strokes are genuinely opaque and have their own stationary layer. Existing movable layers
    retain their geometry/IDs and saved placements.
    """
    if not payload or not payload['actions']:return prepared
    if not prepared.get('full_sheet'):raise ValueError('译图笔刷需要整页清底图与直接回贴。')
    touched,paint,rgb=planes(payload)
    if touched.shape!=prepared['direct_alpha'].shape:raise ValueError('译图笔刷与图层尺寸不符。')
    for name in ('styled_ink_layers','base_ink_layers'):
        for layer in prepared.get(name,{}).values():
            x,y,u,v=layer['box_xyxy'];local=touched[y:v,x:u]
            layer['alpha'][local]=0.
    alpha=prepared['direct_alpha'];color=prepared['direct_rgb']
    alpha[touched]=0.
    prepared['direct_outline_owners'][touched]=0
    color[paint]=rgb[paint];alpha[paint]=1.
    if paint.any():
        ys,xs=np.nonzero(paint);x,y,u,v=int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)
        sl=np.s_[y:v,x:u]
        prepared['styled_ink_layers'][PAINT_LAYER]=dict(box_xyxy=[x,y,u,v],
            alpha=paint[sl].astype(np.float32),rgb=rgb[sl].copy(),anchor_xy=[(x+u)/2,(y+v)/2])
        prepared['direct_ids'].append(PAINT_LAYER)
        owners=prepared['direct_outline_owners']
        alloc=prepared['direct_outline_allocation']
        alloc[PAINT_LAYER]=max(alloc.values(),default=0)+1
        owners[paint]=alloc[PAINT_LAYER]
    prepared['translation_brush_pixels']=int(touched.sum())
    prepared['translation_brush_paint_pixels']=int(paint.sum())
    return prepared


def apply_result(frame,payload,*,order_out=None):
    """Result-only overlay, in final canvas coordinates (after placement).

    Unlike donor editing, RGB white is intentionally opaque here. Erase
    removes manual result paint, revealing the normally composed result.
    compose() may subsequently reapply newer moved lettering on older white
    strokes using the per-pixel last-action order returned by order_out.
    """
    if not payload or not payload['actions']:return frame
    if frame.shape[:2]!=(payload['height'],payload['width']):
        raise ValueError('结果图笔刷与页面尺寸不符。')
    # Retain only the final paint state inside the union of affected pixels.
    # Optionally report the last active white stroke identity per pixel, for
    # exactly those strokes that were subsequently crossed by moved layers.
    # No full-page alpha/RGB planes or full-page boolean scans for a small pen.
    h,w=frame.shape[:2]
    bounds=[]
    for action in payload['actions']:
        xs,ys=zip(*action['points']);pad=(action['width']+1)//2+2
        bounds.append((max(0,min(xs)-pad),max(0,min(ys)-pad),
                       min(w,max(xs)+pad+1),min(h,max(ys)+pad+1)))
    x=min(b[0] for b in bounds);y=min(b[1] for b in bounds)
    u=max(b[2] for b in bounds);v=max(b[3] for b in bounds)
    paint=np.zeros((v-y,u-x),bool)
    rgb=np.zeros((v-y,u-x,3),np.uint8)
    labels=np.zeros((v-y,u-x),np.uint16) if order_out is not None else None
    for index,action in enumerate(payload['actions'],1):
        sl,hit=stroke_mask(action,w,h)
        local=np.s_[sl[0].start-y:sl[0].stop-y,sl[1].start-x:sl[1].stop-x]
        opaque=action['kind']=='solid'
        paint[local][hit]=opaque
        if opaque:rgb[local][hit]=action['color']
        if labels is not None:
            # Solid colors and newly drawn white strokes remain above the
            # stack. Erase reveals the normal (unpainted) canvas instead.
            labels[local][hit]=index if opaque and action.get('raised_layers') else 0
    if labels is not None and labels.any():
        order_out.update(window=np.s_[y:v,x:u],labels=labels)
    dst=frame[y:v,x:u]
    dst[paint,:3]=rgb[paint]
    if dst.shape[2]==4:dst[paint,3]=255
    return frame


def result_layer_pose(layer, entry):
    from .roundtrip_white_layer import scaled_box, validated_paste_offset, validated_paste_scale
    box,alpha,_,pivot=layer
    offset=validated_paste_offset(entry.get('paste_offset',[0,0]))
    scale=validated_paste_scale(entry.get('paste_scale',100))
    anchor=entry.get('paste_anchor_xy')
    if (not isinstance(anchor,(tuple,list)) or len(anchor)!=2 or
            not all(type(x) in (float,int) and np.isfinite(x) for x in anchor)):
        anchor=pivot
    return [list(map(int,box)),list(scaled_box(box,anchor,offset,scale))]


def capture_result_poses(payload,layers,entries):
    """Anchor each white stroke to the independently moving ink it covered.

    Old projects contain page-only strokes. Capture missing poses against the
    authenticated current archive *before* updating any transforms. Existing
    records are immutable; subsequent moves cannot shift their origin.
    """
    if not payload:return payload
    entries={e['id']:e for e in entries}
    w,h=payload['width'],payload['height']
    for action in payload['actions']:
        if (action['kind']!='solid' or not is_white(action.get('color'))
                or 'layer_poses' in action):continue
        sl,hit=stroke_mask(action,w,h)
        poses={}
        for key,layer in layers.items():
            if key==PAINT_LAYER:continue
            pose=result_layer_pose(layer,entries.get(key,{}))
            x,y,u,v=pose[1]
            a,b,c,d=max(x,sl[1].start),max(y,sl[0].start),min(u,sl[1].stop),min(v,sl[0].stop)
            if a>=c or b>=d:continue
            local_hit=hit[b-sl[0].start:d-sl[0].start,a-sl[1].start:c-sl[1].start]
            if not local_hit.any():continue
            alpha=layer[1]
            if alpha.shape!=(v-y,u-x):
                scale=entries.get(key,{}).get('paste_scale',100)
                from .roundtrip_resampling import resize_alpha,entry_revision
                alpha=resize_alpha(alpha,(u-x,v-y),scale,resample_revision=entry_revision(entries.get(key,{})))
            if np.any(local_hit & (alpha[b-y:d-y,a-x:c-x]>0)):
                poses[key]=pose
        action['layer_poses']=poses
    return payload


def raise_result_layers(payload,keys):
    """Record that these independently moved layers now sit over older white paint.

    The current canvas still retains the white brush pixels behind the layer.
    New strokes get no raised-layer list until another move occurs.
    """
    if not payload:return payload
    ids=tuple(dict.fromkeys(keys))
    for action in payload['actions']:
        if action['kind']=='solid' and is_white(action.get('color')):
            action['raised_layers']=list(dict.fromkeys([*action.get('raised_layers',()),*ids]))
    return payload

def result_layer_masks(payload,layers,entries):
    """Suppress only already-covered ink when its underlying layer is moved.

    Opaque result paint is still composited at the original canvas coordinates.
    A white stroke never drags a solid white block onto the newly exposed art.
    The movable mask uses the source rectangle, so it survives multiple moves,
    rescaling and subsequent restyling. Erasing/undoing result brush actions
    recomputes the mask, not the immutable lettering archive.
    """
    if not payload or not any(a.get('layer_poses') for a in payload['actions']):return {}
    entries={e['id']:e for e in entries}
    w,h=payload['width'],payload['height']
    current={}
    for action in payload['actions']:
        for key,pose in action.get('layer_poses',{}).items():
            if key in layers and key not in current:
                current[key]=result_layer_pose(layers[key],entries.get(key,{}))
    changed={key for action in payload['actions'] for key,pose in action.get('layer_poses',{}).items()
             if key in current and current[key]!=pose}
    if not changed:return {}
    erased=np.zeros((h,w),bool)
    masks={}
    for action in reversed(payload['actions']):
        if action['kind']=='erase':
            sl,hit=stroke_mask(action,w,h)
            erased[sl][hit]=True
            continue
        poses=action.get('layer_poses',{})
        keys=changed & poses.keys()
        if not keys:continue
        sl,hit=stroke_mask(action,w,h)
        hit=hit & ~erased[sl]
        if not hit.any():continue
        for key in keys:
            pose=poses[key]
            if pose==current[key]:continue
            a,b,c,d=pose[0];x,y,u,v=pose[1]
            l,t,r,z=max(x,sl[1].start),max(y,sl[0].start),min(u,sl[1].stop),min(v,sl[0].stop)
            if l>=r or t>=z:continue
            patch=hit[t-sl[0].start:z-sl[0].start,l-sl[1].start:r-sl[1].start]
            if not patch.any():continue
            projection=np.zeros((v-y,u-x),np.uint8)
            projection[t-y:z-y,l-x:r-x]=patch
            # The inverse footprint is conservative at non-integer scale:
            # all source pixels contributing to the old covered raster are
            # hidden, rather than leaving AA fragments that reappear.
            if projection.shape!=(d-b,c-a):
                projection=cv.resize(projection.astype(np.float32),(c-a,d-b),
                    interpolation=cv.INTER_AREA if (u-x)>c-a else cv.INTER_LINEAR)>0
            else:projection=projection>0
            aa,bb,cc,dd=current[key][0]
            l,t,r,z=max(a,aa),max(b,bb),min(c,cc),min(d,dd)
            if l>=r or t>=z:continue
            target=masks.setdefault(key,np.zeros(layers[key][1].shape,bool))
            target[t-bb:z-bb,l-aa:r-aa]|=projection[t-b:z-b,l-a:r-a]
    return masks

def edit_result(root,source,output,registered,payload,*,cache=None,rendered=None):
    """Fast result brush transaction using the authenticated movable layers.

    No detection/extraction, no changes to either input plate. The output
    PNG, receipt and review cursor update together; the immutable layer
    archive remains the authority for undo and subsequent placement.
    """
    from . import roundtrip_original_restore as restore
    from . import roundtrip_service as service
    from .roundtrip_composite import read
    from .roundtrip_layer_archive import load,archive_path as resolve_archive
    from .roundtrip_live_layout import _check, _commit
    from .roundtrip_free_layers import compose
    state,original,frame,receipt,record=restore._inputs(root,source,output)
    if not receipt.get('full_sheet_lettering') or not state['direct']:
        raise ValueError('结果图笔刷需要整图直接回贴。')
    h,w=frame.shape[:2]
    payload=validate(payload,registered,w,h)
    prior=from_record(record,registered,w,h,field='result_brush')
    if prior!=receipt.get('result_brush'):
        raise ValueError('结果图笔刷记录不一致，请先直接回贴。')
    if any(receipt.get(k)!=registered.get(k) for k in ('return_sha256','aligned_sha256')):
        raise ValueError('结果图与当前配准不符，请先直接回贴。')
    digest=receipt.get('direct_layers_sha256')
    if not digest:raise ValueError('缺少独立译字层，请先直接回贴。')
    archive_path=resolve_archive(root,output)
    plate_path=service.workspace_path(root,receipt['clean_preview_rel'])
    state['paths'].update({archive_path:digest,
                           plate_path:receipt['clean_preview_sha256']})
    _check(state['paths'])
    order=receipt.get('free_layer_order',[])
    history=receipt.get(restore.HISTORY,[])
    # A single-page cache stores only the verified normal composition. All
    # source, plate, archive, result and record checks still run every time.
    # The ordered region list and raised-layer order are render authority.
    # Restore-history edits always take the full reconstruction path.
    normal_key=(str(state['root']),str(state['dst']),str(Path(source).resolve()),
                h,w,receipt['source_sha256'],str(archive_path),digest,
                str(plate_path),receipt['clean_preview_sha256'],
                json.dumps(receipt['regions'],sort_keys=True),
                json.dumps(order),registered['aligned_sha256'],registered['return_sha256'])
    reusable=cache is not None and not history and cache.get('key')==normal_key
    archive=None;plate=None
    def unpack():
        nonlocal archive,plate
        if archive is None:
            _,archive=load(root,output,receipt,(h,w))
            if archive is None:raise ValueError('缺少独立译字层，请先直接回贴。')
            plate=read(plate_path)
    if reusable:
        normal=cache['normal']
        archive=cache.get('archive')
        plate=cache.get('plate')
    else:
        if cache is not None:cache.clear()
        unpack()
        normal,_=compose(plate,archive['layers'],receipt['regions'],order,history,original)
    def render_payload(p):
        if not p or not p['actions']:return normal
        if any(a.get('layer_poses') or a.get('raised_layers') for a in p['actions']):
            unpack()
            if (any(a.get('raised_layers') for a in p['actions']) or
                    result_layer_masks(p,archive['layers'],receipt['regions'])):
                rendered,_=compose(plate,archive['layers'],receipt['regions'],order,history,original,result_brush=p)
                return rendered
        return apply_result(normal.copy(),p)
    # Authenticate the existing rendered pixels even on a cache hit.
    expected=render_payload(prior)
    if not np.array_equal(expected,frame):
        if cache is not None:cache.clear()
        raise ValueError('成品和独立图层不一致，请先直接回贴。')
    new=payload if payload and payload['actions'] else None
    if new and any(a['kind']=='solid' and is_white(a.get('color')) and 'layer_poses' not in a
                   for a in new['actions']):
        unpack()
        capture_result_poses(new,archive['layers'],receipt['regions'])
        validate(new,registered,w,h)
    edited=render_payload(new)
    if new:
        record['result_brush']=new
        receipt['result_brush']=new
    else:
        record.pop('result_brush',None)
        receipt.pop('result_brush',None)
    # Original restoration snapshots include the visible result overlay, so
    # refreshing them keeps its independent undo consistent after painting.
    if history:
        base=(plate,archive['layers'],receipt['regions'],order)
        replay=[]
        for action in history:
            before,_=compose(*base,replay,original,result_brush=new)
            shape,box,sl,mask=restore._selection(original,action['shape'])
            after,_=compose(*base,[*replay,action],original,result_brush=new)
            replay.append(dict(action,shape=shape,box=box,before_png=restore._snapshot(before[sl]),
                pixels=int(np.count_nonzero(mask & np.any(before[sl]!=after[sl],axis=2))),
                after_pixel_sha256=restore._digest_pixels(after[sl][mask])))
        receipt[restore.HISTORY]=replay
    # Fast lossless PNG compression for interactive brush commits only.
    # The same atomic transaction and pixel quality are preserved; ordinary
    # exports and all other editing operations retain the existing setting.
    committed=_commit(state,edited,receipt,record,lambda:False,png_compression=3) is not None
    if cache is not None:
        cache.clear()
        if committed and not history and normal.nbytes<=48_000_000:
            cache.update(key=normal_key,normal=normal)
            # Retain the verified layer archive only within the same bounded
            # memory budget; this keeps ordinary consecutive paint strokes
            # off the expensive decoder path.
            if archive is not None and plate is not None:
                size=normal.nbytes+plate.nbytes+archive['protected'].nbytes
                for collection in ('layers','base'):
                    size+=sum(v[1].nbytes+v[2].nbytes for v in archive.get(collection,{}).values())
                size+=sum(v.nbytes for e in archive.get('strokes',{}).values()
                          for v in e.values() if isinstance(v,np.ndarray))
                if size<=48_000_000:cache.update(archive=archive,plate=plate)
    if committed and rendered is not None:
        # Hand the exact committed RGB to Qt once; avoid reading the PNG
        # straight back into the view. No preview is published on failure.
        path=state['dst']
        try:
            st=path.stat()
            key=(path,st.st_mtime_ns,st.st_size,st.st_ino)
            if service.sha(path)==receipt['output_sha256']:
                after=path.stat()
                if key==(path,after.st_mtime_ns,after.st_size,after.st_ino):
                    rendered.update(rgb=edited,key=key)
        except OSError:
            pass # persisted transaction succeeded; ordinary preview can reload
    return committed
