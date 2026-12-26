"""Optional Folirina R2 roundtrip companion. No external uploads or translation calls."""
import argparse, hashlib,json,math,time
from pathlib import Path
from PIL import Image
import cv2 as cv
import numpy as np
from .roundtrip_composite import read,align,apply

def save_json(path,x):path.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def detect(s,im,*,focused=False,include_sfx=True,paired=False):
    from .roundtrip_focus import apply_focus
    h,w=im.shape[:2]
    rgb=cv.resize(im,(1152,1152),interpolation=cv.INTER_LINEAR).astype('float32')/255.
    rgb=(rgb-np.float32([.485,.456,.406]))/np.float32([.229,.224,.225])
    outputs=s.run(['dets','labels','masks'] if (focused or paired) else ['dets','labels'],{'input':np.ascontiguousarray(rgb.transpose(2,0,1)[None])})
    dets,logits=outputs[:2]
    bubbles=[]
    reg=[]
    for i,(b,l) in enumerate(zip(dets[0],logits[0])):
        k=int(l[:4].argmax());score=float(1/(1+np.exp(-float(l[k]))))
        if k>(2 if focused else 1) or (k==1 and not include_sfx) or score<([.15,.15,.50] if paired else [.25,.20,.50])[k]:continue
        x,y,ww,hh=map(float,b)
        a=max(0,int((x-ww/2)*w));c=min(w,math.ceil((x+ww/2)*w));b=max(0,int((y-hh/2)*h));d=min(h,math.ceil((y+hh/2)*h))
        if c-a<5 or d-b<5:continue
        if k==2:
            bubbles.append(dict(bbox_xyxy=[a,b,c,d],mask=outputs[2][0][i]>0));continue
        dx=min(83,max(29,round((c-a)*.32)));dy=min(100,max(32,round((d-b)*.24)))
        reg.append(dict(id=f'q{i:03d}',origin='koharu',label=['text','sfx'][k],score=score,bbox_xyxy=[a,b,c,d],gemini_context_bbox_xyxy=[max(0,a-dx),max(0,b-dy),min(w,c+dx),min(h,d+dy)]))
        if focused or paired:
            from .koharu_mask_codec import encode_mask
            payload=encode_mask(outputs[2][0][i]>0)
            if payload is not None:
                reg[-1]['cleanup_glyph_mask']=payload
    if paired:
        from .roundtrip_candidate_fusion import fuse_candidates
        reg=fuse_candidates(reg,w,h)
    return apply_focus(reg,bubbles,w,h) if focused else widen_sparse_context(reg,w,h)

def widen_sparse_context(reg,w,h):
    # Skinny signs/few regions do not provide enough unchanged landmark texture.
    # Increase sender context only; never change the crop/write authorization.
    sizes=[r["bbox_xyxy"][2]-r["bbox_xyxy"][0] for r in reg]
    if not sizes or float(np.median(sizes))>62:return reg
    for r in reg:
        a,b,c,d=r["bbox_xyxy"]
        r["gemini_context_bbox_xyxy"]=[max(0,a-103),max(0,b-72),min(w,c+103),min(h,d+72)]
    return reg

def export(model, originals, out):
    import os
    os.environ.setdefault('ORT_DISABLE_TELEMETRY','1')
    import onnxruntime as ort
    so=ort.SessionOptions();so.intra_op_num_threads=4;so.inter_op_num_threads=1
    session=ort.InferenceSession(str(model),sess_options=so,providers=['CPUExecutionProvider'])
    out.mkdir(parents=True,exist_ok=True)
    for p in originals:
        start=time.perf_counter();im=read(p);h,w=im.shape[:2]
        from .roundtrip_focus import focus_alpha
        reg=detect(session,im,focused=True);img=np.zeros((h,w,4),np.uint8)
        for r in reg:
            if r.get('focus_review'):continue
            a,b,c,d=r['gemini_context_bbox_xyxy']
            keep=focus_alpha(r,r['bbox_xyxy'],(a,b,c,d),w,h)>0
            img[b:d,a:c,:3][keep]=im[b:d,a:c][keep]
            img[b:d,a:c,3][keep]=255
        if not img[:,:,3].any():
            print(p.stem, 'no exportable writing; review',flush=True);continue
        mask=img[:,:,3]>0
        assert np.array_equal(img[mask,:3],im[mask]) and not np.any(img[~mask])
        Image.fromarray(img).save(out/f'{p.stem}.png')
        save_json(out/f'{p.stem}.json',dict(source_sha256=sha(p),width=w,height=h,regions=reg))
        print(p.stem, len(reg),round(time.perf_counter()-start,2),flush=True)

def restore(originals,layers,returns,reviews,out):
    out.mkdir(parents=True,exist_ok=True);results={}
    for p in originals:
        try:
            m=json.loads((layers/f'{p.stem}.json').read_text()); rr=json.loads((reviews/f'{p.stem}.json').read_text())
            f=returns/f'{p.stem}.jpg'
            if sha(p)!=m['source_sha256'] or sha(f)!=rr['return_sha256']:raise ValueError('identity mismatch')
            if not rr['regions']:raise ValueError('no approved regions')
            src=read(p); ret=read(f);aligned,qa=align(src,ret,m['regions'])
            img,active,edits=apply(src,aligned,m['regions'],rr['regions'])
            assert not np.any((img!=src)[~active])
            Image.fromarray(img).save(out/f'{p.stem}.png')
            results[p.stem]=dict(status='ok',approved=len(edits),outside_changed=0,qa=qa,edits=edits)
        except (ValueError,OSError,cv.error) as e:
            results[p.stem]=dict(status='review',reason=str(e))
    save_json(out/'batch-results.json',results)
    print({p:[v['status'],v.get('approved',v.get('reason'))] for p,v in results.items()})
    return results

def main():
    parser=argparse.ArgumentParser()
    modes=parser.add_subparsers(dest='mode',required=True)
    for mode,keys in [('export',('model','out')),('restore',('layers','returns','reviews','out'))]:
        q=modes.add_parser(mode)
        for key in keys:q.add_argument('--'+key,type=Path,required=True)
        q.add_argument('originals',type=Path,nargs='+')
    a=parser.parse_args()
    if len({p.stem.casefold() for p in a.originals})!=len(a.originals):parser.error('duplicate page IDs')
    source_paths={p.resolve() for p in a.originals}
    if any((a.out/f'{p.stem}.png').resolve() in source_paths for p in a.originals):parser.error('output would overwrite source image')
    if a.mode=='export': export(a.model,a.originals,a.out)
    else: return int(any(r['status']!='ok' for r in restore(a.originals,a.layers,a.returns,a.reviews,a.out).values()))
if __name__=='__main__':raise SystemExit(main())
