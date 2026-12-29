"""Reviewer-trained repeated SOURCE mark proposals. No raster mutation.
All templates are explicit same-edition native SOURCE crops; only suggestions.
"""
from __future__ import annotations
import hashlib,json,math
from pathlib import Path
import cv2
import numpy as np

SCHEMA='folirina.source_repeat_template.v1'
def _feature(image):
    if not isinstance(image,np.ndarray) or image.dtype!=np.uint8 or image.ndim!=3 or image.shape[2]!=3:raise ValueError('SOURCE 必须为 BGR uint8')
    g=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY).astype(np.float32)
    return np.clip(g-cv2.GaussianBlur(g,(0,0),2),-20,20)

def train(samples, *, match_width=None):
    """samples: (unique page ID, native BGR image, manually confirmed box)."""
    if not 3<=len(samples)<=32 or len({str(x[0]) for x in samples})!=len(samples):raise ValueError('至少三张不同的已确认样本页')
    fs=[]; seen=set(); shape=None; size=None
    for pid,im,box in samples:
        f=_feature(im);h,w=f.shape;x,y,u,v=map(int,box)
        if not (0<=x<u<=w and 0<=y<v<=h and y>=h*.75 and 16<=u-x<=512 and 8<=v-y<=192):raise ValueError('请在页底标记同尺寸水印样本')
        sha=hashlib.sha256(im.tobytes()).hexdigest()
        if sha in seen:raise ValueError('样本图片重复')
        seen.add(sha)
        if shape is None:shape=(h,w);size=(v-y,u-x)
        if shape!=(h,w) or size!=(v-y,u-x):raise ValueError('样本必须来自同尺寸版次，且选区尺寸一致')
        fs.append(f[y:v,x:u])
    a=np.stack(fs);median=np.median(a,axis=0).astype(np.float32);tw=median.shape[1];mw=tw if match_width is None else int(match_width)
    if not 16<=mw<=tw:raise ValueError('匹配宽度无效')
    support=np.abs(median)>2;support[:,mw:]=False
    if support.sum()<80:raise ValueError('重复特征不足')
    # Every reference must contain independent compatible evidence.
    t=median[support];norm=np.linalg.norm(t)
    scores=[float(np.dot(f[support],t)/(max(1e-6,np.linalg.norm(f[support]))*norm)) for f in fs]
    if min(scores)<.5:raise ValueError('样本水印特征不一致，请重新选取')
    return {'schema':SCHEMA,'native_shape':list(shape),'sample_ids':[str(x[0]) for x in samples],'template':median.tolist(),'match_width':mw,'sample_scores':scores}

def load(path):
    p=Path(path)
    if p.stat().st_size>4_000_000:raise ValueError('水印模板过大')
    d=json.loads(p.read_text(encoding='utf-8'));_validate(d);return d

def _validate(d):
    # Every malformed template is a ValueError, never AttributeError/KeyError.
    if not isinstance(d,dict):raise ValueError('模板无效')
    ids=d.get('sample_ids')
    if d.get('schema')!=SCHEMA or not isinstance(ids,list) or not 3<=len(ids)<=32 or len({str(x) for x in ids})!=len(ids):raise ValueError('模板无效')
    shape=d.get('native_shape')
    if not isinstance(shape,(list,tuple)) or len(shape)!=2 or any(isinstance(x,bool) or not isinstance(x,(int,float)) or int(x)!=x or x<=0 for x in shape):raise ValueError('模板无效')
    d['native_shape']=[int(shape[0]),int(shape[1])]
    try:
        t=np.asarray(d['template'],np.float32);w=int(d['match_width'])
    except (KeyError,TypeError,ValueError,OverflowError):raise ValueError('模板特征无效') from None
    if t.ndim!=2 or not 8<=t.shape[0]<=192 or not 16<=t.shape[1]<=512 or not np.isfinite(t).all() or np.max(np.abs(t))>20.001:raise ValueError('模板特征无效')
    s=np.abs(t)>2
    if not 16<=w<=t.shape[1]:raise ValueError('模板匹配宽度无效')
    s[:,w:]=False
    if s.sum()<80:raise ValueError('模板支持不足')
    return t,s.astype(np.uint8)

def suggest(source,template, *, threshold=.55):
    """At most one proposal per template. Require score and distinct peak.
    A box is review guidance, NOT a pixel-accurate watermark mask."""
    t,m=_validate(template);f=_feature(source);h,w=f.shape;th,tw=t.shape
    if list(f.shape)!=template['native_shape']:return {'status':'size_mismatch','candidate':None}
    if not .55<=threshold<=1:raise ValueError('匹配阈值不得低于0.55')
    # train() accepts any box with y>=75% of page height (bottom margin can
    # be far smaller than the old search band), so search that whole range.
    start=math.ceil(h*.75);band=h-start
    if band<th or w<tw:return {'status':'size_mismatch','candidate':None}
    r=cv2.matchTemplate(f[start:],t,cv2.TM_CCORR_NORMED,mask=m);r=np.nan_to_num(r,nan=-1,posinf=-1,neginf=-1)
    _,best,_,(x,y)=cv2.minMaxLoc(r);r[max(0,y-5):y+6,max(0,x-8):x+9]=-1
    second=float(r.max());box=[x,start+y,x+tw,start+y+th]
    ok=best>=threshold and best-second>=.08
    return {'status':'suggested' if ok else 'uncertain','score':float(best),'second_score':second,'candidate':box if ok else None,'review_required':True}

def project_candidate(box,matrix,native_shape,scope,valid):
    """Bound the proposal to the selected review scope; never expand authority."""
    h,w=map(int,native_shape);x,y,u,v=map(int,box)
    if not 0<=x<u<=w or not 0<=y<v<=h:raise ValueError('建议选区无效')
    H=np.asarray(matrix,np.float64)
    if H.shape==(2,3):H=np.vstack((H,[0,0,1]))
    if H.shape!=(3,3) or not np.isfinite(H).all() or abs(np.linalg.det(H))<1e-12:raise ValueError('配准矩阵无效')
    if scope.shape!=valid.shape or scope.ndim!=2:raise ValueError('授权蒙版尺寸无效')
    native=np.zeros((h,w),np.uint8);native[y:v,x:u]=255
    return (cv2.warpPerspective(native,H,(scope.shape[1],scope.shape[0]),flags=cv2.INTER_NEAREST)>0)&scope.astype(bool)&valid.astype(bool)


def protect_confirmed_glyphs(proposal, confirmed, *, radius=2):
    """Trim a review proposal around explicitly selected, verified Chinese ink.

    Radius includes a sampling guard. Never infer confirmation from all dark
    pixels in the proposed watermark box; the reviewer must select real text.
    """
    if not isinstance(proposal,np.ndarray) or not isinstance(confirmed,np.ndarray) or proposal.ndim!=2 or proposal.shape!=confirmed.shape or type(radius) is not int or not 2<=radius<=12:
        raise ValueError('正文保护蒙版或扩边无效')
    p=proposal.astype(bool); c=confirmed.astype(bool)
    guard=cv2.dilate(c.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_RECT,(2*radius+1,2*radius+1)))>0
    return p&~guard, {'proposal_pixels':int(p.sum()),'confirmed_overlap':int((p&c).sum()),'protected_pixels':int((p&guard).sum())}
