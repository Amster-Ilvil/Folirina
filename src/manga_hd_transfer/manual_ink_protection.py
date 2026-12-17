"""Conservative opt-in glyph candidate extraction for broad manual scopes.
Never promote the authorization to foreground; reject ambiguous components.
Works in aligned native pixel coordinates; existing ink is preserved.
"""
import cv2
import numpy as np


def protected_ink_support(source, before, scope, *, polarity='dark', low=35, high=220, preserve_existing=True, core_only=False, reject_isolated_specks=False):
    if source.shape != before.shape or scope.shape != source.shape[:2]:
        raise ValueError('字形保护范围尺寸不匹配')
    if polarity not in ('dark','light') or not 0 <= low < high <= 255:
        raise ValueError('字形参数无效')
    scope=np.asarray(scope,dtype=bool)
    yy,xx=np.where(scope)
    if not len(xx):raise ValueError('请先圈选文字范围')
    h,w=scope.shape
    x,y,u,v=max(0,int(xx.min())-8),max(0,int(yy.min())-8),min(w,int(xx.max())+9),min(h,int(yy.max())+9)
    local=scope[y:v,x:u]
    g=cv2.cvtColor(source[y:v,x:u],cv2.COLOR_BGR2GRAY)
    b=cv2.cvtColor(before[y:v,x:u],cv2.COLOR_BGR2GRAY)
    if polarity=='light':g=255-g;b=255-b
    # A strong core, surrounded by opposite-polarity paper/outline, is
    # required. Never use the upper alpha threshold as segmentation.
    core_threshold=min(55,max(35,(low if polarity=='dark' else 255-high)+7))
    strong=(g<=core_threshold).astype(np.uint8)
    n,labels,stats,_=cv2.connectedComponentsWithStats(strong,8)
    distance=cv2.distanceTransform((g<205).astype(np.uint8),cv2.DIST_L2,5)
    existing=cv2.dilate((b<85).astype(np.uint8),np.ones((7,7),np.uint8))>0
    seed=np.zeros_like(local); accepted=0; existing_count=0; rejected=0
    k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
    # Evaluate complete components, not components artificially cut by a rectangle.
    for i in range(1,n):
        a,c,ww,hh,area=map(int,stats[i]);sl=np.s_[c:c+hh,a:a+ww]
        m=labels[sl]==i
        if not np.any(m&local[sl]):continue
        if area<12 or not np.all(local[sl][m]) or a==0 or c==0 or a+ww==g.shape[1] or c+hh==g.shape[0]:
            rejected+=1;continue
        padded=np.pad(m.astype(np.uint8),1)
        edge=m & ~(cv2.erode(padded,k)[1:-1,1:-1]>0)
        thickness=float(cv2.distanceTransform(padded,cv2.DIST_L2,5).max())
        if float((distance[sl][edge]<=5).mean())<.88 or thickness<1.9 or (max(ww,hh)>6*min(ww,hh) and thickness<3):
            rejected+=1;continue
        # Existing aligned punctuation or line art does not need repainting.
        if preserve_existing and float(existing[sl][m].mean())>=.94 and float((b[sl][m]<85).mean())>=.85:
            existing_count+=1;continue
        seed[sl]|=m;accepted+=1
    if reject_isolated_specks and seed.any():
        # Tiny isolated texture fragments lack the spatial support of a glyph
        # group. Retain small punctuation close to larger accepted strokes.
        n2,l2,st2,_=cv2.connectedComponentsWithStats(seed.astype(np.uint8),8)
        major=np.isin(l2,np.flatnonzero((st2[:,cv2.CC_STAT_AREA]>=24)&(np.arange(n2)>0)))
        if major.any():
            d=cv2.distanceTransform((~major).astype(np.uint8),cv2.DIST_L2,5)
            for i in range(1,n2):
                if st2[i,cv2.CC_STAT_AREA]>=24:continue
                x2,y2,w2,h2,_=map(int,st2[i]);sl2=np.s_[y2:y2+h2,x2:x2+w2];m2=l2[sl2]==i
                if float(d[sl2][m2].min())>18:
                    seed[sl2]&=~m2;accepted-=1;rejected+=1
    if not seed.any():raise ValueError('未发现可靠的新字芯（可能已有文字或背景复杂）；请缩小范围或切换精细手工模式。')
    # Recover anti-aliased edges only near accepted cores. No unbounded flood.
    support=(cv2.dilate(seed.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))>0)&local
    out=np.zeros_like(scope);out[y:v,x:u]=seed if core_only else support
    return out,{'accepted_components':accepted,'existing_components':existing_count,'rejected_components':rejected,'core_pixels':int(seed.sum()),'support_pixels':int(support.sum())}


def guided_ink_support(source, before, scope, brush, *, polarity='dark', low=35, high=220):
    """Explicit user brush evidence, bounded to the brush and visible contrast pixels.
    No component flood or opposite-polarity outline prerequisite. A brush is
    not an authorization rectangle, and this is never an automatic fallback.
    """
    if source.shape != before.shape or scope.shape != source.shape[:2] or brush.shape != scope.shape:
        raise ValueError('补笔范围尺寸不匹配')
    if polarity not in ('dark','light') or not 0 <= low < high <= 255:
        raise ValueError('字形参数无效')
    scope=np.asarray(scope,bool);brush=np.asarray(brush,bool)&scope
    if not brush.any():raise ValueError('请用小画笔点选实际文字笔画')
    g=cv2.cvtColor(source,cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Human brush evidence: match the renderer's contrast acceptance exactly.
    # No separate dark-core or complete-component prerequisite.
    if high-low<24:raise ValueError('字形对比参数无效')
    alpha=np.clip((high-g)/(high-low) if polarity=='dark' else (g-low)/(high-low),0,1)
    support=(np.rint(alpha*255)>=16)&brush
    if not support.any():raise ValueError('画笔未触及当前极性和阈值下的可见字形；请调整极性或阈值')
    return support, {'guided_core_pixels':int(support.sum()),'guided_support_pixels':int(support.sum())}
