"""Content-only page pairing for independently shuffled editions.

Thumbnail cues are retrieval only. No filename, sort position or page number
may certify a pairing. Local feature geometry and appearance must agree, then
a sparse one-to-one solver may accept only unambiguous edges (or abstain).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

from .io_utils import list_images
from .models import PagePair


class PairingCancelled(Exception):
    pass


@dataclass(slots=True)
class _Page:
    gray: np.ndarray
    signature: np.ndarray
    rotated: np.ndarray
    points: np.ndarray
    descriptors: np.ndarray | None
    sift: tuple | None = None


def _thumb_signature(gray):
    blocks=[]
    for trim in (0,.075):
        h,w=gray.shape
        di,dj=round(h*trim),round(w*trim)
        g=cv.resize(gray[di:h-di,dj:w-dj],(44,60),interpolation=cv.INTER_AREA).astype(np.float32)
        low=cv.GaussianBlur(g,(5,5),1.15)
        edge=cv.magnitude(cv.Sobel(low,cv.CV_32F,1,0),cv.Sobel(low,cv.CV_32F,0,1))
        edge=cv.resize(cv.GaussianBlur(edge,(7,7),1.65),(22,30),interpolation=cv.INTER_AREA)
        freq=cv.dct(low)[:12,:12].flatten()[1:]
        bright=cv.resize(low,(22,30),interpolation=cv.INTER_AREA)
        for value,weight in [(bright,.53),(edge,.69),(freq,.49)]:
            v=value.flatten().copy()
            v-=np.mean(v)
            blocks.append(weight*v/max(1e-6,np.linalg.norm(v)))
    z=np.concatenate(blocks)
    return np.float32(z/max(1e-6,np.linalg.norm(z)))


def _point_arrays(feature,gray):
    k,d=feature.detectAndCompute(gray,None)
    return np.asarray([p.pt for p in k],np.float32).reshape(-1,2),d


def _load(path,orb):
    try:
        with Image.open(path) as image:
            image.draft("L",(600,750))
            image=ImageOps.exif_transpose(image)
            image.thumbnail((760,760),Image.Resampling.LANCZOS)
            if 'A' in image.getbands() or 'transparency' in image.info:
                matte=Image.new('RGBA',image.size,'white')
                matte.alpha_composite(image.convert('RGBA'))
                image=matte
            gray=np.asarray(image.convert('L')).copy()
    except (OSError,ValueError,UnidentifiedImageError,Image.DecompressionBombError):
        return None
    if min(gray.shape)<48 or np.std(gray)<4:
        return None
    pts,ds=_point_arrays(orb,gray)
    return _Page(gray,_thumb_signature(gray),_thumb_signature(gray[::-1,::-1]),pts,ds)


def _mutual(a,b,norm,limit):
    if a is None or b is None or min(len(a),len(b))<10:
        return []
    matcher=cv.BFMatcher(norm)
    f=matcher.knnMatch(a,b,k=2)
    g=matcher.knnMatch(b,a,k=2)
    inverse={m.queryIdx:m.trainIdx for m,n in g if m.distance<.89*n.distance}
    return [(m.queryIdx,m.trainIdx) for m,n in f
            if m.distance<limit*n.distance and inverse.get(m.trainIdx)==m.queryIdx]


def _coverage(pts,shape):
    return float(cv.contourArea(cv.convexHull(pts)))/max(1,np.prod(shape))


def _ink_corr(a,b,m):
    h,w=b.shape
    size=(w,h)
    aligned=cv.warpAffine(a,m,size,flags=cv.INTER_LINEAR,borderValue=255)
    support=cv.warpAffine(np.ones(a.shape,np.uint8),m,size,flags=cv.INTER_NEAREST)>0
    # Downsample after alignment, minimizing replaced speech and scan noise.
    aa=cv.resize(aligned,(42,56),interpolation=cv.INTER_AREA).astype(np.float32)
    bb=cv.resize(b,(42,56),interpolation=cv.INTER_AREA).astype(np.float32)
    safe=cv.resize(support.astype(np.float32),(42,56),interpolation=cv.INTER_AREA)>.98
    if np.mean(safe)<.56:return -1.
    x,y=aa[safe],bb[safe]
    x-=np.mean(x);y-=np.mean(y)
    photo=float(np.dot(x,y)/max(1.,np.linalg.norm(x)*np.linalg.norm(y)))
    # Broad image agreement can come from flat paper, a shared gradient
    # or metadata. Check that the registered artwork also has actual edges.
    sm=min(720/max(h,w),1.)
    size=(max(1,round(w*sm)),max(1,round(h*sm)))
    aa=cv.resize(aligned,size,interpolation=cv.INTER_AREA)
    bb=cv.resize(b,size,interpolation=cv.INTER_AREA)
    ok=cv.resize(support.astype(np.uint8),size,interpolation=cv.INTER_NEAREST)>0
    ok=cv.erode(ok.astype(np.uint8),np.ones((7,7),np.uint8))>0
    sigma=max(2.,max(size)/180.)
    ea=(cv.Canny(cv.GaussianBlur(aa,(0,0),sigma),45,125)>0)&ok
    eb=(cv.Canny(cv.GaussianBlur(bb,(0,0),sigma),45,125)>0)&ok
    na,nb=int(ea.sum()),int(eb.sum())
    kernel=cv.getStructuringElement(cv.MORPH_ELLIPSE,(5,5))
    ea_near=cv.dilate(ea.astype(np.uint8),kernel)>0
    eb_near=cv.dilate(eb.astype(np.uint8),kernel)>0
    score=(np.count_nonzero(ea&eb_near)+np.count_nonzero(eb&ea_near))/max(1,na+nb)
    if min(na,nb)<28 or score<.30:
        return -1.
    return photo


def _geometry(a,b,ak,bk,ad,bd,*,sift=False):
    pairs=_mutual(ad,bd,cv.NORM_L2 if sift else cv.NORM_HAMMING,.76 if sift else .78)
    minimum=13 if sift else 15
    if len(pairs)<minimum:return None
    i,j=np.asarray(pairs).T
    av,bv=ak[i],bk[j]
    mx,flag=cv.estimateAffine2D(av,bv,method=cv.RANSAC,ransacReprojThreshold=3.3,
                                maxIters=1600,confidence=.997,refineIters=8)
    if mx is None or flag is None or not np.isfinite(mx).all():return None
    vv=np.linalg.svd(mx[:,:2],compute_uv=False)
    if np.linalg.det(mx[:,:2])<=0 or not .51<=vv[-1]<=vv[0]<=1.9 or vv[0]>1.45*vv[-1]:
        return None
    keep=flag.ravel()>0;n=int(keep.sum())
    if n<minimum or n/len(av)<.42:return None
    aa,bb=av[keep],bv[keep]
    cov=min(_coverage(aa,a.shape),_coverage(bb,b.shape))
    if cov<.042:return None
    # Independently reject repeated crop logos, page labels and one panel.
    for pts,img in ((aa,a),(bb,b)):
        spans=np.ptp(pts,axis=0)/np.asarray(img.shape[::-1])
        boxes=np.minimum(3,np.floor(4*pts/np.asarray(img.shape[::-1])).astype(int))
        if min(spans)<.24 or len(np.unique(boxes[:,0]+4*boxes[:,1]))<4:return None
    err=np.linalg.norm(aa@mx[:,:2].T+mx[:,2]-bb,axis=1)
    if np.quantile(err,.90)>3.25:return None
    similarity=_ink_corr(a,b,mx)
    if similarity<(.57 if n<44 else .44):return None
    score=.45*max(0.,similarity)+.24*min(1.,n/75)+.20*min(1.,cov/.49)+.11*n/len(av)
    return float(score),n,float(cov),float(similarity),float(np.median(err))


def _shortlist(a,b,k):
    # Blocked retrieval, union of candidates from each direction so a page
    # competes against its closest rival on *both* sides of the collection.
    s=np.stack([p.signature if p is not None else np.zeros_like(next(x.signature for x in a if x))
                for p in a])
    r=np.stack([p.rotated if p is not None else np.zeros(s.shape[1],np.float32) for p in a])
    t=np.stack([p.signature if p is not None else np.zeros(s.shape[1],np.float32) for p in b])
    selected={}
    for left,other,turned,reverse in ((s,t,r,False),(t,s,None,True)):
        size=min(len(other),k)
        for start in range(0,len(left),96):
            stop=min(len(left),start+96)
            local=left[start:stop]
            matrix=local@other.T
            matrix=np.maximum(matrix,turned[start:stop]@other.T if not reverse else local@r.T)
            order=np.argpartition(-matrix,size-1,axis=1)[:,:size]
            for i,cols in enumerate(order):
                for j in cols.tolist():
                    x,y=(j,start+i) if reverse else (start+i,j)
                    if a[x] is not None and b[y] is not None:
                        selected[x,y]=float(matrix[i,j])
    return selected


def _assign(evidence,n,m,*,margin=.060):
    """Weak, tied, or runner-up edges go to dummy slots, not the next page."""
    ls={};rs={}
    for (i,j),data in evidence.items():
        ls.setdefault(i,[]).append((data[0],j))
        rs.setdefault(j,[]).append((data[0],i))
    for groups in (ls,rs):
        for group in groups.values():group.sort(reverse=True)
    ri=list(range(n));ci=list(range(m,m+n));weight=[1.]*n;eligible={}
    for (i,j),data in evidence.items():
        s=data[0]
        if s<.39:continue
        if ls[i][0][1]!=j or rs[j][0][1]!=i:continue
        alt=max(ls[i][1][0] if len(ls[i])>1 else 0.,rs[j][1][0] if len(rs[j])>1 else 0.)
        if s-alt<margin:continue
        eligible[i,j]=(data,s-alt)
        ri.append(i);ci.append(j);weight.append(1.01-s)
    mat=csr_matrix((weight,(ri,ci)),shape=(n,m+n))
    ix,jx=min_weight_full_bipartite_matching(mat)
    return {(int(i),int(j)):eligible[i,j] for i,j in zip(ix,jx) if (i,j) in eligible}


def folder_snapshot(source_dir,target_dir):
    """Detect batch refreshes on disk before a proposal can replace the pairing."""
    snapshot=[]
    for root in (source_dir,target_dir):
        files=[]
        for path in list_images(root):
            stat=path.stat()
            files.append((str(path),stat.st_size,stat.st_mtime_ns,stat.st_ino))
        snapshot.append(tuple(files))
    return tuple(snapshot)


def pair_unordered(source_dir,target_dir,*,stopped=lambda:False,progress=lambda *_:None):
    """Return verified pairs and unmatched paths. Reads images; writes nothing."""
    sp,tp=list_images(source_dir),list_images(target_dir)
    n,m=len(sp),len(tp)
    result=[]
    if not n or not m:return result,list(map(str,sp)),list(map(str,tp))
    if max(n,m)>1500:
        raise ValueError('单次最多每边 1500 页；可按卷分开配对。')
    def check():
        if stopped():raise PairingCancelled()
    orb=cv.ORB_create(nfeatures=650,edgeThreshold=17,fastThreshold=10)
    pages=[]
    done=0
    for side in (sp,tp):
        buf=[]
        for j,path in enumerate(side):
            check();buf.append(_load(path,orb))
            done+=1
            progress('提取页面特征',done,n+m)
        pages.append(buf)
    a,b=pages
    if not any(a) or not any(b):return [],list(map(str,sp)),list(map(str,tp))
    candidates=_shortlist(a,b,8)
    evidence={}
    ordered=sorted(candidates,key=lambda x:(-candidates[x],x))
    for q,(i,j) in enumerate(ordered):
        check()
        x,y=a[i],b[j]
        ev=_geometry(x.gray,y.gray,x.points,y.points,x.descriptors,y.descriptors)
        if ev is not None:evidence[i,j]=(*ev,'ORB')
        if q%8==0:progress('核验同页几何',q,len(ordered))
    seen_a={i for i,j in evidence};seen_b={j for i,j in evidence}
    # SIFT revisits at most three strong thumbnail candidates per still
    # unresolved side. If an alternative near a strong hit also passes
    # geometry, the final runner-up check will hold both for review.
    queue=[];c1={};c2={}
    for i,j in ordered:
        take_a=i not in seen_a and c1.get(i,0)<3
        take_b=j not in seen_b and c2.get(j,0)<3
        if (i,j) not in evidence and (take_a or take_b) and candidates[i,j]>=.44:
            queue.append((i,j))
            if take_a:c1[i]=c1.get(i,0)+1
            if take_b:c2[j]=c2.get(j,0)+1
    sift=cv.SIFT_create(nfeatures=700,contrastThreshold=.026) if queue else None
    for q,(i,j) in enumerate(queue):
        check()
        x,y=a[i],b[j]
        for p in (x,y):
            if p.sift is None:p.sift=_point_arrays(sift,p.gray)
        ev=_geometry(x.gray,y.gray,x.sift[0],y.sift[0],x.sift[1],y.sift[1],sift=True)
        if ev is not None:evidence[i,j]=(*ev,'SIFT')
        if q%6==0:progress('复核难配页面',q,len(queue))
    check()
    chosen=_assign(evidence,n,m)
    for (i,j),(ev,gap) in sorted(chosen.items(),key=lambda it:it[0][1]):
        s,n_in,cov,cor,err,method=ev
        result.append(PagePair(str(sp[i]),str(tp[j]),i,j,float(min(.99,.5+.5*s)),1-s,
             ['pairing=unordered',f'geometric={method}',f'inliers={n_in}',f'spatial_coverage={cov:.3f}',
              f'aligned_similarity={cor:.3f}',f'median_error_px={err:.2f}',f'alternative_margin={gap:.3f}']))
    good_s={p.source_index for p in result};good_t={p.target_index for p in result}
    return result,[str(p) for i,p in enumerate(sp) if i not in good_s],[str(p) for j,p in enumerate(tp) if j not in good_t]
