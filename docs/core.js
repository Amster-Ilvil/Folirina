import {alignmentKey} from './auto_replace.js';
import {invertH} from './homography.js';
import {applyReviewedTransfer} from './reviewed_masks.js';
import {samplePaper,applyProtectedInk,applyRegisteredTexturePatch} from './color_composite.js';
/* Folirina Web Lite. Non-AI port informed by Folirina's page_pairing, registration and direct_patch modules.
   Target is always the immutable original base. No original pixels are overwritten. */
export const isImageName = s => /\.(png|jpe?g|webp|bmp|gif)$/i.test(s);
export const naturalCompare = (a,b) => a.localeCompare(b,undefined,{numeric:true,sensitivity:'base'});
export const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
export const safeName=s=>String(s).replace(/[\\/<>:"|?*\x00-\x1f]/g,'_').replace(/^\.+/,'').slice(0,150)||'page.png';
const cache = new Map();
export function clearBitmaps(){for(const b of cache.values()){if(b.bitmap?.close)b.bitmap.close()}cache.clear()}
export async function bitmap(item){
 if(!item) return null;
 const k=item.id;
 if(cache.has(k)){const entry=cache.get(k);cache.delete(k);cache.set(k,entry);return entry.promise}
 const promise=createImageBitmap(item.blob,{imageOrientation:'from-image'});
 cache.set(k,{promise,bitmap:null});
 try {const b=await promise;const v=cache.get(k);if(v)v.bitmap=b;while(cache.size>5){let [old,e]=cache.entries().next().value;cache.delete(old);if(e.bitmap?.close)e.bitmap.close()}return b}
 catch(err){cache.delete(k);throw err}
}
export async function unpack(files,prefix){
 const out=[];let seq=0;
 for(const f of files){
   if(/\.(zip|cbz)$/i.test(f.name)){
     const z=await JSZip.loadAsync(f);
     const entries=Object.values(z.files).filter(e=>!e.dir&&!/(^|\/)__MACOSX\//i.test(e.name)&&!/(^|\/)\._/.test(e.name)&&isImageName(e.name)).sort((a,b)=>naturalCompare(a.name,b.name));
     if(entries.length>1000)throw Error('单个 ZIP 最多导入 1000 张图片');
     if(out.length+entries.length>1000)throw Error('单批最多导入 1000 页');
     for(const e of entries){if(e._data?.uncompressedSize>60*1024*1024)throw Error('ZIP 内有超过 60MB 的图片，请分卷导入');const blob=await e.async('blob');out.push({id:`${prefix}-${++seq}-${Date.now()}`,name:e.name,blob})}
   }else if(isImageName(f.name))out.push({id:`${prefix}-${++seq}-${Date.now()}`,name:f.webkitRelativePath||f.name,blob:f});
 }
 if(out.length>1000)throw Error('单批最多导入 1000 页');
 out.sort((a,b)=>naturalCompare(a.name,b.name));
 // Allocate URLs only after every archive was successfully read.
 for(const item of out)item.url=URL.createObjectURL(item.blob);
 return out;
}
export function releaseItems(items){items.forEach(i=>URL.revokeObjectURL(i.url));clearBitmaps()}
export function defaultPair(targetIndex,sourceCount){return {tgt:targetIndex,src:targetIndex<sourceCount?targetIndex:null,skip:false,dx:0,dy:0,scale:1,affine:null,homography:null,alignDiagnostics:null,edits:[],undo:[],redo:[],score:null}}
export function nativeCanvas(w,h){const c=document.createElement('canvas');c.width=w;c.height=h;return c}
export function brushOrSelectionMask(edit,x,y,w,h){
 const c=nativeCanvas(w,h),cx=c.getContext('2d');cx.fillStyle='#fff';cx.strokeStyle='#fff';cx.lineCap='round';cx.lineJoin='round';
 if(edit.shape==='ellipse'||edit.shape==='rect'){
   const l=Math.min(edit.start.x,edit.end.x)-x,t=Math.min(edit.start.y,edit.end.y)-y;
   const rw=Math.abs(edit.end.x-edit.start.x),rh=Math.abs(edit.end.y-edit.start.y);
   const guard=Math.min(4,Math.min(rw,rh)*.11);
   if(rw<=guard*2||rh<=guard*2)return cx.getImageData(0,0,w,h).data;
   if(edit.shape==='ellipse'){cx.beginPath();cx.ellipse(l+rw/2,t+rh/2,rw/2-guard,rh/2-guard,0,0,Math.PI*2);cx.fill()}
   else cx.fillRect(l+guard,t+guard,rw-guard*2,rh-guard*2);
 }else{
   const p=edit.points||[];cx.lineWidth=edit.brush||20;
   if(p.length===1){cx.beginPath();cx.arc(p[0].x-x,p[0].y-y,cx.lineWidth/2,0,Math.PI*2);cx.fill()}
   else if(p.length>1){cx.beginPath();cx.moveTo(p[0].x-x,p[0].y-y);for(let i=1;i<p.length;i++)cx.lineTo(p[i].x-x,p[i].y-y);cx.stroke()}
 }
 const mask=cx.getImageData(0,0,w,h).data;
 c.width=c.height=0;
 return mask;
}
export function getBounds(edit,W,H){
 const brush=edit.shape==='brush';
 const pts=brush?(edit.points||[]):[edit.start,edit.end].filter(Boolean);if(!pts.length)return null;
 const r=brush?((edit.brush||20)/2+3):2;
 let left=Infinity,top=Infinity,right=-Infinity,bottom=-Infinity;
 for(const p of pts){
   left=Math.min(left,p.x);right=Math.max(right,p.x);
   top=Math.min(top,p.y);bottom=Math.max(bottom,p.y);
 }
 const x=clamp(Math.floor(left-r),0,W),y=clamp(Math.floor(top-r),0,H);
 const xx=clamp(Math.ceil(right+r),0,W),yy=clamp(Math.ceil(bottom+r),0,H);
 return xx>x&&yy>y?{x,y,w:xx-x,h:yy-y}:null;
}
const projectiveCache=new WeakMap();
function projectiveSourceCanvas(source,W,H,pair){
 const H0=pair.homography,zoom=pair.scale||1,midX=W/2,midY=H/2;
 const sx=midX*(1-zoom)+(pair.dx||0),sy=midY*(1-zoom)+(pair.dy||0);
 const h=[zoom*H0[0]+sx*H0[6],zoom*H0[1]+sx*H0[7],zoom*H0[2]+sx*H0[8],
  zoom*H0[3]+sy*H0[6],zoom*H0[4]+sy*H0[7],zoom*H0[5]+sy*H0[8],H0[6],H0[7],H0[8]];
 const key=W+'/'+H+'/'+h.map(n=>n.toFixed(8)).join('/');
 const old=projectiveCache.get(source);
 if(old?.key===key && old.canvas.width===W && old.canvas.height===H)return old.canvas;
 const inv=invertH(h);if(!inv)throw Error('透视配准矩阵不可逆');
 const from=nativeCanvas(source.width,source.height),fc=from.getContext('2d',{willReadFrequently:true});fc.drawImage(source,0,0);
 const pixels=fc.getImageData(0,0,source.width,source.height).data;
 from.width=from.height=0;
 const out=nativeCanvas(W,H),oc=out.getContext('2d',{willReadFrequently:true});
 // Reuse a strip of up to 4 MiB instead of allocating another full RGBA page.
 const rows=Math.min(H,Math.max(1,Math.floor(1048576/W)));
 const image=oc.createImageData(W,rows),data=image.data,sw=source.width,sh=source.height;
 // Incremental projective coordinates avoid 9 multiplications per output pixel.
 // Bilinear filtering is essential for gray screentones / fine manga contours.
 for(let start=0;start<H;start+=rows){
  if(start)data.fill(0);
  const end=Math.min(start+rows,H);
  for(let y=start;y<end;y++){
   let ax=inv[1]*y+inv[2],ay=inv[4]*y+inv[5],aw=inv[7]*y+inv[8];
   for(let x=0;x<W;x++,ax+=inv[0],ay+=inv[3],aw+=inv[6]){
    if(aw<=1e-10)continue;
    const fx=ax/aw,fy=ay/aw;
    if(fx<0||fy<0||fx>=sw-1||fy>=sh-1)continue;
    const xx=Math.floor(fx),yy=Math.floor(fy),rx=fx-xx,ry=fy-yy;
    const i=(yy*sw+xx)*4,j=((y-start)*W+x)*4;
    const a=(1-rx)*(1-ry),b=rx*(1-ry),c=(1-rx)*ry,d=rx*ry;
    for(let k=0;k<4;k++)data[j+k]=Math.round(pixels[i+k]*a+pixels[i+4+k]*b+pixels[i+sw*4+k]*c+pixels[i+sw*4+4+k]*d);
   }
  }
  oc.putImageData(image,0,start);
 }
 // One cached high-resolution warp per loaded bitmap; repeated brush strokes
 // do not reprocess the entire page unless registration settings change.
 projectiveCache.set(source,{key,canvas:out});return out;
}
export function warpedSource(source,targetWidth,targetHeight,pair){
  if(source&&Array.isArray(pair.homography)&&pair.homography.length===9&&pair.homography.every(Number.isFinite))return projectiveSourceCanvas(source,targetWidth,targetHeight,pair);
 const c=nativeCanvas(targetWidth,targetHeight);const ctx=c.getContext('2d',{willReadFrequently:true});
 if(source){
  if(Array.isArray(pair.affine)&&pair.affine.length===6&&pair.affine.every(Number.isFinite)){
   const [a,b,c,d,e,f]=pair.affine,zoom=pair.scale||1;
   const midX=targetWidth/2,midY=targetHeight/2;
   ctx.setTransform(a*zoom,b*zoom,c*zoom,d*zoom,midX+zoom*(e-midX)+(pair.dx||0),midY+zoom*(f-midY)+(pair.dy||0));
   ctx.drawImage(source,0,0);ctx.resetTransform();
  }else{
   // Compatibility with workspaces created before non-AI affine registration.
   const s=targetWidth/source.width*(pair.scale||1);
   ctx.drawImage(source,pair.dx||0,pair.dy||0,source.width*s,source.height*s);
  }
 }
 return c;
}
// Infer a flat bubble's paper from the actual stroke, then from progressively
// larger *local* neighborhoods. A fixed 30px halo is unsafe for small bubbles:
// it may include characters/panels and incorrectly block BOTH paint modes.
function sampleSafePaper(ctx,box,mask,pixelData,W,H){
  const direct=samplePaper(pixelData,mask);
  if(direct.safe)return direct;
  let best=direct;
  for(const pad of [6,12,18,26]){
    const x=Math.max(0,box.x-pad),y=Math.max(0,box.y-pad);
    const x2=Math.min(W,box.x+box.w+pad),y2=Math.min(H,box.y+box.h+pad);
    const w=x2-x,h=y2-y;
    if(w<2||h<2)continue;
    const surrounding=ctx.getImageData(x,y,w,h);
    // samplePaper already rejects transparent pixels at the same alpha cutoff.
    const profile=samplePaper(surrounding.data,surrounding.data);
    // Trust the closest coherent flat-color neighborhood, not an arbitrary
    // distant all-page bright region. Deliberately never force art to white.
    if(profile.safe)return {...profile,sampledRadius:pad};
    if(profile.coverage>best.coverage&&profile.luminance>=125)best=profile;
  }
  return {...best,safe:false,reason:'此处不是可确认的纯色气泡：请缩小画笔或用克隆修复'};
}
export function compose(target,source,pair,settings={}){
 if(!target)throw Error('缺少 TARGET');
 const W=target.width,H=target.height;const canvas=nativeCanvas(W,H);const ctx=canvas.getContext('2d',{willReadFrequently:true});ctx.drawImage(target,0,0);
 if(!pair.edits?.length)return canvas;
 // Until the first write, ctx itself is the immutable target.
 let base=null,baseCtx=ctx,srcC=null,srcCtx=null;
 let written=false;
 try{
  for(const edit of pair.edits){
    const masked=edit.kind==='reviewed'||edit.kind==='auto';
    if(edit.kind==='auto'&&edit.alignment!==alignmentKey(pair))throw Error('自动候选的配准已变化，请撤销候选后重新处理。');
    const box=masked?edit.box:getBounds(edit,W,H);if(!box)continue;
    if(masked&&(box.x<0||box.y<0||box.w<1||box.h<1||box.x+box.w>W||box.y+box.h>H||box.w*box.h>4_000_000))throw Error('人工掩码区域越界');
    const mask=masked?null:brushOrSelectionMask(edit,box.x,box.y,box.w,box.h);
    const current=ctx.getImageData(box.x,box.y,box.w,box.h),dst=current.data;
    const transfer=edit.kind==='transfer'||masked;
    if(written&&!base&&edit.kind!=='erase'){
      base=nativeCanvas(W,H);baseCtx=base.getContext('2d',{willReadFrequently:true});
      baseCtx.drawImage(target,0,0);
    }
    if(transfer&&!srcCtx){
      srcC=warpedSource(source,W,H,pair);
      srcCtx=srcC.getContext('2d',{willReadFrequently:true});
    }
    const original=transfer||edit.kind==='restore'?baseCtx.getImageData(box.x,box.y,box.w,box.h).data:null;
    const src=transfer?srcCtx.getImageData(box.x,box.y,box.w,box.h).data:null;
    written=true;
    if(masked){
      const result=applyReviewedTransfer(dst,original,src,edit,box.w,box.h);
      settings.onStrokeResult?.(edit,result);ctx.putImageData(current,box.x,box.y);continue;
    }
    const threshold=edit.threshold??settings.threshold??185;
    const paper=edit.paper??settings.paper??255;
    const offset=edit.cloneOffset||{x:0,y:0};
    // Read only the translated footprint, including clamped edge samples.
    let clone,x0,y0;
    if(edit.kind==='clone'){
      x0=clamp(Math.round(box.x+offset.x),0,W-1);
      y0=clamp(Math.round(box.y+offset.y),0,H-1);
      const x1=clamp(Math.round(box.x+box.w-1+offset.x),0,W-1);
      const y1=clamp(Math.round(box.y+box.h-1+offset.y),0,H-1);
      clone=baseCtx.getImageData(x0,y0,x1-x0+1,y1-y0+1);
    }
    if(edit.kind==='transfer'){
      const targetProfile=edit.mode==='texture'?null:sampleSafePaper(baseCtx,box,mask,original,W,H);
      const sourceProfile=edit.mode==='texture'?null:(src?sampleSafePaper(srcCtx,box,mask,src,W,H):{safe:false,reason:'缺少中文源图'});
      let result;
      if(edit.mode==='texture'){
        result=src?applyRegisteredTexturePatch(dst,original,src,mask,box.w,box.h,'texture'):{applied:false,reason:'缺少中文 SOURCE'};
      }else if(!targetProfile.safe || !sourceProfile.safe){
        // Structured background / screen-tones: never paint it white. Use the
        // aligned SOURCE image only under the user's explicit brush path.
        result=src?applyRegisteredTexturePatch(dst,original,src,mask,box.w,box.h,edit.mode||'hole'):{applied:false,reason:'缺少中文 SOURCE'};
      }else{
        result=applyProtectedInk(dst,original,src||new Uint8ClampedArray(dst.length),mask,targetProfile,sourceProfile,edit.mode||'hole',threshold);
      }
      if(!result.applied){
        if(settings.rejectUnsafe)throw Error('背景保护已阻止不安全的文字替换：'+result.reason);
        settings.onGuard?.(result.reason,edit);
      }
      settings.onStrokeResult?.(edit,result);
      // No paint on uncertain backgrounds; no destructive fallback.
    }else for(let y=0;y<box.h;y++)for(let x=0;x<box.w;x++){
      const i=(y*box.w+x)*4;if(mask[i+3]<128)continue;
      if(edit.kind==='erase'){dst[i]=paper;dst[i+1]=paper;dst[i+2]=paper}
      else if(edit.kind==='restore'){dst[i]=original[i];dst[i+1]=original[i+1];dst[i+2]=original[i+2]}
      else if(edit.kind==='clone'){
        const sx=clamp(Math.round(box.x+x+offset.x),0,W-1),sy=clamp(Math.round(box.y+y+offset.y),0,H-1),j=((sy-y0)*clone.width+sx-x0)*4;
        dst[i]=clone.data[j];dst[i+1]=clone.data[j+1];dst[i+2]=clone.data[j+2];
      }
      dst[i+3]=255;
    }
    ctx.putImageData(current,box.x,box.y);
  }
  return canvas;
 }finally{
   if(base)base.width=base.height=0;
   if(srcC&&projectiveCache.get(source)?.canvas!==srcC)srcC.width=srcC.height=0;
 }
}
export function alignmentScore(source,target,dx=0,dy=0){
 const w=95,h=Math.round(95*target.height/target.width),a=nativeCanvas(w,h),b=nativeCanvas(w,h);
 const ac=a.getContext('2d',{willReadFrequently:true}),bc=b.getContext('2d',{willReadFrequently:true});
 const sx=w/target.width,sy=h/target.height;
 ac.filter='blur(2px)';ac.drawImage(target,0,0,w,h);bc.filter='blur(2px)';bc.drawImage(source,dx*sx,dy*sy,w,source.height*(w/source.width));
 const p=ac.getImageData(0,0,w,h).data,q=bc.getImageData(0,0,w,h).data;
 let n=0,sum=0;
 for(let y=6;y<h-6;y+=2)for(let x=6;x<w-6;x+=2){const i=(y*w+x)*4;if(q[i+3]<250)continue;const u=(p[i]+p[i+1]+p[i+2])/3,v=(q[i]+q[i+1]+q[i+2])/3;sum+=Math.min(1,Math.abs(u-v)/180);n++}
 return n?sum/n:1;
}
export function estimateTranslation(source,target,priorX=0,priorY=0){
 if(!source||!target)return {dx:0,dy:0,score:1};const step=Math.max(2,Math.round(target.width/60));let best={dx:priorX,dy:priorY,score:alignmentScore(source,target,priorX,priorY)};
 const span=Math.max(2,Math.round(target.width*.045/step));
 for(let y=-span;y<=span;y++)for(let x=-span;x<=span;x++){
   const dx=priorX+x*step,dy=priorY+y*step,score=alignmentScore(source,target,dx,dy);
   if(score<best.score)best={dx,dy,score};
 }
 const local=Math.max(1,Math.round(step/3)),cx=best.dx,cy=best.dy;for(let y=-3;y<=3;y++)for(let x=-3;x<=3;x++){
   const dx=cx+x*local,dy=cy+y*local,score=alignmentScore(source,target,dx,dy);
   if(score<best.score)best={dx,dy,score};
 }
 return best;
}
export async function structureFingerprint(item){const b=await bitmap(item);const c=nativeCanvas(28,40),cx=c.getContext('2d',{willReadFrequently:true});cx.filter='blur(2px)';cx.drawImage(b,0,0,28,40);const d=cx.getImageData(0,0,28,40).data;const out=new Float32Array(28*40);for(let i=0;i<out.length;i++)out[i]=(d[i*4]*.299+d[i*4+1]*.587+d[i*4+2]*.114)/255;return out}
export function fingerprintDistance(a,b){let s=0,n=0;for(let y=2;y<38;y++)for(let x=2;x<26;x++){const i=y*28+x;s+=Math.abs(a[i]-b[i]);n++}return s/n}
export async function smartPairs(sources,targets,pairs,onProgress){
 // When CN and JP_color archives already use the same numeric filenames,
 // pairing by visual thumbnail can silently scramble pages due to recoloring.
 // Exact unique basename matches always take precedence over visual similarity.
 const base=s=>String(s||'').split(/[\\/]/).pop().toLowerCase().trim();
 const srcNames=new Map(),tgtNames=new Map();
 sources.forEach((s,i)=>{const n=base(s.name);if(!srcNames.has(n))srcNames.set(n,[]);srcNames.get(n).push(i)});
 targets.forEach((t,i)=>{const n=base(t.name);if(!tgtNames.has(n))tgtNames.set(n,[]);tgtNames.get(n).push(i)});
 const used=new Set(),out=pairs.map(p=>({...p}));
 let exactCount=0;
 for(let i=0;i<targets.length;i++){
   const n=base(targets[i].name),a=srcNames.get(n),b=tgtNames.get(n);
   if(a?.length===1 && b?.length===1){out[i].src=a[0];out[i].score=0;used.add(a[0]);exactCount++}
   else{out[i].src=null;out[i].score=null}
 }
 if(exactCount===targets.length){onProgress?.(`文件名精确配对 ${exactCount}/${targets.length}，不重新进行视觉重排`);return out}
 // For truly unmatched names use a weak visual hint only, NOT a forced reassignment.
 // A wrong SOURCE page can irreversibly contaminate downstream replacement.
 const srcF=[],tgtF=[];
 for(let i=0;i<sources.length;i++){
   if(used.has(i)){srcF.push(null);continue}
   srcF.push(await structureFingerprint(sources[i]));onProgress?.(`提取未匹配 SOURCE 特征 ${i+1}/${sources.length}`);
 }
 for(let i=0;i<targets.length;i++){
   if(out[i].src!==null){tgtF.push(null);continue}
   tgtF.push(await structureFingerprint(targets[i]));onProgress?.(`提取未匹配 TARGET 特征 ${i+1}/${targets.length}`);
 }
 for(let i=0;i<out.length;i++){
   if(out[i].src!==null)continue;
   const candidates=[];
   for(let j=Math.max(0,i-5);j<Math.min(sources.length,i+6);j++){
     if(used.has(j)||!srcF[j])continue;
     candidates.push({src:j,score:fingerprintDistance(srcF[j],tgtF[i])+Math.abs(i-j)*.004});
   }
   candidates.sort((a,b)=>a.score-b.score);
   const best=candidates[0],next=candidates[1];
   // Only accept an unmatched thumbnail if both absolute score and margin
   // are unusually compelling. Uncertain pages remain unpaired for review.
   if(best && best.score<.10 && (!next||next.score-best.score>.035)){
     out[i].src=best.src;out[i].score=best.score;used.add(best.src);
   }
 }
 onProgress?.(`精确同名匹配 ${exactCount}，其余仅接受高置信候选；不确定页面留待人工检查`);
 return out;
}
export async function canvasBlob(canvas,type='image/png',quality=1){return new Promise((resolve,reject)=>canvas.toBlob(b=>b?resolve(b):reject(Error('无法编码图像')),type,quality))}
export function download(blob,name){const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),20_000)}
