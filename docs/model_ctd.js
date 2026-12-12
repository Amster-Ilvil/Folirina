// comic-text-detector.onnx: top-left letterbox (114), RGB/255 NCHW.
// No OCR or bubble labels. Only text proposals with associated segmentation.
const N=1024;
export function inputPixels(rgba) {
  if (rgba.length!==N*N*4) throw Error('CTD input dimensions');
  const a=new Float32Array(N*N*3);
  for(let i=0;i<N*N;i++) for(let c=0;c<3;c++) a[c*N*N+i]=rgba[4*i+c]/255;
  return a;
}
function overlap(a,b) {
  const x=Math.max(0,Math.min(a.x+a.w,b.x+b.w)-Math.max(a.x,b.x));
  const y=Math.max(0,Math.min(a.y+a.h,b.y+b.h)-Math.max(a.y,b.y));
  return x*y/(a.w*a.h+b.w*b.h-x*y);
}
export function decodeCTD(blk,seg,width,height,threshold=.32) {
  if(!Number.isFinite(threshold)||threshold<.05||threshold>1) throw Error('CTD threshold');
  if(blk.dims.at(-1)!==7||seg.data.length!==N*N) throw Error('CTD output dimensions');
  const scale=N/Math.max(width,height),sx=Math.max(1,Math.round(width*scale))/width,
    sy=Math.max(1,Math.round(height*scale))/height;
  const b=blk.data, boxes=[];
  for(let i=0;i<b.length;i+=7){
    const score=b[i+4]*Math.max(b[i+5],b[i+6]);
    if(!(score>=threshold&&score<=1)) continue;
    const x=Math.max(0,Math.floor((b[i]-b[i+2]/2)/sx)),
      y=Math.max(0,Math.floor((b[i+1]-b[i+3]/2)/sy)),
      w=Math.min(width,Math.ceil((b[i]+b[i+2]/2)/sx))-x,
      h=Math.min(height,Math.ceil((b[i+1]+b[i+3]/2)/sy))-y;
    if(w>=7&&h>=7) boxes.push({x,y,w,h,score,label:'text'});
  }
  const regions=[];
  for(const rect of boxes.sort((a,b)=>b.score-a.score)){
    if(!regions.some(prev=>overlap(prev,rect)>.45)) regions.push(rect);
    if(regions.length>=400) break;
  }
  const mask=new Uint8Array(width*height),rawMask=new Uint8Array(width*height),m=seg.data;
  // Expose raw evidence separately for cross-page validation, never as a write permission.
  for(let y=0;y<height;y++){
    const j=Math.floor((y+.5)*sy)*N;
    for(let x=0;x<width;x++) if(m[j+Math.floor((x+.5)*sx)]>.30)rawMask[y*width+x]=255;
  }
  for(const r of regions){
    const pad=Math.min(9,Math.max(3,Math.round(Math.min(r.w,r.h)*.12)));
    const right=Math.min(width,r.x+r.w+pad), bottom=Math.min(height,r.y+r.h+pad);
    r.x=Math.max(0,r.x-pad);r.y=Math.max(0,r.y-pad);r.w=right-r.x;r.h=bottom-r.y;
    let pixels=0;
    for(let y=r.y;y<bottom;y++){
      for(let x=r.x;x<right;x++){
        if(rawMask[y*width+x]){mask[y*width+x]=255;pixels++}
      }
    }
    r.pixels=pixels;
  }
  return {width,height,regions:regions.filter(r=>r.pixels>0),mask,rawMask};
}
