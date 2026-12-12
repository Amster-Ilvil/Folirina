// CTD rectangles can include a frame or illustration. Derive a tighter
// common window from independently segmented dark seeds in both layers.
// Never shrink through ink: the new perimeter must pass the same paper tests.
function tighten(box,W,s,t,a,b) {
  const {x,y,w,h}=box;
  let l=w,r=-1,top=h,bottom=-1;
  for(let j=0;j<h;j++)for(let i=0;i<w;i++){
    const p=(j*w+i)*4,q=(y+j)*W+x+i;
    if((s[q]&&a[p]<185)||(t[q]&&b[p]<185)){
      l=Math.min(l,i);r=Math.max(r,i);top=Math.min(top,j);bottom=Math.max(bottom,j);
    }
  }
  if(r<0||bottom<0)return box;
  // Trim only when an intact two-pixel paper moat surrounds BOTH text
  // layers. Keep the widest clean window; never cut through an outline.
  function clean(p){
    for(const data of [a,b]){
      const k=p*4;
      if(data[k+3]!==255||Math.min(data[k],data[k+1],data[k+2])<235)return false;
    }
    return true;
  }
  for(let pad=9;pad>=4;pad--){
    if(l<pad||top<pad||r>=w-pad||bottom>=h-pad)continue;
    let clear=true;
    const x0=l-pad,x1=r+pad,y0=top-pad,y1=bottom+pad;
    for(let d=0;d<2&&clear;d++){
      for(let i=x0;i<=x1&&clear;i++)clear=clean((y0+d)*w+i)&&clean((y1-d)*w+i);
      for(let j=y0;j<=y1&&clear;j++)clear=clean(j*w+x0+d)&&clean(j*w+x1-d);
    }
    if(clear)return {...box,x:x+x0,y:y+y0,w:x1-x0+1,h:y1-y0+1};
  }
  return box;
}

// CTD is a proposal, not permission to overwrite rectangular text boxes.
// Work only on isolated, flat, white ink islands in BOTH registered images.
import {encodeBitMask,applyReviewedTransfer} from './reviewed_masks.js';

export const alignmentKey = p => JSON.stringify([p.src,p.tgt,p.affine,p.homography??null,p.dx||0,p.dy||0,p.scale||1]);

function checkedRegions(result,W,H) {
  if(result?.width!==W || result.height!==H || !(result.mask instanceof Uint8Array) ||
     result.mask.length!==W*H || !Array.isArray(result.regions) || result.regions.length>1500)
    throw Error('Invalid CTD output');
  return result.regions.filter(({x,y,w,h,score,label})=>
    [x,y,w,h,score].every(Number.isFinite) && label==='text' && score>=0.22 &&
    x>=0 && y>=0 && w>=3 && h>=3 && x+w<=W+1 && y+h<=H+1);
}

function touches(a,b,pad=0){
  return a.x < b.x+b.w+pad && b.x < a.x+a.w+pad &&
         a.y < b.y+b.h+pad && b.y < a.y+a.h+pad;
}

// Merge overlapping neighbouring detections, including split text columns.
// The only writable pixels are still determined independently by each mask.
function groups(source,target) {
  const pending=[...source.map(r=>({...r,src:true})),...target.map(r=>({...r,src:false}))];
  const result=[];
  while(pending.length){
    const items=[pending.pop()];
    for(const item of items){
      for(let j=pending.length-1;j>=0;j--)if(touches(item,pending[j],3))items.push(pending.splice(j,1)[0]);
    }
    if(items.every(r=>r.segmentationOnly))continue;
    if(!items.some(r=>r.src)||!items.some(r=>!r.src))continue;
    const x=Math.floor(Math.min(...items.map(r=>r.x)))-4,y=Math.floor(Math.min(...items.map(r=>r.y)))-4;
    const w=Math.ceil(Math.max(...items.map(r=>r.x+r.w)))+4-x,h=Math.ceil(Math.max(...items.map(r=>r.y+r.h)))+4-y;
    result.push({x,y,w,h,supplement:items.some(r=>r.segmentationOnly)});
  }
  return result;
}

// Low-confidence boxes never authorize an edit by themselves. If CTD misses
// a box on one side, require independent dense CTD segmentation on that side.
// Group occupied 8px cells without recursion or flooding unlabelled paper.
function supplements(result,boxes,W,H){
  const m=result.rawMask;
  if(!(m instanceof Uint8Array)||m.length!==W*H)return [];
  const cols=Math.ceil(W/8),rows=Math.ceil(H/8),grid=new Uint8Array(cols*rows);
  for(let y=0;y<H;y++)for(let x=0;x<W;x++)if(m[y*W+x])grid[(y>>3)*cols+(x>>3)]++;
  const resultBoxes=[];
  for(let k=0;k<grid.length;k++){
    if(grid[k]<3)continue;
    const queue=[k];grid[k]=0;
    let l=cols,r=0,t=rows,b=0;
    for(const id of queue){
      const x=id%cols,y=Math.floor(id/cols);
      l=Math.min(l,x);r=Math.max(r,x);t=Math.min(t,y);b=Math.max(b,y);
      for(let j=Math.max(0,y-1);j<=Math.min(rows-1,y+1);j++)
        for(let i=Math.max(0,x-1);i<=Math.min(cols-1,x+1);i++){
          const q=j*cols+i;
          if(grid[q]>=3){grid[q]=0;queue.push(q)}
        }
    }
    if(queue.length<5)continue;
    const rect={x:l*8,y:t*8,w:(r-l+1)*8,h:(b-t+1)*8,segmentationOnly:true};
    if(!boxes.some(o=>touches(o,rect)))resultBoxes.push(rect);
    if(resultBoxes.length>=300)break;
  }
  return resultBoxes;
}

function ink(data,mask,box,W,reject){
  const {x,y,w,h}=box;
  const bits=new Uint8Array(w*h);
  let flecks=0, black=0, count=0, paper=0, total=0;
  for(let j=0;j<h;j++)for(let i=0;i<w;i++){
    const p=j*w+i,k=4*p,q=(y+j)*W+x+i;
    const gray=Math.min(data[k],data[k+1],data[k+2]);
    if(data[k+3]!==255||Math.max(data[k],data[k+1],data[k+2])-gray>15)return reject('alpha_or_color');
    // A dark edge may be a clipped glyph or an outline. Never clip it off.
    const border=i<2||j<2||i>=w-2||j>=h-2;
    // JPEG ringing appears as lone gray flecks. Never include a fleck
    // in the write set; a neighboring dark stroke or continuous gray
    // run still fails the ordinary border/ink guards.
    if(!border && gray>=185 && gray<211 && mask[q]<128){
      let isolated=true;
      for(let dy=-1;dy<=1;dy++)for(let dx=-1;dx<=1;dx++){
        if(!dx&&!dy||i+dx<0||j+dy<0||i+dx>=w||j+dy>=h)continue;
        const idx=4*(p+dy*w+dx);
        if(Math.min(data[idx],data[idx+1],data[idx+2])<211)isolated=false;
      }
      if(isolated){
        if(++flecks>Math.ceil(w*h/1500))return reject('texture');
        continue;
      }
    }
    if(border && gray<235)return reject('dark_edge');
    if(gray>=240){paper+=gray;total++;continue}
    // One pixel tolerance inside the detected glyph fringe for antialiasing.
    let support=mask[q]>=128;
    if(!support&&!border){
      for(let dy=-1;dy<=1;dy++)for(let dx=-1;dx<=1;dx++)
        if(mask[q+dy*W+dx]>=128)support=true;
    }
    // The low-resolution segmentation may stop one pixel short of a
    // tapered glyph. Recover only a lighter fringe directly touching a
    // darker supported core, never extend recursively or into solid ink.
    if(!support&&!border&&gray>=145){

      for(let dy=-1;dy<=1;dy++)for(let dx=-1;dx<=1;dx++){
        if(!dx&&!dy)continue;
        const neighbor=4*(p+dy*w+dx);
        const value=Math.min(data[neighbor],data[neighbor+1],data[neighbor+2]);

        if(value<145){
          const seed=q+dy*W+dx;
          for(let v=-1;v<=1;v++)for(let u=-1;u<=1;u++)
            if(mask[seed+v*W+u]>=128)support=true;
        }
      }
    }
    if(!support){
      if(gray<211)return reject('unsupported_ink');
      continue;
    }
    if(border)continue;
    bits[p]=1;count++;
    if(gray<145)black++;
  }
  if(total<0.58*w*h || paper/total<246)return reject('paper');
  if(black<8 || count>0.4*w*h)return reject('ink_density');
  return {bits,black,paper:paper/total};
}

export function candidateMasks(source,target,sourceResult,targetResult,key,signal){
  const W=target.width,H=target.height;
  if(source.width!==W||source.height!==H)throw Error('Unaligned canvas');
  const s=checkedRegions(sourceResult,W,H),t=checkedRegions(targetResult,W,H);
  s.push(...supplements(sourceResult,s,W,H));t.push(...supplements(targetResult,t,W,H));
  const edits=[], diagnostics={sourceBoxes:sourceResult.regions.length,targetBoxes:targetResult.regions.length,groups:0,rejected:{}};
  const reject=reason=>{diagnostics.rejected[reason]=(diagnostics.rejected[reason]||0)+1;return null};
  let pixels=0;
  if(!s.length||!t.length)return {edits,pixels,diagnostics,reason:'no_text'};
  const sc=source.getContext('2d',{willReadFrequently:true}),tc=target.getContext('2d',{willReadFrequently:true});
  let budget=2*W*H;
  for(let box of groups(s,t)){
    signal?.throwIfAborted();diagnostics.groups++;
    let {x,y,w,h}=box,n=w*h;
    if(x<0||y<0||x+w>W||y+h>H||n>Math.min(1000000,0.22*W*H)||
       n>budget||edits.some(e=>touches(e.box,box))){reject('bounds');continue;}
    budget-=n;
    let a=sc.getImageData(x,y,w,h).data,b=tc.getImageData(x,y,w,h).data;
    const inner=tighten(box,W,sourceResult.rawMask??sourceResult.mask,targetResult.rawMask??targetResult.mask,a,b);
    if(inner!==box){
      box=inner;
      ({x,y,w,h}=box);n=w*h;
      a=sc.getImageData(x,y,w,h).data;b=tc.getImageData(x,y,w,h).data;
    }
    const sa=ink(a,sourceResult.rawMask??sourceResult.mask,box,W,why=>reject('source_'+why));
    if(!sa)continue;
    const tb=ink(b,targetResult.rawMask??targetResult.mask,box,W,why=>reject('target_'+why));
    if(!tb)continue;
    if(Math.abs(sa.paper-tb.paper)>5){reject('paper_mismatch');continue;}
    // Reject near-identical text (compression noise) and one-sided erases.
    let added=0,removed=0;
    for(let p=0;p<n;p++){
      const j=p*4;
      if(sa.bits[p]&&a[j]<145&&b[j]>215)added++;
      if(tb.bits[p]&&b[j]<145&&a[j]>215)removed++;
    }
    if(added<Math.max(5,sa.black*.06)||removed<Math.max(5,tb.black*.06)){reject('weak_difference');continue;}
    const edit={kind:'auto',shape:'brush',box:{x,y,w,h},evidence:box.supplement?'ctd-box-seg':'ctd-paired',repairMode:'source',alignment:key,
      sourceBits:encodeBitMask(sa.bits),targetBits:encodeBitMask(tb.bits)};
    const result=applyReviewedTransfer(b.slice(),b,a,edit,w,h);
    if(result.changed&&result.written&&!result.noDonor){
      edits.push(edit);pixels+=result.changed;
    }
  }
  return {edits,pixels,diagnostics,reason:edits.length?'changed':'unsafe'};
}

export async function detectPair(source,target,key,signal,onProgress){
  const {detector}=await import('./model_runtime.js');
  signal?.throwIfAborted();
  const a=await detector.detect(source,{signal,onProgress,threshold:.22});
  signal?.throwIfAborted();
  const b=await detector.detect(target,{signal,onProgress,threshold:.22});
  signal?.throwIfAborted();
  return candidateMasks(source,target,a,b,key,signal);
}
