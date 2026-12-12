// Run with Node 22+; no dependencies, models, downloads or page data.
import assert from 'node:assert/strict';
import {candidateMasks,alignmentKey} from '../../docs/auto_replace.js';
import {decodeBitMask} from '../../docs/reviewed_masks.js';
function fixture(x,base=255) {
  const width=120,height=120,mask=new Uint8Array(width*height);
  const data=new Uint8ClampedArray(width*height*4).fill(base);
  for(let i=3;i<data.length;i+=4)data[i]=255;
  for(let j=45;j<65;j++)for(let i=x;i<x+5;i++){
    const p=j*width+i;mask[p]=255;data.fill(0,p*4,p*4+3);
  }
  const canvas={width,height,getContext:()=>({getImageData:(x,y,w,h)=>{
    const crop=new Uint8ClampedArray(w*h*4);
    for(let j=0;j<h;j++)crop.set(data.subarray(((j+y)*width+x)*4,((j+y)*width+x+w)*4),j*w*4);
    return {data:crop};
  }})};
  return {canvas,result:{width,height,mask,regions:[{x:42,y:43,w:25,h:26,label:'text',score:.99}]},data};
}
const s=fixture(45),t=fixture(59);
const run=(a,b,signal)=>candidateMasks(a.canvas,b.canvas,a.result,b.result,'pair',signal);
const r=run(s,t);
assert.equal(r.pixels,200);assert.equal(r.edits.length,1);
const e=r.edits[0];assert.equal(e.kind,'auto');
assert.equal(decodeBitMask(e.sourceBits,e.box.w*e.box.h).reduce((a,b)=>a+b),100);
assert.equal(run(s,s).pixels,0);
assert.equal(run(s,fixture(59,182)).pixels,0);
assert.equal(run(fixture(45,226),t).pixels,0);
assert.throws(()=>run(s,t,AbortSignal.abort()),{name:'AbortError'});
const before=alignmentKey({src:0,tgt:1});assert.notEqual(before,alignmentKey({src:0,tgt:1,dx:1}));
t.data[(60*120+51)*4]=0; // unlabelled art
assert.equal(run(s,t).pixels,0);
s.result.regions=[];assert.equal(run(s,t).reason,'no_text');
// An unpaired box alone must not erase text; independent, overlapping CTD
// segmentation on both pages is required. No pure geometry fallback.
const cn=fixture(45), jp=fixture(59);
jp.result.regions=[];
assert.equal(run(cn,jp).pixels,0);
jp.result.rawMask=jp.result.mask.slice();
for(let y=44;y<67;y++)jp.result.rawMask.fill(255,y*120+51,y*120+68);
assert.equal(run(cn,jp).edits[0].evidence,'ctd-box-seg');
cn.result.regions=[];
cn.result.rawMask=cn.result.mask.slice();
assert.equal(run(cn,jp).pixels,0);
console.log('automatic candidate masks: PASS');
