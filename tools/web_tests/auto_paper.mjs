// Local, deterministic: run with node tools/web_tests/auto_paper.mjs
import assert from 'node:assert/strict';
import {candidateMasks} from '../../docs/auto_replace.js';
import {decodeBitMask,applyReviewedTransfer} from '../../docs/reviewed_masks.js';

function layer(left) {
  const width=160,height=160,mask=new Uint8Array(width*height);
  const data=new Uint8ClampedArray(width*height*4).fill(255);
  function dot(x,y,value,label=false) {
    const p=y*width+x;
    data.fill(value,4*p,4*p+3);
    mask[p]=label?255:0;
  }
  for(let y=62;y<85;y++)for(let x=left;x<left+4;x++)dot(x,y,0,true);
  const getImageData=(x,y,w,h)=>{
    const pixels=new Uint8ClampedArray(w*h*4);
    for(let j=0;j<h;j++){
      const k=((y+j)*width+x)*4;
      pixels.set(data.subarray(k,k+w*4),j*w*4);
    }
    return {data:pixels};
  };
  return {dot,getImageData,canvas:{width,height,getContext:()=>({getImageData})},
    result:{width,height,mask,regions:[{x:46,y:50,w:54,h:48,label:'text',score:.9}]}};
}
const run=(s,t)=>candidateMasks(s.canvas,t.canvas,s.result,t.result,'key');
const s=layer(60),t=layer(80);
// Panel frame crosses the padded CTD box but is well outside the text.
for(let y=38;y<=112;y++)t.dot(47,y,0);
s.dot(64,70,0);s.dot(65,70,155); // supported stroke and its anti-aliased tip
t.dot(72,70,201); // isolated JPEG fleck outside both text masks
const {edits,pixels}=run(s,t);
assert.equal(edits.length,1);
assert.equal(pixels,186);
const e=edits[0],{x,y,w,h}=e.box;
assert(x>47);
const i=(u,v)=>(v-y)*w+u-x;
assert.equal(decodeBitMask(e.sourceBits,w*h)[i(65,70)],1);
assert.equal(decodeBitMask(e.targetBits,w*h)[i(72,70)],0);
const a=s.getImageData(x,y,w,h).data,b=t.getImageData(x,y,w,h).data;
const rendered=b.slice();applyReviewedTransfer(rendered,b,a,e,w,h);
assert.equal(rendered[i(65,70)*4],155);
assert.equal(rendered[i(72,70)*4],201);
t.dot(73,70,201); // not an isolated grain anymore
assert.equal(run(s,t).pixels,0);
t.dot(73,70,255);t.dot(75,75,197);t.dot(73,80,203);
assert.equal(run(s,t).pixels,0); // grain budget exceeded
const extra=layer(60);extra.dot(64,70,0);extra.dot(65,70,0);
assert.equal(run(extra,layer(80)).pixels,0); // unsupported black beyond one pixel
const crossing=layer(60);
for(let x=38;x<60;x++)crossing.dot(x,67,0);
assert.equal(run(crossing,layer(80)).pixels,0); // no safe paper perimeter
console.log('automatic paper perimeter + local stroke guards: PASS');
