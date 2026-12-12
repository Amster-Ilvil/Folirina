import {MODELS,check,store,key,runtime,install} from './model_store.js';
export {MODELS};
let worker,active,loaded=false,installing=false;
function release(){
  worker?.terminate();worker=null;loaded=false;
  active?.(new DOMException('CTD stopped','AbortError'));
}
async function status(id){
  const m=check(id),c=await store();
  const matches=await Promise.all([...runtime,m].map(async a=>
    (await c.match(key(a)))?.headers.get('X-Validated-SHA256')===a.sha256));
  return {cached:matches.every(Boolean),loaded};
}
async function save(id,file,opts){
  if(active||installing)throw Error('CTD busy');
  installing=true;
  try{release();return await install(id,file,opts)}
  finally{installing=false}
}
async function clear(id){
  const m=check(id);
  if(installing)throw Error('CTD busy');
  release();
  const c=await store();
  await Promise.all([...runtime,m].map(a=>c.delete(key(a))));
}
async function detect(canvas,{signal,onProgress,threshold}={}){
  signal?.throwIfAborted();
  if(active||installing)throw Error('CTD busy');
  const {width,height}=canvas;
  if(!(width>0&&height>0&&width*height<=32*1024*1024))throw Error('Invalid or oversized page');
  const tmp=document.createElement('canvas');tmp.width=tmp.height=1024;
  const ctx=tmp.getContext('2d',{willReadFrequently:true});
  const scale=1024/Math.max(width,height);
  ctx.fillStyle='#727272';ctx.fillRect(0,0,1024,1024);
  ctx.imageSmoothingQuality='high';
  ctx.drawImage(canvas,0,0,Math.max(1,Math.round(width*scale)),Math.max(1,Math.round(height*scale)));
  const rgba=ctx.getImageData(0,0,1024,1024).data;tmp.width=tmp.height=1;
  worker??=new Worker(new URL('./model_worker.js',import.meta.url),{type:'module'});
  const w=worker;
  return new Promise((resolve,reject)=>{
    const timer=setTimeout(()=>finish(Error('CTD timeout')),180000);
    function finish(error,result){
      if(active!==finish)return;
      clearTimeout(timer);signal?.removeEventListener('abort',release);active=null;
      w.onmessage=w.onerror=w.onmessageerror=null;
      if(error){release();reject(error)}else{loaded=true;resolve(result)}
    }
    active=finish;
    signal?.addEventListener('abort',release,{once:true});
    w.onerror=w.onmessageerror=e=>finish(Error(e.message||'CTD worker failed'));
    w.onmessage=({data})=>{
      if(data.phase){try{onProgress?.(data)}catch(e){finish(e)}}
      else if(data.error)finish(Error(data.error));
      else finish(null,data.result);
    };
    try{w.postMessage({rgba,width,height,threshold},[rgba.buffer])}catch(e){finish(e)}
  });
}
export const detector={status,download:(id,opts)=>save(id,null,opts),
  importFile:(id,file,opts)=>file?save(id,file,opts):Promise.reject(Error('Select a model file')),
  detect,release,clear};
