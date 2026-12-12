// Hashes pinned to Manga-Web's CTD manifest and npm onnxruntime-web@1.31.1.
export const MODELS=Object.freeze({ctd:Object.freeze({
  name:'CTD',url:'https://huggingface.co/mayocream/comic-text-detector-onnx/resolve/main/comic-text-detector.onnx',
  bytes:94669756,sha256:'1a86ace74961413cbd650002e7bb4dcec4980ffa21b2f19b86933372071d718f'
})});
export const runtime=[
  {path:'ort.wasm.bundle.min.mjs',bytes:77024,sha256:'51bd7168175767324ab0acfcfc4ca94a096a3826e3ebac9ccc4f195eb865f8dd'},
  {path:'ort-wasm-simd-threaded.wasm',asset:'ort-wasm-simd-threaded.wasm.gz',bytes:14848852,sha256:'4b884c203b0fa48d057be3332c65513ff85aa3c5bddd6946acc0fab7ecda001d'}
];
export const store=()=>caches.open('folirina-models-v1');
export const key=m=>new URL(m.path?'./vendor/ort-1.31.1/'+m.path:'./model-cache/'+m.sha256,import.meta.url).href;
export function check(id){
  if(id!=='ctd') throw Error('Unknown model');
  if(!globalThis.caches||!globalThis.crypto?.subtle) throw Error('HTTPS / localhost + Cache Storage required');
  return MODELS[id];
}
export async function verified(res,m,{signal,onProgress}={}){
  if(!res?.ok||!res.body) throw Error('Model file unavailable: '+(res?.status||'not installed'));
  const reader=res.body.getReader(),buf=new Uint8Array(m.bytes);
  let n=0;
  try{
    while(true){
      signal?.throwIfAborted();
      const {done,value}=await reader.read();
      if(done) break;
      if(n+value.length>m.bytes) throw Error('Unexpected file size');
      buf.set(value,n);n+=value.length;
      onProgress?.({phase:'download',loaded:n,total:m.bytes});
    }
    if(n!==m.bytes) throw Error('Truncated file: '+n+'/'+m.bytes);
  }finally{await reader.cancel().catch(()=>{});}
  onProgress?.({phase:'verify',loaded:n,total:n});
  const hash=new Uint8Array(await crypto.subtle.digest('SHA-256',buf));
  if(Array.from(hash,b=>b.toString(16).padStart(2,'0')).join('')!==m.sha256)
    throw Error('SHA-256 mismatch: '+(m.path||m.name));
  signal?.throwIfAborted();return buf;
}
async function runtimeResponse(c,asset,request){
  const cached=await c.match(key(asset));
  if(cached?.headers.get('X-Validated-SHA256')===asset.sha256)return cached;
  if(!asset.asset)return fetch(key(asset),request);
  if(typeof DecompressionStream!=='function')throw Error('Browser does not support gzip model runtime unpacking');
  const url=new URL('./vendor/ort-1.31.1/'+asset.asset,import.meta.url);
  const res=await fetch(url,request);
  if(!res.ok||!res.body)return res;
  // Store the original bytes, not the transfer format. Keep the same SHA and offline cache key.
  return new Response(res.body.pipeThrough(new DecompressionStream('gzip')));
}
export async function install(id,file,opts={}){
  const m=check(id),{signal,onProgress}=opts;
  if(file&&file.size!==m.bytes) throw Error('CTD: '+m.bytes+' bytes required');
  const url=new URL(opts.url||m.url);
  if(!file&&(url.protocol!=='https:'||url.username||url.password))throw Error('HTTPS URL required');
  const c=await store();
  const request={signal,credentials:'omit',referrerPolicy:'no-referrer',cache:'no-store'};
  for(const asset of [...runtime,m]){
    signal?.throwIfAborted();
    const res=asset.path?await runtimeResponse(c,asset,request):file?new Response(file):await fetch(url,request);
    const bytes=await verified(res,asset,asset.path?{signal}:opts);
    if(!asset.path)onProgress?.({phase:'cache',loaded:m.bytes,total:m.bytes});
    signal?.throwIfAborted();
    await c.put(key(asset),new Response(bytes,{headers:{
      'Content-Type':asset.path?.endsWith('.mjs')?'text/javascript':asset.path?'application/wasm':'application/octet-stream',
      'Content-Length':String(bytes.length),'X-Validated-SHA256':asset.sha256
    }}));
  }
  return {cached:true};
}
