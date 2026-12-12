const SHELL='folirina-web-lite-v28';
const MODEL_CACHE='folirina-models-v1';
const ASSETS=[
 './','./index.html','./styles.css','./locale.js','./messages.js','./core.js','./color_composite.js','./registration.js','./homography.js','./glyph_masks.js','./reviewed_masks.js','./verified_flat_repair.js','./structure_repair.js','./app.js','./analytics.js','./analytics-config.js','./delivery_export.js','./outline_candidates.js','./manifest.webmanifest','./native.html','./vendor/jszip.min.js','./icon-192.png','./icon-512.png',
 './model_panel.js','./model_runtime.js','./model_worker.js','./model_ctd.js','./model_store.js','./auto_replace.js',
];
const ORT_PREFIX='./vendor/ort-1.31.1/';
const paths=(items)=>new Set(items.map(p=>new URL(p,self.registration.scope).pathname));
self.addEventListener('install',e=>e.waitUntil((async()=>{
 const c=await caches.open(SHELL);await c.addAll(ASSETS);await self.skipWaiting();
})()));
self.addEventListener('activate',e=>e.waitUntil((async()=>{
 const old=await caches.keys();await Promise.all(old.filter(k=>(k.startsWith('folirina-web-lite-')&&k!==SHELL)).map(k=>caches.delete(k)));await self.clients.claim();
})()));
self.addEventListener('fetch',e=>{
 const u=new URL(e.request.url),base=new URL(self.registration.scope);
 if(e.request.method!=='GET'||u.origin!==base.origin||u.pathname.startsWith('/api/'))return;
 const shell=paths(ASSETS).has(u.pathname);
 const runtime=['ort.wasm.bundle.min.mjs','ort-wasm-simd-threaded.wasm'].some(n=>u.pathname===new URL(ORT_PREFIX+n,base).pathname);
 if(!shell&&!runtime)return;
 e.respondWith((async()=>{
  if(runtime){const c=await caches.open(MODEL_CACHE);return (await c.match(e.request))||fetch(e.request);}
  const c=await caches.open(SHELL);
  try{
   const res=await fetch(e.request);
   if(res.ok){try{await c.put(e.request,res.clone());}catch{}}
   return res;
  }catch{
   return (await c.match(e.request))||(await c.match(e.request,{ignoreSearch:true}))||Response.error();
  }
 })());
});
