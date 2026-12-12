const CACHE='folirina-web-lite-v26';const ASSETS=['./','./index.html','./styles.css?v=studio-1','./locale.js','./messages.js','./core.js','./color_composite.js','./registration.js','./homography.js','./glyph_masks.js','./reviewed_masks.js','./verified_flat_repair.js','./structure_repair.js','./app.js?v=studio-1','./analytics.js','./analytics-config.js','./delivery_export.js','./outline_candidates.js','./manifest.webmanifest','./native.html','./vendor/jszip.min.js','./icon-192.png','./icon-512.png'];
self.addEventListener('install',e=>{e.waitUntil(caches.open(CACHE).then(c=>c.addAll(ASSETS)));self.skipWaiting()});
self.addEventListener('activate',e=>{e.waitUntil(caches.keys().then(ks=>Promise.all(ks.filter(k=>k.startsWith('folirina-web-lite-')&&k!==CACHE).map(k=>caches.delete(k)))));self.clients.claim()});
self.addEventListener('fetch',e=>{const url=new URL(e.request.url);if(e.request.method!=='GET'||url.origin!==location.origin||url.pathname.startsWith('/api/'))return;const asset=ASSETS.some(p=>url.pathname===new URL(p,self.registration.scope).pathname);if(!asset)return;e.respondWith(fetch(e.request).then(r=>{if(r.ok){const copy=r.clone();caches.open(CACHE).then(c=>c.put(e.request,copy)).catch(()=>{})}return r}).catch(async()=>{
  const c=await caches.open(CACHE);
  return (await c.match(e.request))||(await c.match(e.request,{ignoreSearch:true}))||Response.error();
 }))});
