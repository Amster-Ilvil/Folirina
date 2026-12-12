import {MODELS,store,key,runtime,verified} from './model_store.js';
import {inputPixels,decodeCTD} from './model_ctd.js';
let ort,session;
async function load(){
  if(session)return;
  const c=await store(), m=MODELS.ctd;
  const model=await c.match(key(m));
  if(!model)throw Error('CTD not installed');
  self.postMessage({phase:'load',loaded:0,total:1});
  // Lazy static path; never execute JS from a model URL.
  ort=await import('./vendor/ort-1.31.1/ort.wasm.bundle.min.mjs');
  ort.env.wasm.numThreads=1;
  ort.env.wasm.proxy=false;
  ort.env.wasm.wasmBinary=await verified(await c.match(key(runtime[1])),runtime[1]);
  const bytes=await verified(model,m);
  session=await ort.InferenceSession.create(bytes,{executionProviders:['wasm'],graphOptimizationLevel:'all',
      enableCpuMemArena:false,enableMemPattern:false});
}
self.onmessage=async({data:{rgba,width,height,threshold}})=>{
  try{
    await load();self.postMessage({phase:'detect',loaded:0,total:1});
    const input=new ort.Tensor('float32',inputPixels(rgba),[1,3,1024,1024]);
    let outputs;
    try{
      outputs=await session.run({images:input},['blk','seg']);
      const result=decodeCTD(outputs.blk,outputs.seg,width,height,threshold);
      self.postMessage({result},[result.mask.buffer,result.rawMask.buffer]);
    }finally{
      input.dispose();if(outputs)for(const o of Object.values(outputs))o.dispose();
    }
  }catch(e){self.postMessage({error:String(e?.message||e)})}
};
