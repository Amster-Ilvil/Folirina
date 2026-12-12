// The manual workflow is independent. Opening this drawer checks local state only.
import {translate as t} from './locale.js';
const el=id=>document.getElementById(id);
const panel=el('modelPanel'), choice=el('modelChoice'), mirror=el('modelMirror');
const progress=el('jobProgress'), status=el('jobStatus'), results=el('batchResults');
const why={
  unmatched:'未配对或已设跳过', skipped:'已跳过', unregistered:'尚未配准', edited:'已有编辑', no_text:'未检测到文字',
  unsafe:'未通过安全检查', stale:'页面已变化', changed:'已替换', applied:'已替换',
  draft:'草稿未提交', cancelled:'已停止', error:'出错', empty:'无可处理页面',
  busy:'批处理进行中，请先停止或等待完成。'
};
const stages={download:'正在下载',verify:'正在校验',cache:'正在保存',load:'正在加载',detect:'正在检测'};
let api, active, cache, info='', error=false, counts=null;
const records=new Map();
const pageList=el('pageList'), filter=el('batchFilter');
let reportContext=null;
function resetLog(){
  counts=null;records.clear();results.replaceChildren();el('batchLog').hidden=true;
  filter.value='all';el('batchFound').textContent='';
}
function sameInputs(){
  return reportContext && pageList.firstElementChild===reportContext.page &&
    el('sourceSelect').firstElementChild===reportContext.source;
}
// The editor rebuilds rows on pairing/target changes and options on source
// replacement. Invalidate even if the new file names and page counts match.
function dropStaleReport(){
  if(!reportContext||sameInputs()||active?.kind==='batch')return;
  reportContext=null;resetLog();
  if(!active){info='素材或配对已变化，已清空上次记录。';error=false;render();}
}
const inputChanges=new MutationObserver(dropStaleReport);
inputChanges.observe(pageList,{childList:true});
inputChanges.observe(el('sourceSelect'),{childList:true});
function syncReport(){
  const current=pageList.querySelector('.page-row.active')?.dataset.index;
  let count=0;
  for(const [index,{li,button,group}] of records){
    li.hidden=filter.value!=='all'&&filter.value!==group;
    if(!li.hidden)count++;
    if(String(index)===current)button.setAttribute('aria-current','page');
    else button.removeAttribute('aria-current');
    button.disabled=active?.kind==='batch';
  }
  el('batchFound').textContent=t('匹配页数')+': '+count+' / '+records.size;
}
filter.onchange=()=>{results.scrollTop=0;syncReport();};
new MutationObserver(()=>{if(records.size)syncReport();}).observe(el('pagePosition'),{childList:true});
results.addEventListener('click',event=>{
  const link=event.target.closest('button[data-page]');
  if(!link||active?.kind==='batch'||!sameInputs())return;
  const index=Number(link.dataset.page);
  const target=pageList.children[index];
  if(!target||target.dataset.index!==String(index)||records.get(index)?.button!==link)return;
  // Delegate to the actual page button so draft / cancel guards are identical.
  target.click();
  if(!target.classList.contains('active'))return;
  syncReport();
  const review=el('manual-workbench');
  review.focus({preventScroll:true});
  if(matchMedia('(max-width:850px)').matches)review.scrollIntoView({block:'start'});
});
function controls(){
  const installed=cache?.cached||cache?.loaded;
  for(const field of [choice,mirror,el('modelSelectFile'),el('modelDownload')])field.disabled=!!active||!api;
  filter.disabled=active?.kind==='batch';
  el('batchFound').hidden=filter.disabled;
  el('modelRefresh').disabled=!!active;
  el('modelRelease').hidden=!cache?.loaded;
  el('modelRelease').disabled=!!active;
  el('modelClear').disabled=!!active||!installed;
  el('batchScope').disabled=!!active;
  el('batchStart').disabled=!!active||!installed||!globalThis.FolBatch?.run;
  el('jobCancel').hidden=!active||['clear','release','check'].includes(active.kind);
  el('jobCancel').disabled=!!active?.signal.aborted;
}
function render(){
  const installed=cache?.cached||cache?.loaded;
  const badge=cache?.loaded?'已载入':cache?.cached?'已缓存':cache?'未缓存':'可选';
  el('modelBadge').textContent=t(badge);
  el('modelState').textContent=cache ? t(badge)+(installed?'':' · '+t('请先下载或导入模型。')) : '';
  status.dataset.error=String(error);
  const lines=info?[t(info)]:[];
  if(counts){
    const {done=0,total=0,applied=0,skipped=0,errors=0}=counts;
    lines.push(done+'/'+total+' · '+t('已替换')+' '+applied+' · '+t('已跳过')+' '+skipped+' · '+t('出错')+' '+errors);
    if(applied)lines.push(t('自动候选待复核，建议放大检查后再导出，可撤销。'));
  }
  if(error)lines.push(t('手动模式可继续使用。'));
  status.textContent=lines.join('\n');
  controls();
}
function record(row){
  const {index,reason,pixels,regions,detail}=row;
  if(!Number.isInteger(index)||index<0||!reason)return;
  const group=['changed','applied'].includes(reason)?'applied':reason==='error'?'error':'skipped';
  let item=records.get(index);
  if(!item){
    const li=document.createElement('li'),button=document.createElement('button');
    button.type='button';button.dataset.page=String(index);
    li.append(button);results.append(li);
    item={li,button};records.set(index,item);
  }
  Object.assign(item,{row,group});
  const {button,li}=item;
  li.hidden=filter.value!=='all'&&filter.value!==group;
  button.disabled=active?.kind==='batch';
  button.textContent='#'+(index+1)+' · '+t(why[reason]||'已跳过')+(regions>0?' · '+t('区域')+': '+regions:'')+(pixels>0?' · '+pixels+' '+t('像素'):'')+(detail?' · '+detail:'');
  el('batchLog').hidden=false;
}
function update(job,data){
  if(job!==active||job.signal.aborted)return;
  const {phase,total,loaded,done}=data;
  if(job.kind==='batch'&&Number.isInteger(done)){
    if(done>(counts?.done||0))record({...data,pixels:data.pixels-(counts?.pixels||0)});
    counts=data;
  }
  if(total>0&&Number.isFinite(loaded??done)){
    progress.max=total;progress.value=loaded??done;
  }else progress.removeAttribute('value');
  info=stages[data.model?.phase||phase]||'正在处理';
  render();
}
async function readCache(){
  cache=null;
  cache=await api.detector.status(choice.value);
}
async function run(kind,file){
  if(active)return;
  const ctl=new AbortController(), signal=ctl.signal;
  const job=active={kind,signal,ctl};
  const options={signal,onProgress:data=>update(job,data)};
  info='正在处理';error=false;
  if(kind==='batch'){
    resetLog();
    reportContext={page:pageList.firstElementChild,source:el('sourceSelect').firstElementChild};
  }
  progress.hidden=false;progress.removeAttribute('value');
  render();
  try{
    if(!api){
      api=await import('./model_runtime.js');
      for(const [key,model] of Object.entries(api.MODELS)){
        choice.add(new Option(model.name+' · '+(model.bytes/1048576).toFixed(1)+' MiB',key));
      }
    }
    const id=choice.value;
    switch(kind){
      case 'download':{
        let url;
        try{
          url=new URL(mirror.value.trim()||api.MODELS[id].url);
          if(url.protocol!=='https:'||url.username||url.password)throw Error();
        }catch{info='请输入不含账号密码的 HTTPS 文件直链。';error=true;return;}
        await api.detector.download(id,{...options,url:url.href});
        break;
      }
      case 'import':await api.detector.importFile(id,file,options);break;
      case 'release':
        await api.detector.release();
        info='已释放内存，保留模型缓存。';return;
      case 'clear':
        await api.detector.release();
        await api.detector.clear(id);
        break;
      case 'batch':{
        const end=await globalThis.FolBatch.run({...options,scope:el('batchScope').value,detector:id});
        if(end){
          counts=end;
          for(const row of end.pages||[])record(row);
          if(end.reason==='busy'||end.reason==='empty'){info=why[end.reason];return;}
          if(end.cancelled){info='已停止';return;}
        }
        break;
      }
    }
    info=signal.aborted?'已停止':kind==='check'?'':'已完成';
  }catch(ex){
    error=!signal.aborted;
    info=signal.aborted?'已停止':!api?'模型组件不可用，请刷新后重试。':({
      download:'模型获取失败，请检查网络、跨域权限、校验值与存储空间。',
      import:'模型文件与此版本不匹配或无法保存，请检查文件及空间。',
      batch:'替换失败，请检查模型与页面状态。'
    }[kind]||'缓存不可用，请检查浏览器存储权限。');
  }finally{
    if(api){
      try{await readCache();}
      catch{if(!error){error=true;info='缓存不可用，请检查浏览器存储权限。';}}
    }
    progress.hidden=true;active=null;
    dropStaleReport();syncReport();render();
  }
}
panel.addEventListener('toggle',()=>{if(panel.open&&!active&&!cache)run('check');});
choice.onchange=()=>run('check');
el('modelRefresh').onclick=()=>run('check');
el('modelDownload').onclick=()=>run('download');
el('modelSelectFile').onclick=()=>el('modelImport').click();
el('modelImport').onchange=e=>{
  const file=e.target.files[0];e.target.value='';
  if(file)run('import',file);
};
el('modelRelease').onclick=()=>run('release');
el('modelClear').onclick=()=>{
  if(!active&&confirm(t('仅删除此模型的本地缓存？不会删除漫画或工作区。')))run('clear');
};
el('batchStart').onclick=()=>run('batch');
el('jobCancel').onclick=()=>{
  if(!active)return;
  active.ctl.abort();info='正在停止';render();
};
el('language').addEventListener('change',()=>{
  for(const {row} of records.values())record(row);
  syncReport();
  render();
});
if(panel.open)run('check');
