'use strict';
const ops={tab:'runs',selected:null,linked:null,filter:'all',generation:0,timer:null};
const runLabels={queued:'排队中',running:'执行中',completed:'已完成',failed:'失败',cancelled:'已停止'};
const outcomeLabels={no_answer:'资料不足',clarification:'待补充'};
const dateTime=t=>new Date(t*1000).toLocaleString('zh-CN',{month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit',hour12:false});
const stamp=t=>new Date(t*1000).toLocaleTimeString('zh-CN',{hour12:false});
const runLabel=r=>outcomeLabels[r.outcome]||runLabels[r.state]||r.state;
const modelLabel=id=>state.models.find(m=>m.id===id)?.label||id;
const badge=r=>`<span class="ops-state" data-state="${esc(r.state)}">${esc(runLabel(r))}</span>`;
const button=(action,label,id)=>`<button class="ops-action" data-op="${action}" data-id="${esc(id)}">${esc(label)}</button>`;
function openRun(id){ops.tab='runs';ops.linked=id;ops.selected=id;ops.filter='all';showView('runs');}
function timeline(events){
  return events.filter(e=>e.event==='stage'||e.event==='tool'||(e.event==='start'&&e.attempt>1)).map(e=>{
    const tool=e.event==='tool';
    const label=e.event==='start'?'开始第 '+e.attempt+' 次尝试':tool?(e.status==='denied'?'权限拒绝':e.status==='failed'?'调用失败':'调用完成'):e.label;
    const context=tool?[e.scope,Number.isFinite(e.duration_ms)?duration(e.duration_ms):'']: [e.details,e.query,...(e.files||[]).map(f=>f.source+(f.page_no?' / p.'+f.page_no:''))];
    return `<li><div><strong>${esc(label)}</strong>${e.tool?'<code>'+esc(e.tool)+'</code>':''}<small>${esc(context.filter(v=>typeof v==='string'&&v).join(' / '))}</small></div><time>${stamp(e.ts)}</time></li>`;
  }).join('');
}
function inspector(run,detail){
  if(!run||!detail)return '<div class="ops-empty">选择一个任务查看执行步骤。</div>';
  const m=run.metrics;
  const vals=[['模型',run.model_label||modelLabel(run.model_id)],['尝试',run.attempt],['输入 / 输出 token',(m.input_tokens??'—')+' / '+(m.output_tokens??'—')],['端到端耗时',Number.isFinite(m.request_total_ms)?duration(m.request_total_ms):'—']];
  if(m.provider_model && m.provider_model!==run.model_label) vals.push(['接口返回模型',m.provider_model]);
  const active=['queued','running'].includes(run.state);
  const actions=(active?button('stop','停止任务',run.sid):'')+(!state.busy||state.session?.id===run.sid?button('chat','回到对话',run.sid):'')+
    (['failed','cancelled'].includes(run.state)?button('retry','从检查点重试',run.id):'');
  const refs=detail.sources.map(v=>`<li><span>${esc(v.source)} / 第 ${v.page_no} 页</span>${button('save','收藏依据',run.id+'/'+v.citation)}</li>`).join('');
  return `<div class="ops-detail-top"><span class="ops-id">RUN / ${esc(run.id.slice(0,8))}</span>${badge(run)}</div>
    <h2>${esc(run.question)}</h2><div class="ops-actions">${actions}</div>
    <dl class="ops-facts">${vals.map(([k,v])=>'<div><dt>'+k+'</dt><dd>'+esc(v)+'</dd></div>').join('')}</dl>
    ${detail.failure?'<p class="ops-error">失败阶段 '+esc(detail.failure.node)+' / '+esc(detail.failure.type)+'</p>':''}
    ${refs?'<h3>引用依据</h3><ul class="ops-refs">'+refs+'</ul>':''}
    <h3>执行时间线</h3><ol class="ops-timeline">${timeline(detail.events)||'<li>等待执行</li>'}</ol>`;
}
async function loadOperations(){
  clearTimeout(ops.timer);
  const request=++ops.generation,tab=ops.tab,host=$('ops-content');
  const current=()=>state.view==='runs'&&request===ops.generation;
  document.querySelectorAll('[data-tab]').forEach(b=>b.setAttribute('aria-current',b.dataset.tab===tab?'page':'false'));
  if(tab==='runs'){
    const jobs=await api('/api/runs');if(!current())return;
    const active=jobs.filter(r=>['queued','running'].includes(r.state)).length;
    $('ops-summary').textContent='最近 '+jobs.length+' 个任务 / '+active+' 个进行中';
    let linkedDetail;
    if(ops.linked && !jobs.some(r=>r.id===ops.linked)){
      try{linkedDetail=await api('/api/runs/'+ops.linked);}
      catch(error){if(error.status!==404)throw error;ops.linked=null;}
      if(!current())return;
      if(linkedDetail)jobs.unshift(linkedDetail);
    }
    const visible=jobs.filter(r=>ops.filter==='all'||(['queued','running'].includes(r.state)?'active':r.state)===ops.filter);
    if(!visible.some(r=>r.id===ops.selected))ops.selected=visible[0]?.id||null;
    const run=visible.find(r=>r.id===ops.selected);
    const detail=run?(linkedDetail?.id===run.id?linkedDetail:await api('/api/runs/'+run.id)):null;
    if(!current())return;
    const filters=[['all','全部'],['active','进行中'],['failed','失败'],['cancelled','已停止']];
    const list=visible.map(r=>`<button class="ops-job" aria-pressed="${r.id===ops.selected}" data-op="select" data-id="${esc(r.id)}"><span>${badge(r)}<time>${dateTime(r.created)}</time></span><strong>${esc(r.question)}</strong><small>${esc(r.model_label||modelLabel(r.model_id))}</small></button>`).join('');
    const queueScroll=host.querySelector('.ops-job-list')?.scrollTop||0;
    const detailScroll=host.dataset.selection===ops.selected?host.querySelector('.ops-inspector')?.scrollTop||0:0;
    const focus=document.activeElement;
    const activeControl=focus?.closest('#ops-content')?{op:focus.dataset.op,id:focus.dataset.id,filter:focus.id==='ops-filter'}:null;
    host.dataset.selection=ops.selected||'';
    host.innerHTML=`<div class="ops-split"><section class="ops-queue"><div class="ops-list-head"><h2>任务队列</h2><select id="ops-filter" aria-label="筛选任务">${filters.map(([v,l])=>`<option value="${v}" ${v===ops.filter?'selected':''}>${l}</option>`).join('')}</select></div><div class="ops-job-list">${list||'<p class="ops-empty">当前没有此状态的任务。</p>'}</div></section><section class="ops-inspector">${inspector(run,detail)}</section></div>`;
    host.querySelector('.ops-job-list').scrollTop=queueScroll;
    host.querySelector('.ops-inspector').scrollTop=detailScroll;
    if(activeControl){
      const match=activeControl.filter?$('ops-filter'):[...host.querySelectorAll('[data-op]')].find(b=>b.dataset.op===activeControl.op&&b.dataset.id===activeControl.id);
      match?.focus({preventScroll:true});
    }
    $('ops-filter').onchange=e=>{ops.filter=e.target.value;refreshOps();};
    if(active)ops.timer=setTimeout(refreshOps,2200);
  }else if(tab==='memory'){
    const [saved,pending]=await Promise.all([api('/api/memory'),api('/api/approvals')]);if(!current())return;
    $('ops-summary').textContent='已收藏 '+saved.length+' 条原文';
    host.innerHTML=saved.length?saved.map(n=>{
      const approval=pending.find(a=>a.target===n.id);
      return `<article class="ops-note"><small>${esc(n.source)} / 第 ${n.page} 页</small><h2>${esc(n.question)}</h2><p>${esc(n.excerpt)}</p><div class="ops-actions">${n.manual_id?button('page','打开原页',n.manual_id+'/'+n.page):''}${approval?'<strong>确认永久移除此收藏？</strong>'+button('approve','确认移除',approval.id)+button('reject','保留',approval.id):button('remove','移除收藏',n.id)}</div></article>`;
    }).join(''):'<p class="ops-empty">在任务详情中选择“收藏依据”，原文和页码会保存在这里。</p>';
  }else{
    const [platform,events]=await Promise.all([api('/api/platform'),api('/api/audit')]);if(!current())return;
    $('ops-summary').textContent='Folio '+platform.agent.version+' / 本机单用户 / MCP '+(platform.mcp_enabled?'只读已启用':'未启用');
    const rows=platform.tools.map(t=>`<li><strong>${esc(t.label)}</strong><code>${esc(t.id)}</code><span>${esc(t.scope)}</span></li>`).join('');
    host.innerHTML=`<section class="ops-audit"><h2>工具权限</h2><ul>${rows}</ul><h2>操作审计</h2><ul>${events.map(e=>`<li><strong>${esc(e.action)}</strong><code>${esc(e.principal)} / ${esc(e.outcome)}</code><time>${dateTime(e.ts)}</time></li>`).join('')||'<li>还没有用户或外部工具操作记录。</li>'}</ul></section>`;
  }
}
function refreshOps(){loadOperations().catch(e=>toast(e.message));}
$('nav-runs').onclick=()=>showView('runs');
$('ops-refresh').onclick=refreshOps;
document.querySelector('.ops-tabs').onclick=e=>{const b=e.target.closest('[data-tab]');if(b){ops.tab=b.dataset.tab;refreshOps();}};
$('ops-content').onclick=async e=>{
  const b=e.target.closest('[data-op]');if(!b)return;
  const id=b.dataset.id,action=b.dataset.op;b.disabled=true;
  try{
    if(action==='select')ops.selected=id;
    if(action==='chat'){if(state.busy&&state.session?.id===id)showView('chat');else await openSession(id);return;}
    if(action==='page'){const [mid,page]=id.split('/');openPage(mid,Number(page));return;}
    if(action==='stop')await api('/api/sessions/'+id+'/cancel',{method:'POST'});
    if(action==='retry')await api('/api/runs/'+id+'/retry',{method:'POST'});
    if(action==='save'){const [rid,cite]=id.split('/');await api('/api/runs/'+rid+'/memory/'+cite,{method:'POST'});toast('已收藏这条手册原文');}
    if(action==='remove')await api('/api/memory/'+id+'/removal',{method:'POST'});
    if(['approve','reject'].includes(action)){
      const result=await api('/api/approvals/'+id,{method:'POST',body:JSON.stringify({approve:action==='approve'})});
      if(result.status==='expired')toast('确认已过期，请重新选择移除。');
    }
    await loadOperations();
  }catch(error){toast(error.message);}finally{b.disabled=false;}
};
