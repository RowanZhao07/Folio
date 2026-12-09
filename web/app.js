'use strict';
const $ = (id) => document.getElementById(id);
const paths = {
  sliders:'M3 7h6m4 0h8M3 17h10m4 0h4M9 4v6m6 4v6',
  plus:'M12 5v14M5 12h14',chat:'M21 11.5a8 8 0 0 1-8 8H5l-3 3V11.5a9.5 9.5 0 0 1 19 0Z',
  library:'M4 4v16M8 4v16M12 4v16M16 4l4 16',book:'M12 5v16M3 3c4 0 7 0 9 2 2-2 5-2 9-2v16c-4 0-7 0-9 2-2-2-5-2-9-2Z',
  shield:'M12 3 3 7v5c0 5 9 9 9 9s9-4 9-9V7ZM8 12l3 3 5-6',
  'chevron-right':'m9 5 7 7-7 7','chevron-left':'m15 5-7 7 7 7','chevron-down':'m6 9 6 6 6-6',
  close:'m6 6 12 12M6 18 18 6',menu:'M4 6h16M4 12h16M4 18h16',
  download:'M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5',panel:'M14 3v18M3 3h18v18H3Z',
  link:'m10 13 4-4M8 15l-2 2a3 3 0 0 1-4-4l5-5a3 3 0 0 1 4 0M16 9l2-2a3 3 0 0 0-4-4l-5 5a3 3 0 0 0 0 4',
  activity:'M2 12h4l3-8 6 16 3-8h4',image:'M3 3h18v18H3ZM3 17l6-6 4 4 3-3 5 5M16 7h.01',
  'arrow-up-right':'M6 18 18 6M6 6h12v12','arrow-up':'M12 19V5m-6 6 6-6 6 6',
  box:'m12 3 9 5-9 5-9-5 9-5ZM3 8v9l9 5 9-5V8M12 13v9',spark:'m12 3 2 6 6 3-6 2-2 6-2-6-6-2 6-3 2-6Z',
  search:'M21 21l-5-5M18 10a8 8 0 1 1-16 0 8 8 0 0 1 16 0Z',external:'M14 3h7v7M10 14 21 3M10 3H3v18h18v-7',
  trash:'M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15M10 10v7M14 10v7',
  copy:'M8 8h13v13H8ZM16 8V3H3v13h5',check:'m4 12 5 5L20 6',stop:'M7 7h10v10H7Z',
  file:'M4 3h10l6 6v12H4ZM14 3v6h6M8 13h8M8 17h5',refresh:'M20 7v5h-5M4 17v-5h5M6 6a8 8 0 0 1 14 6M18 18A8 8 0 0 1 4 12'
};
const icon=(name)=>`<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${paths[name]||paths.file}"/></svg>`;
document.querySelectorAll('[data-icon]').forEach(el=>el.innerHTML=icon(el.dataset.icon));
const esc=(value)=>String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const state={session:null,sessions:[],manuals:[],models:[],health:null,busy:false,sources:[],view:'chat',controller:null,page:null,figure:null,pendingDelete:null};
let toastTimer;
function toast(text){$('toast').textContent=text;$('toast').hidden=false;clearTimeout(toastTimer);toastTimer=setTimeout(()=>$('toast').hidden=true,3500);}
async function api(path,options={}){
  const res=await fetch(path,{...options,headers:{'Content-Type':'application/json',...options.headers}});
  if(!res.ok){let detail;try{detail=(await res.json()).detail;}catch{}const error=new Error(typeof detail==='string'?detail:`请求失败（${res.status}）`);error.status=res.status;throw error;}
  return res.json();
}
function announce(text){$('screen-status').textContent=text;}
function duration(ms){return ms<1000?`${Math.round(ms)} ms`:`${(ms/1000).toFixed(1)} 秒`;}
const modelButton = $('model-select');
let preferenceWrite = Promise.resolve();

function modelHelp() {
  const selected = state.models.find(model => model.id === modelButton.value);
  modelButton.title = selected?.label || '选择模型';
  $('model-label').textContent = selected?.backend === 'api' ? 'API / ' + selected.label :
    selected?.label || state.health?.model?.split('/').at(-1) || '选择模型';
  modelButton.disabled = state.busy || !state.models.some(model => model.available);
  if (modelButton.disabled) closeModelMenu();
}

async function loadModels() {
  try {
    const data = await api('/api/models');
    $('api-settings-button').hidden = data.api_allowed === false;
    state.models = Array.isArray(data) ? data : data.models || [];
    const prefs = await api('/api/preferences').catch(() => ({}));
    const preferred = [prefs.model_id, localStorage.getItem('folio.model'), data.selected_id];
    const available = state.models.filter(model => model.available);
    modelButton.value = preferred.find(id => available.some(model => model.id === id)) || available[0]?.id || '';
  } catch {
    state.models = [];
    modelButton.value = '';
  }
  modelHelp();
}

const closeModelMenu = bindPicker(modelButton, () => state.models, () => {
  modelHelp();
  const modelId = modelButton.value;
  preferenceWrite = preferenceWrite.then(async () => {
    await api('/api/preferences/model', {method:'PUT', body:JSON.stringify({model_id:modelId})});
    localStorage.setItem('folio.model', modelId);
  }).catch(() => toast('模型偏好保存失败。'));
});
const closeProductMenu = bindPicker($('product-select'), () => [
  {id:'', label:'自动识别产品'}, ...state.manuals.map(m => ({id:m.id,label:m.title}))
], syncProduct);
function syncProduct() {
  const title = manualFor($('product-select').value)?.title || '自动识别产品';
  $('product-label').textContent = title;
  $('product-select').title = title;
}
function traceFileMarkup(file){
  const f=typeof file==='string'?{source:file}:file;
  if(!f)return '';
  const name=f.source||f.title||f.path||f.name||f.manual_id||'手册';
  return `<span class="trace-file">${icon('file')}<span>${esc(name)}${f.page_no?` <small>第 ${esc(f.page_no)} 页</small>`:''}</span></span>`;
}
function renderTrace(article,finished=false){
  const trace=article._trace||[],holder=article.querySelector('.trace-container');
  if(!trace.length){holder.replaceChildren();return;}
  const wasOpen=holder.querySelector('details')?.open;
  const open=wasOpen===undefined?!finished:wasOpen;
  const last=trace.at(-1),status=article._result?.status;
  const completion={generated:'执行完成',cancelled:'已停止',no_answer:'资料不足',clarification:'等待补充',error:'执行失败'};
  const label=finished?`${completion[status]||'执行结束'} / ${trace.length} 条记录`:last.label||'正在查阅手册';
  const summaryIcon=!finished?'search':status==='generated'?'check':status==='cancelled'?'stop':status==='error'?'close':'book';
  holder.innerHTML=`<details class="trace ${finished?'trace-complete':'trace-running'}" ${open?'open':''}><summary><span class="trace-summary-icon">${icon(summaryIcon)}</span><span>${esc(label)}</span><span class="trace-summary-time">${Number.isFinite(last.elapsed_ms)?duration(last.elapsed_ms):''}</span>${icon('chevron-right')}</summary><ol>${trace.map((t,i)=>{
    const files=Array.isArray(t.files)?t.files:[],query=t.query||t.search_question;
    const detail=typeof t.details==='string'?t.details:'';
    const tokenUsage=[['输入',t.input_tokens],['输出',t.output_tokens]].filter(([,value])=>Number.isSafeInteger(value)&&value>=0).map(([label,value])=>`${label} ${value.toLocaleString('zh-CN')} token`).join(' / ');
    return `<li><span class="trace-step">${i+1}</span><div class="trace-step-body"><div class="trace-step-title"><strong>${esc(t.label||t.stage||'执行步骤')}</strong>${Number.isFinite(t.elapsed_ms)?`<time title="自本次请求开始">+${duration(t.elapsed_ms)}</time>`:''}</div>${t.tool?`<code class="trace-tool">${esc(t.tool)}</code>`:''}${query?`<p class="trace-query">搜索：${esc(query)}</p>`:''}${detail?`<p class="trace-detail">${esc(detail)}</p>`:''}${tokenUsage?`<p class="trace-detail trace-token-usage">${tokenUsage}</p>`:''}${files.length?`<div class="trace-files">${files.map(traceFileMarkup).join('')}</div>`:''}</div></li>`;
  }).join('')}</ol><p class="trace-footnote">记录实际工具调用、检索文件和执行耗时。</p></details>`;
  article.querySelector('.run-stage').hidden=true;
}
function collapseTraceOnAnswer(article){
  if(article._traceCollapsed)return;
  const details=article.querySelector('.trace');
  if(details){details.open=false;article._traceCollapsed=true;}
}
function scrollBottom(force=false){const el=$('conversation-scroll');if(force||el.scrollHeight-el.scrollTop-el.clientHeight<180)el.scrollTop=el.scrollHeight;}
function resetConversationScroll(){const el=$('conversation-scroll');el.scrollTo({top:0,behavior:'instant'});}
function setSidebar(open) {
  const sidebar = $('sidebar');
  if (open === sidebar.classList.contains('open')) return;
  sidebar.classList.toggle('open', open);
  sidebar.inert = !open;
  $('scrim').hidden = !open;
  $('workspace').inert = open;
  $('evidence-panel').inert = open;
  $('menu-button').setAttribute('aria-expanded', String(open));
  (open ? $('close-history') : $('menu-button')).focus();
}
function closeSidebar() { setSidebar(false); }
function showView(view){
  if(state.busy && view==='library')return;
  state.view=view;
  if(location.hash.slice(1)!==view)history.replaceState(null,'','#'+view);
  for(const key of ['chat','library','runs']){
    $(key+'-view').hidden=key!==view;
    const nav=$('nav-'+key);
    nav.classList.toggle('active',key===view);
    if(key===view)nav.setAttribute('aria-current','page');else nav.removeAttribute('aria-current');
  }
  $('view-label').textContent={chat:'对话',library:'知识库',runs:'工作台'}[view];
  $('conversation-title').textContent=view==='chat'?(state.session?.title||'新对话'):view==='runs'?'本机运行记录':'产品手册';
  $('export-button').hidden=view!=='chat';$('evidence-toggle').hidden=view!=='chat';
  if(view!=='chat')setEvidence(false);
  closeSidebar();
  if(view==='runs')loadOperations().catch(e=>toast(e.message));
}
function setEvidence(open){$('evidence-panel').hidden=!open;$('evidence-toggle').setAttribute('aria-expanded',String(open));}
function renderSessions(){
  $('sessions').innerHTML=state.sessions.length?state.sessions.map(s=>`<div class="session-row ${s.id===state.session?.id?'selected':''}"><button class="session-open" data-session="${s.id}" title="${esc(s.title)}（${new Date(s.updated*1000).toLocaleDateString('zh-CN')}）" ${state.busy?'disabled':''}><strong>${esc(s.title)}</strong></button><button class="session-delete" data-delete="${s.id}" aria-label="删除对话：${esc(s.title)}" ${state.busy?'disabled':''}>${icon('trash')}</button></div>`).join('') : '';
}
async function refreshSessions(){state.sessions=await api('/api/sessions');renderSessions();}
function manualFor(id){return state.manuals.find(m=>m.id===id);}
function figureMarkup(figures,compact=false){
  return `<div class="figure-grid ${compact?'compact':''}">${figures.map(f=>`<figure class="answer-figure"><button class="figure-open" data-figure="${esc(f.id)}" aria-label="放大配图：${esc(f.caption)}"><img class="figure-image" loading="lazy" src="/api/manuals/${encodeURIComponent(f.manual_id)}/figures/${encodeURIComponent(f.id)}" alt="${esc(f.caption)}"></button><figcaption>${esc(f.caption)}<small>PDF 第 ${f.page_no} 页 / 引用 ${f.citation}</small></figcaption></figure>`).join('')}</div>`;
}
function sourceFigures(sources){const seen=new Set();return sources.flatMap(s=>s.figures||[]).filter(f=>{if(seen.has(f.id))return false;seen.add(f.id);return true;});}
function setSources(sources,open=false,citation=null,route=null){
  state.sources=sources||[];$('source-count').textContent=state.sources.length;$('source-count').hidden=!state.sources.length;
  $('evidence-subtitle').textContent=state.sources.length?`${state.sources.length} 条原文 / 可查看 PDF 原页`:'来自你的产品手册';
  if(route==='general'){
    $('evidence-subtitle').textContent='日常交流';
    $('evidence-content').innerHTML='<div class="evidence-empty"><h3>本轮没有手册引用</h3><p>可以点击之前回答中的引用编号，查看对应的手册原页。</p></div>';
  }
  else if(!state.sources.length){$('evidence-content').innerHTML=`<div class="evidence-empty"><span>${icon('book')}</span><h3>答案的出处，就在这里</h3><p>提问后，可以查看相关原文和手册页面。点击答案中的引用编号即可定位。</p></div>`;}
  else{
    $('evidence-content').innerHTML=state.sources.map((s,i)=>`<article class="evidence-card ${(citation||1)===s.citation?'selected':''}" id="evidence-${s.citation}"><div class="evidence-card-title"><span>${s.citation}</span><div><strong>${esc(manualFor(s.manual_id)?.title||s.source)}</strong><small>PDF 第 ${s.page_no} 页${s.section?' / '+esc(s.section.slice(0,35)):''}</small></div></div><p class="evidence-excerpt">${esc(s.text)}</p>${s.figures?.length?figureMarkup(s.figures,true):''}<button class="quiet-button" data-source="${i}" ${s.manual_id?'':'disabled'}>${icon('external')}查看手册原页</button></article>`).join('');
  }
  if(open)setEvidence(true);
  if(citation)setTimeout(()=>$(`evidence-${citation}`)?.scrollIntoView({block:'nearest',behavior:'smooth'}),20);
}
function inline(text,sources){
  return esc(text).replace(/\*\*(.+?)\*\*/g,'<strong>$1</strong>').replace(/`([^`]+)`/g,'<code>$1</code>').replace(/\[(\d+)\]/g,(all,n)=>sources.some(s=>s.citation===Number(n))?`<button class="citation" data-citation="${n}" aria-label="查看引用 ${n}">${n}</button>`:all);
}
function markdown(text,sources=[]){
  let out='',list='',paragraph=[];
  const flush=()=>{if(paragraph.length){out+=`<p>${paragraph.map(t=>inline(t,sources)).join('<br>')}</p>`;paragraph=[];}};
  const close=()=>{if(list){out+=`</${list}>`;list='';}};
  const lines=text.split('\n');
  const cells=line=>line.trim().replace(/^\||\|$/g,'').split(/(?<!\\)\|/).map(s=>s.trim().replace(/\\\|/g,'|'));
  for(let i=0;i<lines.length;i++){
    const line=lines[i];
    if(line.includes('|') && lines[i+1]?.includes('|')){
      const headings=cells(line), separators=cells(lines[i+1]);
      if(headings.length>1 && headings.length===separators.length && separators.every(s=>/^:?-{3,}:?$/.test(s))){
        flush();close();i++;
        const rows=[];
        while(i+1<lines.length && lines[i+1].includes('|')){
          const data=cells(lines[i+1]);
          if(data.length!==headings.length)break;
          rows.push('<tr>'+data.map(s=>'<td>'+inline(s,sources)+'</td>').join('')+'</tr>');i++;
        }
        out+='<div class="answer-table"><table><thead><tr>'+headings.map(s=>'<th scope="col">'+inline(s,sources)+'</th>').join('')+'</tr></thead><tbody>'+rows.join('')+'</tbody></table></div>';
        continue;
      }
    }
    const ordered=line.match(/^\s*(\d+)[.、)]\s*(.+)/),bullet=line.match(/^\s*[-*]\s+(.+)/),heading=line.match(/^#{1,4}\s+(.+)/);
    if(!line.trim()){flush();close();continue;}
    if(heading){flush();close();out+=`<h3>${inline(heading[1],sources)}</h3>`;continue;}
    if(ordered||bullet){flush();const type=ordered?'ol':'ul';if(list!==type){close();list=type;out+=ordered?`<ol start="${Number(ordered[1])}">`:'<ul>';}out+=`<li>${inline(ordered?ordered[2]:bullet[1],sources)}</li>`;continue;}
    close();paragraph.push(line);
  }
  flush();close();return out;
}
function createMessage(role,content,result=null){
  const article=document.createElement('article');article.className=`message ${role}-message`;
  if(role==='user'){article.innerHTML=`<div class="user-bubble border-glow-card">${esc(content)}</div>`;}
  else{
    article.classList.add('border-glow-card');
    article.innerHTML=`<div class="assistant-heading"><img src="/static/assets/folio-logo.png" alt=""><strong>Folio</strong><span class="backend-label"></span></div><div class="run-stage" hidden></div><div class="trace-container"></div><div class="answer"></div><div class="answer-figures" hidden></div><div class="warnings"></div><div class="answer-meta"></div>`;
    article._content=content;article._result=result;renderAssistant(article,content,result);
    article.addEventListener('click',async e=>{
      const figure=e.target.closest('[data-figure]');if(figure){const f=sourceFigures(article._sources||[]).find(f=>f.id===figure.dataset.figure);if(f)openFigure(f);return;}
      const cite=e.target.closest('[data-citation]');if(cite){setSources(article._sources||[],true,Number(cite.dataset.citation));return;}
      if(e.target.closest('[data-show-sources]')){setSources(article._sources||[],true);return;}
      if(e.target.closest('[data-copy]')){try{await navigator.clipboard.writeText(article._content);toast('已复制回答');}catch{toast('复制失败，请手动选择文本');}}
    });
  }
  $('messages').append(article);return article;
}
function renderAssistant(article,text,result){
  article._content=text;
  if(result){article._result=result;article._sources=result.sources||[];}
  article.querySelector('.answer').innerHTML=markdown(text,article._sources||[]);
  if(text&&!article._revealed){article.querySelector('.answer').classList.add('answer-reveal');article._revealed=true;collapseTraceOnAnswer(article);}
  if(!result)return;
  if(result.status==='generated'){
    const lead=[...article.querySelectorAll('.answer > p')].find(p=>
      !/^(以下是|适用章节[：:])/.test(p.textContent.trim()));
    if(lead&&lead.textContent.length<=180)lead.innerHTML=`<mark class="answer-highlight">${lead.innerHTML}</mark>`;
  }
  const figures=sourceFigures(article._sources||[]),gallery=article.querySelector('.answer-figures');
  gallery.hidden=!figures.length;gallery.innerHTML=figures.length?`<h3>对应操作配图</h3>${figureMarkup(figures)}`:'';
  const partial=result.task_coverage?.complete===false;
  const labels={generated:partial?'部分回答':result.backend==='evidence'?'手册原文':'回答完成',cancelled:'已停止',no_answer:'资料不足',clarification:'需要确认产品',error:'回答失败'};
  const backendLabel=article.querySelector('.backend-label');
  const modelLabel=result.backend==='general_fallback'?'简短提示':result.model_label||'本地模型整理';
  if(result.route==='general' && result.status==='generated'){
    const routeLabel=result.general_topic==='manual_gap'?'手册依据不足，转为日常交流':'日常交流';
    backendLabel.textContent=`${routeLabel} / ${modelLabel}`;
  }else if(result.backend==='api'){
    backendLabel.textContent='API / '+(result.metrics?.provider_model||result.model_label);
  }else{
    backendLabel.textContent=result.backend==='local_model'?modelLabel:result.backend==='evidence'?'手册原文':'';
  }
  if(result.backend==='api' && result.metrics?.provider_model) backendLabel.title='请求模型　'+result.model_label+' / 接口返回　'+result.metrics.provider_model;
  const stage=article.querySelector('.run-stage');stage.hidden=false;stage.classList.remove('running');stage.innerHTML=icon(result.status==='generated'?'check':'book')+esc(labels[result.status]||'已完成');
  article.querySelector('.warnings').innerHTML=(result.warnings||[]).map(w=>`<div class="warning">${esc(w)}</div>`).join('');
  const n=(result.sources||[]).length,m=result.metrics;
  article.querySelector('.answer-meta').innerHTML=`${n?`<button class="source-chip" data-show-sources>${icon('book')}${n} 条参考资料</button>`:''}<button data-copy aria-label="复制回答">${icon('copy')}复制</button>${m?`<span>${duration(m.total_ms)}${m.cache_hit?' / 检索缓存':''}</span>`:''}`;
  const answerBox = article.querySelector('.answer');
  answerBox.querySelector('.followups')?.remove();
  const followups = result.followups || [];
  if (followups.length) {
    const bar = document.createElement('div');
    bar.className = 'followups';
    bar.innerHTML = followups.map(q => `<button type="button" class="followup-chip">${esc(q)}</button>`).join('');
    bar.querySelectorAll('.followup-chip').forEach(btn => btn.addEventListener('click', () => {
      if (state.busy) return;
      $('question').value = btn.textContent;
      $('question').dispatchEvent(new Event('input', {bubbles:true}));
      $('question').focus();
    }));
    answerBox.append(bar);
  }
  if(result.run_id){
    const action=document.createElement('button');action.textContent='查看任务';action.onclick=()=>openRun(result.run_id);
    article.querySelector('.answer-meta').append(action);
  }
  const plan=result.route_plan;
  if(result.route==='general' && plan?.origin && plan.destination && ['transit','walking','driving'].includes(plan.mode)){
    const query=new URLSearchParams({origin:plan.origin,destination:plan.destination,mode:plan.mode,output:'html',coord_type:'bd09ll',src:'webapp.folio.local'});
    if(plan.region)query.set('region',plan.region);
    const link=document.createElement('a');
    link.href='https://api.map.baidu.com/direction?'+query.toString();
    link.target='_blank';link.rel='noopener noreferrer';link.className='route-link';
    link.textContent='在百度地图查看路线 ↗';
    article.querySelector('.answer-meta').prepend(link);
  }
  article._trace=result.trace?.length?result.trace:article._trace||[];
  renderTrace(article,true);collapseTraceOnAnswer(article);
}
async function openSession(id,view='chat'){
  if(state.busy)return;
  try{
    const pending=JSON.parse(sessionStorage.getItem('folio.outbox.'+id)||'null');
    if(pending){try{await submitPending(id,pending);}catch(error){toast(error.message);}}
    state.session=await api(`/api/sessions/${id}`);$('messages').replaceChildren();state.session.messages.forEach(m=>createMessage(m.role,m.content,m.result));$('welcome').hidden=state.session.messages.length>0;
    const last=[...state.session.messages].reverse().find(m=>m.role==='assistant')?.result;
    setSources(last?.sources||[],false,null,last?.route);
    $('product-select').value='';syncProduct();showView(view);renderSessions();if(state.session.messages.length)scrollBottom(true);else resetConversationScroll();
    if(state.session.active_run){
      const article=createMessage('assistant','');article.classList.add('streaming');
      await observeTurn(id,state.session.active_run,article);
    }
  }catch(e){toast(e.message);}
}
function newChat(){if(state.busy)return;state.session=null;$('messages').replaceChildren();$('welcome').hidden=false;$('question').value='';$('product-select').value='';syncProduct();setSources([]);setEvidence(false);showView('chat');renderSessions();resetConversationScroll();$('question').focus({preventScroll:true});updateSend();}
function updateSend(){
  const health = state.health?.status || 'starting';
  $('runtime-button').dataset.state = state.busy ? 'active' : health;
  $('send-button').disabled = state.busy ? false : !$('question').value.trim() || !['warming','ready'].includes(health);
}
function setBusy(busy){
  if(busy){closeProductMenu();closeModelMenu();}
  state.busy=busy;['new-chat','nav-library','product-select','model-select'].forEach(id=>$(id).disabled=busy);document.querySelectorAll('.suggestion').forEach(b=>b.disabled=busy);$('question').readOnly=busy;modelHelp();
  $('send-button').classList.toggle('stopping',busy);$('send-button').innerHTML=icon(busy?'stop':'arrow-up');$('send-button').setAttribute('aria-label',busy?'停止生成':'发送问题');$('composer-hint').textContent='';renderSessions();updateSend();
}
async function observeTurn(sid,runId,article){
  setBusy(true);state.controller=new AbortController();
  let answer='',done=false,cursor=0;
    const eventHandler=(event)=>{
      cursor=event.seq;
      if(event.event==='start'){answer='';article._trace=[];article._sources=[];}else if(event.event==='stage'){
        article._trace=article._trace||[];article._trace.push(event);renderTrace(article);announce(event.label);scrollBottom();
      }else if(event.event==='sources'){
        article._sources=event.sources;setSources(event.sources);renderAssistant(article,answer,null);
      }else if(event.event==='token'||event.event==='replace'){
        answer=event.event==='replace'?event.text:answer+event.text;renderAssistant(article,answer,null);scrollBottom();
      }else if(event.event==='done'){
        done=true;answer=event.result.answer;renderAssistant(article,answer,event.result);setSources(event.result.sources,false,null,event.result.route);announce('回答'+(event.result.status==='cancelled'?'已停止':'已完成'));
      }else if(event.event==='error'){done=true;renderAssistant(article,event.message,event.result);setSources(event.result?.sources||[]);}
    };

  try{
    for(let reconnect=0;reconnect<4 && !done;reconnect++){
      try{
        const res=await fetch('/api/runs/'+runId+'/events?after='+cursor,{signal:state.controller.signal});
        if(!res.ok)throw new Error('无法读取任务进度');
        const reader=res.body.getReader(),decoder=new TextDecoder();let buffer='';
        while(!done){
          const part=await reader.read();if(part.done)break;
          buffer+=decoder.decode(part.value,{stream:true});
          let end;
          while((end=buffer.indexOf('\n\n'))!==-1){
            const line=buffer.slice(0,end).split('\n').find(l=>l.startsWith('data: '));
            buffer=buffer.slice(end+2);if(line)eventHandler(JSON.parse(line.slice(6)));
          }
        }
        if(!done)throw new Error('连接中断');
      }catch(error){
        if(reconnect===3 || state.controller.signal.aborted)throw error;
        $('composer-hint').textContent='正在重新连接到同一任务…';
        await new Promise(resolve=>setTimeout(resolve,400*(reconnect+1)));
      }
    }
    state.session=await api('/api/sessions/'+sid);
    if(state.view==='chat')$('conversation-title').textContent=state.session.title;
  }catch(error){
    article.querySelector('.run-stage').hidden=false;article.querySelector('.run-stage').textContent='连接中断 / 可从工作台继续查看';
    toast(error.message);
  }finally{
    article.classList.remove('streaming');state.controller=null;setBusy(false);
    refreshSessions().catch(()=>{});pollHealth();if(state.view==='chat')scrollBottom();
  }
}
async function send(question){
  if(state.busy){await stopGeneration();return;}
  question=question.trim();if(!question)return;
  state.submitting=true;state.stopQueued=false;
  setBusy(true);showViewDuringSend();
  try{
    if(!state.session) state.session=await api('/api/sessions',{method:'POST'});
    const sid=state.session.id,key='folio.outbox.'+sid;
    const payload={question,source_id:$('product-select').value||null,mode:'answer',model_id:$('model-select').value||null};
    let pending=JSON.parse(sessionStorage.getItem(key)||'null');
    if(!pending || Object.keys(payload).some(k=>pending[k]!==payload[k]))pending={...payload,request_id:crypto.randomUUID()};
    sessionStorage.setItem(key,JSON.stringify(pending));
    const run=await submitPending(sid,pending);
    state.submitting=false;
    if(state.stopQueued) await stopGeneration();
    $('welcome').hidden=true;setSources([]);createMessage('user',question);
    const article=createMessage('assistant','');article.classList.add('streaming');
    $('question').value='';scrollBottom(true);
    await observeTurn(sid,run.id,article);
  }catch(error){state.submitting=false;setBusy(false);toast(error.message);}
}
async function submitPending(sid,payload){
  const key='folio.outbox.'+sid;
  try{
    const run=await api('/api/sessions/'+sid+'/runs',{method:'POST',body:JSON.stringify(payload)});
    sessionStorage.removeItem(key);return run;
  }catch(error){
    if(error.status>=400 && error.status<500)sessionStorage.removeItem(key);
    throw error;
  }
}
function showViewDuringSend(){showView('chat');}
async function stopGeneration(){
  $('composer-hint').textContent='正在停止生成…';announce('正在停止生成');
  if(state.submitting){state.stopQueued=true;return;}
  if(!state.session)return;
  try{await api(`/api/sessions/${state.session.id}/cancel`,{method:'POST'});}
  catch(e){toast(e.message);}
}
function renderLibrary(){
  const query=$('library-search').value.toLowerCase();const list=state.manuals.filter(m=>m.title.toLowerCase().includes(query));
  $('manual-list').innerHTML=list.length?list.map(m=>`<article class="manual-card border-glow-card"><span>${icon('file')}</span><strong>${esc(m.title)}</strong><p>${m.pages} 页 / ${m.chunks} 个文本块 / ${m.indexed?'已建索引':'尚未建索引'}</p><div><button class="quiet-button ask-manual" data-ask-manual="${m.id}">询问这份手册</button><button class="quiet-button" data-open-manual="${m.id}">浏览原文${icon('external')}</button></div></article>`).join(''):'<p class="library-footnote">没有找到匹配的手册，请换一个产品名称。</p>';
}
async function loadManuals(){state.manuals=await api('/api/manuals');syncProduct();$('manual-count').textContent=state.manuals.length;$('welcome-note').textContent=`浏览 ${state.manuals.length} 份手册`;$('library-summary').textContent=`${state.manuals.length} 份手册，${state.manuals.reduce((s,m)=>s+m.pages,0).toLocaleString()} 页原始资料。选择产品，开始有依据的对话。`;renderLibrary();}
function renderRuntime(){const h=state.health;if(!h)return;const status={ready:'已就绪',warming:'正在预热模型',starting:'正在加载知识库',error:'启动失败',offline:'服务未连接'};const ms={ready:'已就绪',cold:'等待加载',loading:'正在加载',unavailable:'不可用，使用原文降级',evidence:'原文模式'};
  $('runtime-content').innerHTML=`<dl>${[['服务',status[h.status]||h.status],['知识库',`${h.indexed_count||0} / ${h.manual_count||0} 份已索引`],['文本块',h.chunk_count?.toLocaleString()||'—'],['生成模型',h.model||'—'],['模型状态',ms[h.model_state]||h.model_state||'—'],['运行设备',h.device?.toUpperCase()||'—'],['检索方式',['starting','warming'].includes(h.status)?'正在初始化':h.retrieval==='hybrid'?'BM25 + BGE / RRF':'BM25 关键词检索'],['流程编排',h.orchestrator||'—']].map(([k,v])=>`<div><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`).join('')}</dl>${h.retrieval_warning?'<p>语义检索暂不可用，当前使用关键词检索。</p>':''}`;
}
let healthTimer;
async function pollHealth(){
  clearTimeout(healthTimer);
  try{
    state.health=await api('/api/health');const h=state.health;
    const warming=['starting','warming'].includes(h.status)||(h.status==='ready'&&['cold','loading'].includes(h.model_state));
    $('connection-banner').hidden=h.status==='ready'&&h.model_state!=='unavailable';
    $('connection-banner').textContent=h.status==='error'?(h.error||'知识库未能启动，请检查服务日志。'):h.status==='starting'?'正在加载本地模型和知识库…':warming?'正在完成预热，已发送的问题会排队等待。':h.model_state==='unavailable'?'本地模型不可用。你仍可查询手册，回答将标记为原文摘录。':'';
    if(h.manual_count!==state.manuals.length)await loadManuals();renderRuntime();updateSend();
  }catch{
    state.health={status:'offline'};$('connection-banner').hidden=false;$('connection-banner').textContent='连接已断开，正在尝试重新连接本地服务。';updateSend();
  }
  healthTimer=setTimeout(pollHealth,state.health?.status==='ready'?30000:1000);
}
function openPage(id,pageNo){const manual=manualFor(id);if(!manual)return;state.page={id,pageNo};$('page-title').textContent=manual.title;$('page-subtitle').textContent='手册原页 / 可滚动查看';$('page-number').textContent=`${pageNo} / ${manual.pages}`;$('page-prev').disabled=pageNo<=1;$('page-next').disabled=pageNo>=manual.pages;$('original-pdf').href=`/api/manuals/${id}/pdf#page=${pageNo}`;$('page-loading').hidden=false;$('page-loading').textContent='正在读取手册原页…';$('page-image').hidden=true;$('page-image').src=`/api/manuals/${id}/pages/${pageNo}`;$('page-image').alt=`${manual.title}，PDF 第 ${pageNo} 页`;if(!$('page-dialog').open)$('page-dialog').showModal();}
const figureView={scale:1,x:0,y:0,width:0,height:0,drag:null};
function setFigureZoomEnabled(loaded){
  $('figure-zoom-out').disabled=!loaded||figureView.scale<=.25;
  $('figure-zoom-in').disabled=!loaded||figureView.scale>=8;
  $('figure-zoom-reset').disabled=!loaded;
}
function renderFigureView(){
  const viewport=$('figure-viewport'),image=$('figure-image'),v=figureView;
  if(image.hidden||!v.width)return;
  const maxX=Math.max(0,(v.width*v.scale-viewport.clientWidth)/2);
  const maxY=Math.max(0,(v.height*v.scale-viewport.clientHeight)/2);
  v.x=Math.max(-maxX,Math.min(maxX,v.x));v.y=Math.max(-maxY,Math.min(maxY,v.y));
  image.style.width=`${v.width}px`;image.style.height=`${v.height}px`;
  image.style.transform=`translate(${viewport.clientWidth/2+v.x-v.width*v.scale/2}px,${viewport.clientHeight/2+v.y-v.height*v.scale/2}px) scale(${v.scale})`;
  viewport.classList.toggle('can-pan',maxX>0||maxY>0);
  $('figure-zoom-level').textContent=`${Math.round(v.scale*100)}%`;setFigureZoomEnabled(true);
}
function fitFigureView(){
  const viewport=$('figure-viewport'),image=$('figure-image');
  if(!$('figure-dialog').open||image.hidden||!image.naturalWidth||!viewport.clientWidth)return;
  const fit=Math.min(1,(viewport.clientWidth-40)/image.naturalWidth,(viewport.clientHeight-40)/image.naturalHeight);
  figureView.width=image.naturalWidth*fit;figureView.height=image.naturalHeight*fit;
  figureView.scale=1;figureView.x=0;figureView.y=0;renderFigureView();
}
function zoomFigure(factor,clientX,clientY){
  const viewport=$('figure-viewport'),v=figureView;
  if($('figure-image').hidden||!v.width)return;
  const rect=viewport.getBoundingClientRect(),next=Math.max(.25,Math.min(8,v.scale*factor));
  const px=clientX===undefined?0:clientX-rect.left-viewport.clientWidth/2;
  const py=clientY===undefined?0:clientY-rect.top-viewport.clientHeight/2;
  const ratio=next/v.scale;
  v.x=px-(px-v.x)*ratio;v.y=py-(py-v.y)*ratio;v.scale=next;renderFigureView();
}
function stopFigureDrag(){
  const viewport=$('figure-viewport'),drag=figureView.drag;figureView.drag=null;
  viewport.classList.remove('dragging');
  if(drag&&viewport.hasPointerCapture(drag.id))viewport.releasePointerCapture(drag.id);
}
function openFigure(figure){
  stopFigureDrag();state.figure=figure;Object.assign(figureView,{scale:1,x:0,y:0,width:0,height:0});
  $('figure-zoom-level').textContent='100%';setFigureZoomEnabled(false);
  $('figure-title').textContent=figure.caption;
  $('figure-subtitle').textContent=`${manualFor(figure.manual_id)?.title||figure.source} / PDF 第 ${figure.page_no} 页`;
  $('figure-loading').hidden=false;$('figure-loading').textContent='正在读取操作配图…';
  $('figure-image').hidden=true;$('figure-image').src=`/api/manuals/${encodeURIComponent(figure.manual_id)}/figures/${encodeURIComponent(figure.id)}`;
  $('figure-image').alt=figure.caption;if(!$('figure-dialog').open)$('figure-dialog').showModal();
}
async function exportConversation(){if(!state.session?.id){toast('当前还没有可导出的对话');return;}try{const session=await api(`/api/sessions/${state.session.id}`);const text=`# ${session.title}\n\n`+session.messages.map(m=>`## ${m.role==='user'?'你':'Folio'}\n\n${m.content}\n\n${m.result?.sources?.length?'参考资料：\n'+m.result.sources.map(s=>`- [${s.citation}] ${s.source}，PDF 第 ${s.page_no} 页`).join('\n'):''}`).join('\n\n');const url=URL.createObjectURL(new Blob([text],{type:'text/markdown;charset=utf-8'}));const a=document.createElement('a');a.href=url;a.download=`Folio-${session.title.replace(/[\\/:*?"<>|]/g,'').slice(0,40)}.md`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);toast('对话已导出');}catch(e){toast(e.message);}}
$('composer').addEventListener('submit',e=>{e.preventDefault();send($('question').value);});
$('question').addEventListener('input',updateSend);
$('question').addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();if(!$('send-button').disabled)send($('question').value);}});
$('new-chat').onclick=newChat;$('nav-chat').onclick=()=>showView('chat');$('nav-library').onclick=()=>showView('library');
$('welcome-library').onclick=()=>showView('library');
$('sessions').onclick=e=>{const open=e.target.closest('[data-session]'),del=e.target.closest('[data-delete]');if(open)openSession(open.dataset.session);if(del){state.pendingDelete=del.dataset.delete;$('delete-dialog').showModal();}};
$('confirm-delete').onclick=async()=>{try{await api(`/api/sessions/${state.pendingDelete}`,{method:'DELETE'});if(state.session?.id===state.pendingDelete)newChat();await refreshSessions();$('delete-dialog').close();toast('对话已删除');}catch(e){toast(e.message);}};
document.querySelectorAll('[data-question]').forEach(b=>b.onclick=()=>send(b.dataset.question));
$('evidence-toggle').onclick=()=>setEvidence($('evidence-panel').hidden);$('close-evidence').onclick=()=>setEvidence(false);
$('evidence-content').onclick=e=>{const f=e.target.closest('[data-figure]');if(f){const figure=sourceFigures(state.sources).find(x=>x.id===f.dataset.figure);if(figure)openFigure(figure);return;}const b=e.target.closest('[data-source]');if(b){const s=state.sources[Number(b.dataset.source)];openPage(s.manual_id,s.page_no);}};
$('library-search').oninput=renderLibrary;$('manual-list').onclick=e=>{const ask=e.target.closest('[data-ask-manual]'),open=e.target.closest('[data-open-manual]');if(ask){newChat();$('product-select').value=ask.dataset.askManual;syncProduct();$('question').focus({preventScroll:true});}if(open)openPage(open.dataset.openManual,1);};
$('runtime-button').onclick=()=>{renderRuntime();$('runtime-dialog').showModal();};
$('menu-button').onclick=()=>setSidebar(true);
$('close-history').onclick=closeSidebar;
$('scrim').onclick=closeSidebar;
$('page-prev').onclick=()=>openPage(state.page.id,state.page.pageNo-1);$('page-next').onclick=()=>openPage(state.page.id,state.page.pageNo+1);
$('page-image').onload=()=>{$('page-loading').hidden=true;$('page-image').hidden=false;};$('page-image').onerror=()=>{$('page-loading').hidden=false;$('page-loading').textContent='页面加载失败。可点击“打开 PDF”查看原文件。';};
$('figure-image').onload=()=>{$('figure-loading').hidden=true;$('figure-image').hidden=false;fitFigureView();};
$('figure-image').onerror=()=>{$('figure-image').hidden=true;setFigureZoomEnabled(false);$('figure-loading').hidden=false;$('figure-loading').textContent='配图暂不可用，可查看手册原页。';};
$('figure-viewport').addEventListener('wheel',e=>{
  if(!$('figure-dialog').open||$('figure-image').hidden||!e.deltaY)return;
  e.preventDefault();const pixels=e.deltaY*(e.deltaMode===1?16:e.deltaMode===2?$('figure-viewport').clientHeight:1);
  zoomFigure(Math.exp(-Math.max(-240,Math.min(240,pixels))*.0015),e.clientX,e.clientY);
},{passive:false});
$('figure-viewport').addEventListener('pointerdown',e=>{
  const viewport=$('figure-viewport');
  if(e.button!==0||figureView.drag||!viewport.classList.contains('can-pan'))return;
  e.preventDefault();figureView.drag={id:e.pointerId,startX:e.clientX,startY:e.clientY,x:figureView.x,y:figureView.y};
  viewport.setPointerCapture(e.pointerId);viewport.classList.add('dragging');
});
$('figure-viewport').addEventListener('pointermove',e=>{
  const drag=figureView.drag;if(!drag||drag.id!==e.pointerId)return;
  figureView.x=drag.x+e.clientX-drag.startX;figureView.y=drag.y+e.clientY-drag.startY;renderFigureView();
});
['pointerup','pointercancel','lostpointercapture'].forEach(type=>$('figure-viewport').addEventListener(type,stopFigureDrag));
$('figure-viewport').addEventListener('dblclick',fitFigureView);
$('figure-viewport').addEventListener('keydown',e=>{
  if(['+','=','-','0'].includes(e.key)){e.preventDefault();if(e.key==='0')fitFigureView();else zoomFigure(e.key==='-'?1/1.25:1.25);}
});
$('figure-zoom-in').onclick=()=>zoomFigure(1.25);$('figure-zoom-out').onclick=()=>zoomFigure(1/1.25);
$('figure-zoom-reset').onclick=fitFigureView;$('figure-dialog').addEventListener('close',stopFigureDrag);
new ResizeObserver(()=>{if($('figure-dialog').open)fitFigureView();}).observe($('figure-viewport'));

$('figure-original').onclick=()=>{const f=state.figure;if(f){$('figure-dialog').close();openPage(f.manual_id,f.page_no);}};
document.addEventListener('error',e=>{if(e.target.matches?.('.figure-image')){e.target.hidden=true;const figure=e.target.closest('figure');if(figure&&!figure.querySelector('.figure-error')){const message=document.createElement('p');message.className='figure-error';message.textContent='配图暂不可用，请查看手册原页。';figure.append(message);}}},true);
$('export-button').onclick=exportConversation;
document.querySelectorAll('[data-close]').forEach(b=>b.onclick=()=>$(b.dataset.close).close());
document.querySelectorAll('dialog').forEach(d=>d.addEventListener('click',e=>{if(e.target===d){const r=d.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)d.close();}}));
document.addEventListener('keydown', e => {
  if (document.querySelector('dialog[open]')) return;
  if (e.key === 'Escape') {
    if ($('sidebar').classList.contains('open')) closeSidebar();
    else setEvidence(false);
  }
  if ((e.ctrlKey || e.metaKey) && e.key === 'k') {
    e.preventDefault();
    closeSidebar();
    $('question').focus();
  }
});
(async()=>{
  showView('chat');
  await pollHealth();
  await loadModels();
  try { await loadManuals(); await refreshSessions(); }
  catch (error) { toast(error.message); }
})();
