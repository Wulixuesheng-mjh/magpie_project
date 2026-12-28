'use strict';
const $ = id => document.getElementById(id);
const glyph = {
 branch:'M5 5v13a2 2 0 1 0 2 2v-6c0-5 12 1 12-8M3 4a2 2 0 1 0 4 0a2 2 0 1 0-4 0M17 4a2 2 0 1 0 4 0a2 2 0 1 0-4 0',
 target:'M3 12a9 9 0 1 0 18 0a9 9 0 1 0-18 0M8 12a4 4 0 1 0 8 0a4 4 0 1 0-8 0M12 12l8-8',
 chart:'M3 3v18h18M8 16v-4m5 4V5m5 11V9',edit:'M12 4H5a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2h13a2 2 0 0 0 2-2v-7M17 4l3 3M9 15l1-4 9-9 3 3-9 9z',
 book:'M3 4h5q4 0 4 3q0-3 4-3h5v15h-5q-4 0-4 2q0-2-4-2H3zM12 7v13',
 shuffle:'M3 6h3c5 0 6 12 12 12h3m-3-3 3 3-3 3M3 18h3q2 0 4-3M14 9q2-3 4-3h3m-3-3 3 3-3 3',
 down:'m6 9 6 6 6-6',right:'m9 6 6 6-6 6',trash:'M3 6h18M9 6V3h6v3m4 0-1 15H6L5 6m5 4v7m4-7v7',
 shield:'M12 2q5 3 9 3v6q0 7-9 11-9-4-9-11V5q4 0 9-3zM8 12l3 3 5-6',play:'M6 4l13 8-13 8z',
 code:'m7 6-6 6 6 6m10-12 6 6-6 6M14 3l-4 18',back:'M3 10a9 9 0 1 1 2 8M3 4v6h6M12 7v6l3 1',
 close:'M5 5l14 14M5 19 19 5',clock:'M2 12a10 10 0 1 0 20 0a10 10 0 1 0-20 0M12 6v6l4 2',
 cube:'M12 2 3 7v10l9 5 9-5V7zM3 7l9 5 9-5m-9 5v10',fast:'M13 2 3 14h8l-1 8 11-13h-9z',
 standard:'m12 2 10 5-10 5L2 7zM2 12l10 5 10-5M2 17l10 5 10-5',strong:'M12 2l3 7 7 3-7 3-3 7-3-7-7-3 7-3z',
 ultra:'M12 2 3 7v10l9 5 9-5V7zM8 9v5l4 2 4-2V9M3 7l5 2m8 0 5-2m-9 9v6',
 vela:'M2 5l9 16 11-18-11 6 1 5 5-7M2 5l6 2 3 14',
 v3:'M12 2 4 6v8l8 5 8-5V6zM4 6l8 5 8-5m-8 5v8M2 16l10 6 10-6M8 4l8 5'
};
const icon = k => '<i><svg viewBox="0 0 24 24" fill="'+(k==='play'?'currentColor':'none')+'" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="'+glyph[k]+'"/></svg></i>';
document.querySelectorAll('[data-i]').forEach(e=>e.outerHTML=icon(e.dataset.i));
const esc = v=>String(v).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const models={
 deployed:['UltraBERT 380M','自训练 · 边界重训版','ultra','1024 tokens · 默认头尾截断'],
 vela:['Vela 3.1 Pico 380M','vLLM Semantic Router','vela','GPU · System One · 含问题模板'],
 v3:['UltraBERT v3','老师模型 · AgentGeneral','v3','CPU · 1024 tokens · 保留头部 60% 和尾部 40%'],
 shared_intent:['UltraBERT 380M','共享编码器 · 六分类头','ultra','CPU · 512 tokens · 独立意图头']
};
models.vela_pico=models.vela;
const names={demo:'公开演示',easy:'简单',medium:'常规',hard:'复杂',long_easy:'长文简单',long_hard:'长文复杂',agent_easy:'简单工具',agent_hard:'复杂工具',public:'公开复测',dual_review:'双人复核',explain:'解释',debug_fix:'排错修复',test:'测试',feature:'功能开发',refactor:'重构',other:'其他'};
const groups={route:['deployed','vela','v3'],intent:['shared_intent','vela_pico']};
const titles={route:['模型路由对比','用同一条请求，对比三个模型的路由选择和置信度。'],intent:['意图识别','对比 UltraBERT 共享意图头与 Vela Pico 的六分类结果。老师模型仅提供三档路由。'],report:['测试报告','按参考标签统计归档测试结果，点击题号可在工作台回放。']};
let tests,questions,extra,task='route',page='route',selected,current,hits=[],health={},version=0,scanTimer,running=false;
const pct=p=>(p*100).toFixed(1)+'%';
async function api(path,body){
 const r=await fetch('/api/'+path,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{});
 const result=await r.json();
 if(!r.ok)throw new Error(result.error||'本机服务异常');
 return result;
}
function showModal(title,html){
 $('modalTitle').textContent=title;
 $('modalBody').innerHTML=html;
 if(!$('modal').open)$('modal').showModal();
 $('modalBody').scrollTop=0;
}
$('close').onclick=()=>$('modal').close();
$('modal').onclick=e=>{if(e.target===$('modal'))$('modal').close()};
async function check(){
 try{health=await api('status')}catch{health={}}
 const keys=groups[task].map(k=>k==='vela_pico'?'vela':k);
 const count=keys.filter(k=>health[k]).length;
 $('healthText').textContent=count===keys.length?'4090 已连接':count?count+'/'+keys.length+' 已连接':'离线回放';
 $('health').firstElementChild.classList.toggle('ready',count===keys.length);
}
$('health').onclick=()=>{
 showModal('模型连接',Object.keys(health).map(k=>'<div class="row"><span class="dot '+(health[k]?'ready':'')+'"></span>'+esc(models[k][0])+' · '+esc(models[k][1])+' · '+(health[k]?'在线':'未连接')+'<p>'+esc(models[k][3])+'</p></div>').join('')+
 '<p class="note">实时请求通过 SSH 隧道发送至 4090 主机。耗时包含网络往返，设备和分词方式不同。离线可查看原始测试数据。</p><button class="secondary" id="refresh">重新检查</button>');
 $('refresh').onclick=async()=>{$('refresh').disabled=true;await check();if($('modal').open&&$('refresh'))$('health').click()};
};
function logo(k){
 const [name,desc,symbol]=models[k];
 const subtitle=k==='deployed'&&current?.live===false?'自训练 · 历史归档版本':desc;
 return '<div class="model"><div class="logo '+symbol+'">'+icon(symbol)+'</div><div><h3>'+esc(name)+'</h3><small>'+esc(subtitle)+'</small></div></div>';
}
function card(k,r){
 let out='<article class="panel card">'+logo(k);
 if(!r?.ok)return out+'<div class="empty '+(running?'busy':'')+'">'+(r?esc(r.error||'无有效结果'):running?'正在判别…':'等待判别')+'</div></article>';
 const p=r.probabilities, win=r.choice, route=task==='route';
 out+='<div class="score"><div><span class="label">'+(route?'路由类别':'主要意图')+'</span><span class="verdict '+(route?win:'standard')+'">'+icon(route?win:'target')+(route?win:names[win])+'</span></div><div><span class="label">置信度</span><strong>'+pct(p[win])+'</strong></div></div>';
 for(const key of Object.keys(questions[task].criteria)){
  out+='<div title="'+esc(questions[task].criteria[key])+'" class="bar '+(route?key:'standard')+(win===key?' win':'')+'"><span>'+key+'</span><div class="track"><div class="fill" style="width:'+p[key]*100+'%"></div></div><b>'+pct(p[key])+'</b></div>';
 }
 return out+'<div class="metrics"><span title="请求往返耗时">'+icon('clock')+r.ms.toFixed(1)+' ms</span><span title="模型报告的输入 token 数">'+icon('cube')+(r.tokens??'—')+' tokens</span>'+(r.truncated?'<span class="warn">已截断</span>':'')+'</div></article>';
}
function render(){
 const keys=groups[task], data=current?.res||{};
 $('results').className=task==='intent'?'two':'';
 $('results').innerHTML=keys.map(k=>card(k,data[k])).join('');
 $('source').innerHTML=(current?current.live?'<b class="live">实时判别'+(current.masked?' · 已脱敏':'')+'</b>':'<b>归档回放</b>':'')+(selected&&!current?.masked?'参考 '+esc(selected.expected):'');
 $('json').hidden=!current;
 $('replay').hidden=!selected?.res||!current?.live;
 const valid=Object.values(data).filter(r=>r.ok);
 const same=valid.length===keys.length&&valid.every(r=>r.choice===valid[0].choice);
 const info=current?.live?'耗时包含 SSH 往返。':'数据来自 归档 / eval / '+(task==='route'?'batch_route_36':'batch_intent_18')+'.json。';
 $('footnote').textContent=current?(valid.length<keys.length?'部分服务不可用，未使用历史结果填补。':same?'模型判别一致。':'模型判别存在分歧。')+info+(task==='route'&&current.live?' 实际设备和模型版本以部署配置为准。':''):'';
 $('run').disabled=running||!$('prompt').value.trim();
 $('run').lastElementChild.textContent=running?'判别中…':'开始判别';
}
function displayScan(result){
 hits=result;
 $('safeText').textContent=hits.length?'敏感词检测 · '+hits.length+' 处命中':'敏感词检测 · 未命中';
 $('safety').classList.toggle('warn',!!hits.length);
}
// Discard any late scan or model responses after an edit or sample change.
function change(row){
 const id=++version;
 clearTimeout(scanTimer);
 running=false;
 $('alert').textContent='';
 const text=$('prompt').value;
 selected=row;
 current=row?.res?{res:row.res,live:false}:null;
 $('count').textContent=Array.from(text).length.toLocaleString()+' / 20,000';
 $('quick').querySelectorAll('button').forEach(b=>b.classList.toggle('selected',b.dataset.id===row?.id));
 render();
 displayScan([]);
 if(!text.trim())return;
 $('safeText').textContent='敏感词检测中…';
 scanTimer=setTimeout(async()=>{
  try{const result=await api('scan',{task,text});if(id===version)displayScan(result.hits)}
  catch{if(id===version)$('safeText').textContent='检测失败'}
 },180);
}
function load(row){
 $('prompt').value=row?.text||'';
 $('prompt').scrollTop=0;
 change(row);
}
function safety(review=false){
 const id=version;
 showModal(review?'发送前确认':'敏感词检测', '<p class="note">本机规则检查账号、联系方式、凭据、风险词与指令干扰。命中仅作提示，无法覆盖所有敏感信息。位置按字符从 1 开始计算。</p>'+
 (hits.length?hits.slice(0,60).map(h=>'<div class="row line"><span>'+esc(h.type)+' · '+esc(h.match)+'</span><span>第 '+(h.start+1)+'–'+h.end+' 字</span></div>').join('')+(hits.length>60?'仅列出前 60 处，脱敏覆盖全部命中。':''):'<p>'+esc($('safeText').textContent)+'</p>')+
 (review?'<div class="actions confirm"><button id="mask" class="primary">脱敏后判别</button><button id="raw" class="secondary">发送原文判别</button></div>':''));
 if(review)for(const [key,mode] of [['mask','redact'],['raw','original']])$(key).onclick=()=>{$('modal').close();if(version===id)run(mode)};
}
async function run(mode){
 const text=$('prompt').value;
 if(running||!text.trim())return;
 const id=++version;
 running=true;current=null;$('alert').textContent='';render();
 try{
  const result=await api('compare',{task,text,mode});
  if(id!==version)return;
  displayScan(result.hits);
  if(result.review){current=selected?.res?{res:selected.res,live:false}:null;safety(true)}
  else{current={live:true,masked:result.masked,res:result.res};check()}
 }catch{if(id===version)$('alert').textContent='判别失败，请检查本机服务后重试。'}
 finally{if(id===version){running=false;render()}}
}
$('prompt').oninput=()=>change(null);
$('prompt').onkeydown=e=>{if((e.ctrlKey||e.metaKey)&&e.key==='Enter'){e.preventDefault();run()}};
$('run').onclick=()=>run();
$('clear').onclick=()=>{load(null);$('prompt').focus()};
$('safety').onclick=()=>safety();
$('json').onclick=()=>showModal('判别数据','<pre>'+esc(JSON.stringify({task,source:current.live?'live':'archive',sample:selected?.id,masked:current.masked,hits,results:current.res},null,2))+'</pre>');
$('replay').onclick=()=>load(selected);
$('random').onclick=()=>{const rows=tests[task].filter(r=>r.id!==selected?.id);load(rows[Math.floor(Math.random()*rows.length)])};
// The supplementary set contains inputs only. Never attach predictions by text similarity.
function library(rows,more){
 const cats=[...new Set(rows.map(r=>r.bucket))];
 showModal('样例库 · '+rows.length+' 条',(task==='route'?'<div class="tabs"><button id="base" class="'+(!more?'active':'')+'">归档对比</button><button id="extra" class="'+(more?'active':'')+'">扩展复测集</button></div>':'')+
 '<div class="tools"><input id="search" placeholder="搜索请求或编号" aria-label="搜索样例"><select id="category" aria-label="场景"><option value="">全部场景</option>'+cats.map(c=>'<option value="'+c+'">'+names[c]+'</option>').join('')+'</select>'+
 (task==='route'?'<select id="tier" aria-label="参考类别"><option value="">全部类别</option><option>fast</option><option>standard</option><option>strong</option></select>':'')+'</div><p class="note">'+(more?'来自 12 月 14 日复测包，仅加载原文与参考标签，需手动发起实时判别。':'公开演示样例只提供请求与参考档位；已配置私有归档时可回放历史结果。')+'</p><div class="list" id="list"></div>');
 function update(){
  const query=$('search').value.toLowerCase().trim(),filter=$('category').value,tier=$('tier')?.value;
  const found=rows.filter(r=>(!filter||filter===r.bucket)&&(!tier||tier===r.expected)&&(r.id+' '+r.text).toLowerCase().includes(query));
  $('list').innerHTML=found.map((r,i)=>'<button class="item" data-n="'+i+'"><span class="itemTitle">'+esc(r.id)+' · '+names[r.bucket]+'<b class="tag">'+esc(r.expected)+'</b></span><span class="excerpt">'+esc(r.text.slice(0,180))+'</span></button>').join('')||'<p class="empty">未找到匹配样例</p>';
  $('list').scrollTop=0;
  $('list').onclick=e=>{const b=e.target.closest('.item');if(b){load(found[b.dataset.n]);$('modal').close()}};
 }
 update();
 $('search').oninput=$('category').onchange=update;
 if($('tier')){
  $('tier').onchange=update;
  $('base').onclick=()=>library(tests.route,false);
  $('extra').onclick=async()=>{
   const btn=$('extra');btn.disabled=true;
   $('list').innerHTML='<p class="empty">正在加载扩展复测集…</p>';
   $('tier').disabled=$('search').disabled=$('category').disabled=true;
   try{extra??=await api('extra');if(!extra.length)throw Error();if($('modal').open&&btn===$('extra'))library(extra,true)}
   catch{btn.textContent='扩展数据不可用';$('list').textContent='请检查本地复测包，或切换到归档对比。'}
  };
 }
}
$('samples').onclick=()=>library(tests[task],false);
// Offline metrics are intentionally independent of live responses.
function report(type){
 const keys=groups[type],rows=tests[type].filter(r=>r.res);
 if(!rows.length){
  $('report').innerHTML='<div class="tabs"><button id="rRoute">路由对比</button><button id="rIntent">意图识别</button></div><p class="note">当前未配置历史评测归档。公开演示样例不含模型预测或历史准确率。</p>';
  $('rRoute').onclick=()=>report('route');$('rIntent').onclick=()=>report('intent');return;
 }
 const stats=keys.map(k=>{
  const valid=rows.filter(r=>r.res[k].ok);
  const correct=valid.filter(r=>r.res[k].choice===r.expected).length;
  const avg=valid.reduce((a,r)=>a+r.res[k].ms,0)/valid.length;
  return '<div class="panel card">'+logo(k)+'<strong>'+pct(correct/rows.length)+'</strong><span class="note">命中 '+correct+' / '+rows.length+' · 平均 '+avg.toFixed(1)+' ms</span></div>';
 }).join('');
 $('report').innerHTML='<div class="tabs"><button id="rRoute" class="'+(type==='route'?'active':'')+'">路由对比 · '+tests.route.length+'</button><button id="rIntent" class="'+(type==='intent'?'active':'')+'">意图识别 · '+tests.intent.length+'</button></div><p class="note">归档 / eval / batch_'+type+'_'+rows.length+'.json · 准确率按全部题目计算，平均耗时只统计有效响应。</p><div class="stats '+(type==='intent'?'two':'')+'">'+stats+'</div><section class="panel reportBox"><div class="line"><h2>逐题对比</h2><label><input id="diff" type="checkbox"> 仅看错判</label></div><p class="note">绿色表示与参考一致，橙色表示不一致。数据仅反映该组样例的历史表现。</p><div class="scroll"><table><thead><tr><th>题号</th><th>样例请求</th><th>参考</th>'+keys.map(k=>'<th>'+models[k][0]+'</th>').join('')+'</tr></thead><tbody>'+
 rows.map((r,i)=>'<tr><td><button data-row="'+i+'">#'+r.number+' ↗</button></td><td>'+esc(r.text)+'</td><td>'+r.expected+'</td>'+keys.map(k=>'<td class="'+(r.res[k].choice===r.expected?'correct':'wrong')+'">'+(r.res[k].choice||'—')+'</td>').join('')+'</tr>').join('')+'</tbody></table></div></section>';
 $('rRoute').onclick=()=>report('route');
 $('rIntent').onclick=()=>report('intent');
 $('diff').onchange=()=>document.querySelectorAll('tbody tr').forEach(tr=>tr.hidden=$('diff').checked&&!tr.querySelector('.wrong'));
 $('report').querySelectorAll('[data-row]').forEach(b=>b.onclick=()=>navigate(type,rows[b.dataset.row]));
}
function navigate(next,row){
 page=next;
 document.querySelectorAll('nav button').forEach(b=>b.classList.toggle('active',b.dataset.page===page));
 $('heading').textContent=titles[page][0];$('intro').textContent=titles[page][1];
 $('work').hidden=page==='report';$('report').hidden=page!=='report';
 window.scrollTo(0,0);
 if(page==='report'){report(task);return}
 const same=task===page;
 task=page;
 const presets=task==='route'?[[2,'文本翻译'],[7,'代码实现'],[14,'架构设计'],[19,'长文本'],[34,'工具调用']]:[[1,'代码解释'],[4,'故障修复'],[7,'编写测试'],[10,'功能开发']];
 $('quick').replaceChildren();
 for(const [n,title] of presets){
  const r=tests[task][n-1],b=document.createElement('button');
  if(!r)continue;
  b.textContent=task==='intent'?names[r.expected]:title;
  b.dataset.id=r.id;b.onclick=()=>load(r);$('quick').append(b);
 }
 if(tests[task].every(r=>r.bucket==='demo')){
  $('quick').replaceChildren();
  for(const r of tests[task]){const b=document.createElement('button');b.textContent=r.title;b.dataset.id=r.id;b.onclick=()=>load(r);$('quick').append(b)}
 }
 if(task==='route'){
  const b=document.createElement('button');
  b.textContent='敏感词示例';
  b.onclick=()=>{
   $('prompt').value='请把以下联系方式整理为一行，邮箱 demo@example.test，手机号 13800000000。';
   change(null);
  };
  $('quick').append(b);
 }
 if(row||!same)load(row||tests[task][task==='route'?6:0]||tests[task][0]);
 else $('quick').querySelectorAll('button').forEach(b=>b.classList.toggle('selected',b.dataset.id===selected?.id));
 check();
}
async function init(){
 const payload=await api('tests');({tests,questions}=payload);
 if(payload.deployment)models.deployed[1]='自训练 · '+payload.deployment.display_name;
 document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>navigate(b.dataset.page));
 navigate('route',tests.route[6]||tests.route[0]);
 setInterval(()=>{if(!document.hidden)check()},60000);
 setInterval(()=>{if(!document.hidden&&!$('health').querySelector('.ready'))check()},12000);
}
init().catch(()=>{$('alert').textContent='未能读取测试文件，请检查服务后刷新。'});
