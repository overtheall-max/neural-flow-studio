const fs=require('node:fs'),assert=require('node:assert/strict');
const{chromium}=require('/Users/burningwithmydream/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
const base='http://127.0.0.1:55210',dir=__dirname;
(async()=>{const browser=await chromium.launch({executablePath:'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',headless:true});const evidence=[];try{
 async function fixture(active=false,conflict=false){
  const page=await browser.newPage({viewport:{width:1280,height:900}});page.setDefaultTimeout(7000);
  const graph={format_version:'0.2',nodes:[{id:'input',type:'input',name:'数据入口',parameters:{},position:{x:0,y:100}},{id:'output',type:'output',name:'分类结果',parameters:{task:'classification'},position:{x:400,y:100}}],edges:[{id:'edge',source:'input',source_port:'out',target:'output',target_port:'in'}]};
  const p={id:'review-only',name:'已保存名称',revision:1,graph,settings:{epochs:1,batch_size:2,learning_rate:.01,device:'cpu',seed:1,save_model:true,record_trace:true,training_replay:true},datasets:[]};
  const catalog=[{type:'input',name:'数据入口',description:'输入',inputs:[],outputs:[{name:'out',kind:'batch'}],defaults:{}},{type:'output',name:'分类结果',description:'输出',inputs:[{name:'in',kind:'batch'}],outputs:[],defaults:{task:'classification'}}];
  const run={run_id:'completed-run',mode:'train',status:'completed',recording:true,settings:p.settings,graph,result:{},node_stats:{}};
  const live={...run,run_id:'active-run',status:'running'};
  const events=['A','B'].flatMap((id,i)=>[{seq:i*2+1,type:'sample_emitted',run_id:run.run_id,node_id:'input',sample_id:id,packet_id:'p-'+id,phase:'test',epoch:1,output_port:'out',preview:{values:[i]}},{seq:i*2+2,type:'sample_entered',run_id:run.run_id,node_id:'output',sample_id:id,packet_id:'p-'+id,phase:'test',epoch:1,input_port:'in'}]);
  const requests=[];let serverProject=structuredClone(p);if(conflict)serverProject={...serverProject,name:'另一处保存的名称',revision:2};
  await page.route('**/api/**',async route=>{const req=route.request(),u=new URL(req.url());requests.push({method:req.method(),path:u.pathname,search:u.search,body:req.postDataJSON?.()});let data;
   if(u.pathname==='/api/catalog')data={modules:catalog};
   else if(u.pathname==='/api/projects')data={projects:[]};
   else if(u.pathname.endsWith('/events')){const isLive=u.pathname.includes('active-run');const selected=events.filter(e=>e.seq>Number(u.searchParams.get('after')||0)&&(!u.searchParams.get('sample_id')||e.sample_id===u.searchParams.get('sample_id')));data={events:selected,status:isLive?'running':'completed',recording:true,gap:false,partial:false,last_seq:4,next_after:4,has_more:false};}
   else if(u.pathname.endsWith('/runs'))data={runs:active?[live,run]:[run]};
   else if(u.pathname.endsWith('/runs/completed-run'))data=run;
   else if(u.pathname.endsWith('/runs/active-run'))data=live;
   else if(u.pathname==='/api/projects/review-only'){if(req.method()==='PUT'){if(req.postDataJSON().expected_revision!==serverProject.revision){await route.fulfill({status:409,json:{detail:'项目已被另一处修改，请重新打开后保存。'}});return;}serverProject={...serverProject,...req.postDataJSON(),revision:serverProject.revision+1};}data=serverProject;}
   else data={};
   await route.fulfill({json:data});
  });
  await page.goto(base);await page.evaluate(async({p,catalog})=>{const React=(await import('/node_modules/.vite/deps/react.js')).default,DOM=(await import('/node_modules/.vite/deps/react-dom_client.js')).default,{Workspace}=await import('/src/Workspace.tsx');document.body.innerHTML='<div id="review"></div>';const root=DOM.createRoot(document.getElementById('review'));window.review={home:false};root.render(React.createElement(Workspace,{project:p,catalog,onCatalogRefresh:async()=>catalog,onMetadata:()=>{},onHome:async()=>{window.review.home=true;root.render(React.createElement('div',null,'返回首页'));}}));},{p,catalog});
  await page.getByLabel('保存并返回项目首页').waitFor();await page.waitForFunction(()=>!document.querySelector('.game-back')?.disabled);return{page,requests,server:()=>serverProject};
 }
 async function history(page){await page.getByRole('button',{name:'记录 / 结果',exact:true}).click();await page.getByRole('button',{name:'历史运行',exact:true}).click();await page.locator('.history-row').filter({hasText:'completed-ru'}).click();await page.waitForFunction(()=>document.querySelector('.game-project small')?.textContent==='历史快照');await page.waitForFunction(()=>document.querySelector('.animation-count')?.textContent.includes('2 次'));}
 {
  const{page,requests,server}=await fixture();await page.getByLabel('项目名称',{exact:true}).fill('打开历史前的未保存草稿');await history(page);await page.getByLabel('关闭对话框',{exact:true}).click();await page.getByLabel('保存并返回项目首页').click();await page.getByText('返回首页',{exact:true}).waitFor();const puts=requests.filter(r=>r.method==='PUT');assert.equal(puts.length,0);assert.equal(server().name,'已保存名称');evidence.push({id:'FE-01',finding:'dirty draft lost when returning home from historical view',reproduced:true,homeReached:await page.evaluate(()=>window.review.home),putRequests:puts.length,serverName:server().name,expectedName:'打开历史前的未保存草稿'});await page.close();
 }
 {
  const{page,requests}=await fixture();await history(page);await page.getByLabel('筛选样本编号',{exact:true}).fill('A');await page.getByRole('button',{name:'查询完整记录',exact:true}).click();await page.waitForFunction(()=>document.querySelector('.animation-count')?.textContent.includes('1 次'));await page.getByLabel('关闭对话框',{exact:true}).click();await page.locator('.sample-filter-chip').click();await page.getByRole('button',{name:'记录 / 结果',exact:true}).click();const rows=await page.locator('.event-sample').allTextContents();assert.deepEqual(rows,['A','A']);evidence.push({id:'FE-02',finding:'show all after full sample query retains only that sample',reproduced:true,transferCount:await page.locator('.animation-count').innerText(),filterValue:await page.getByLabel('筛选样本编号',{exact:true}).inputValue(),visibleSamples:rows,expectedSamples:['A','A','B','B'],sampleQueries:requests.filter(r=>r.search.includes('sample_id=')).length});await page.screenshot({path:dir+'/frontend-filter-mock.png'});await page.close();
 }
 {
  const{page}=await fixture(true);await page.getByRole('button',{name:'停止',exact:true}).waitFor();await history(page);await page.getByRole('button',{name:'退出历史画布',exact:true}).click();await page.getByLabel('关闭对话框',{exact:true}).click();const starts=page.locator('.game-start');assert.equal(await page.getByRole('button',{name:'停止',exact:true}).count(),0);assert.equal(await starts.isEnabled(),true);evidence.push({id:'FE-03',finding:'exit historical view drops active run tracking and enables new run',reproduced:true,activeRunStillRunning:true,visibleStatus:await page.locator('.game-run-status').innerText(),startEnabled:await starts.isEnabled(),stopButtons:0});await page.close();
 }
 {
  const cases=[];
  for(const payload of [{name:'external-file',file:true},{name:'plain-text',mime:'text/plain',value:'ordinary text'},{name:'invalid-module',mime:'application/neural-module',value:'garbage'},{name:'internal-library',mime:'application/neural-module',value:'1'}]){
   const{page}=await fixture();const before=await page.locator('.react-flow__node').count();await page.locator('.canvas').evaluate((canvas,payload)=>{const transfer=new DataTransfer();if(payload.file)transfer.items.add(new File(['review'],'review.txt',{type:'text/plain'}));if(payload.mime)transfer.setData(payload.mime,payload.value);const rect=canvas.getBoundingClientRect();canvas.dispatchEvent(new DragEvent('drop',{bubbles:true,cancelable:true,dataTransfer:transfer,clientX:rect.x+100,clientY:rect.y+100}));},payload);await page.waitForTimeout(80);const after=await page.locator('.react-flow__node').count();cases.push({case:payload.name,before,after,nodeTypes:await page.locator('.module-tile[data-module-type]').evaluateAll(nodes=>nodes.map(n=>n.getAttribute('data-module-type')))});await page.close();
  }
  assert.equal(cases[0].after,3);assert.equal(cases[1].after,3);assert.equal(cases[2].after,2);assert.equal(cases[3].after,3);evidence.push({id:'FE-06',finding:'external file or plain text drop adds catalog item zero',reproduced:true,cases,scope:'synthetic DOM DragEvent on real Workspace; no physical drag and no real data import'});
 }
 {
  const{page,requests}=await fixture(false,true);await page.getByLabel('项目名称',{exact:true}).fill('本地未保存草稿');await page.getByRole('button',{name:'保存',exact:true}).click();await page.locator('.canvas-notice').filter({hasText:'项目已被另一处修改'}).waitFor();await page.getByLabel('保存并返回项目首页').click();await page.waitForFunction(()=>!document.querySelector('.game-back')?.disabled);assert.equal(await page.evaluate(()=>window.review.home),false);evidence.push({id:'FE-07',finding:'save conflict instructs reopening but home transition retries stale revision and cannot leave',reproduced:true,putRequests:requests.filter(r=>r.method==='PUT').map(r=>r.body.expected_revision),homeReached:false,availableRecovery:'no explicit discard/reload conflict UI'});await page.close();
 }
 {
  const{page,requests,server}=await fixture(false,true);await page.getByLabel('项目名称',{exact:true}).fill('本地未保存草稿');await history(page);await page.waitForFunction(()=>document.querySelector('.game-run-status')?.textContent==='已完成');await page.getByRole('button',{name:'退出历史画布',exact:true}).click();await page.getByLabel('关闭对话框',{exact:true}).click();await page.getByRole('button',{name:'保存',exact:true}).click();await page.waitForFunction(()=>document.querySelector('.game-project small')?.textContent==='已保存');const puts=requests.filter(r=>r.method==='PUT');assert.equal(puts[0].body.expected_revision,2);assert.equal(server().name,'本地未保存草稿');evidence.push({id:'FE-08',finding:'history completion refresh advances optimistic revision without merging remote project edits',reproduced:true,loadedRevision:1,remoteRevision:2,saveExpectedRevision:puts[0].body.expected_revision,remoteNameBefore:'另一处保存的名称',serverNameAfter:server().name,conflictRejected:false});await page.close();
 }
 fs.writeFileSync(dir+'/frontend-state-review.json',JSON.stringify({scope:'real React Workspace in isolated browser with mocked API; no production app/data used',evidence},null,2));console.log(JSON.stringify(evidence));
}finally{await browser.close();}})().catch(error=>{console.error(error);process.exitCode=1;});
