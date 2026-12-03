'use strict';
// Interactive acceptance harness. Native save dialogs are completed through CUA,
// never stubbed or replaced by a DownloadItem save path.
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const { execFileSync, spawn } = require('node:child_process');
const { _electron } = require('/Users/burningwithmydream/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
const ROOT = path.resolve(__dirname, '..');
const OUTPUT = path.join(ROOT, 'build/qa/gui');
const REPORT = path.join(ROOT, 'docs/技术方案/成品GUI验收.json');
const delay = ms => new Promise(resolve => setTimeout(resolve, ms));
const processTable = () => execFileSync('/bin/ps', ['-axo','pid=,ppid=,pgid=,command='], {encoding:'utf8'}).split('\n').map(line=>{
  const m=line.match(/^\s*(\d+)\s+(\d+)\s+(\d+)\s+(.*)$/);return m?{pid:Number(m[1]),ppid:Number(m[2]),pgid:Number(m[3]),command:m[4]}:null;
}).filter(Boolean);
class DesktopAcceptance {
  constructor() {
    fs.mkdirSync(OUTPUT, { recursive: true });
    this.report = { started_at: new Date().toISOString(), scope: 'installed packaged App GUI', app: null,
      named_test_prefix: '桌面验收-20261029', projects: [], runs: [], modules: [], checks: [], screenshots: [],
      native_dialogs: [], console_errors: [], app_errors: [], evidence_limits: [], changes: 'Only named QA projects are created. No product code edits.' };
    this.app = null; this.page = null; this.nativeDownload = null;
  }
  save() { fs.writeFileSync(REPORT, JSON.stringify(this.report, null, 2)+'\n'); }
  check(name, status, details={}) { this.report.checks.push({name,status,time:new Date().toISOString(),...details});this.save();return details; }
  async launch(executablePath) {
    this.report.app = executablePath;
    const env={...process.env}; delete env.ELECTRON_RUN_AS_NODE; delete env.PYTHONPATH; delete env.PYTHONHOME;
    this.app = await _electron.launch({ executablePath, env, timeout:60000 });
    this.page = await this.app.firstWindow({timeout:60000});
    this.page.setDefaultTimeout(20000);
    this.page.on('console',m=>{if(m.type()==='error'){this.report.console_errors.push(m.text());this.save();}});
    this.page.on('pageerror',e=>{this.report.app_errors.push(e.message);this.save();});
    await this.page.waitForURL(/^http:\/\/127\.0\.0\.1:\d+\/$/,{timeout:60000});
    await this.page.getByRole('heading',{name:'神经网络工作台',exact:true}).waitFor();
    this.origin=new URL(this.page.url()).origin;
    this.report.initial_origin=this.origin;
    this.report.electron_pid=this.app.process().pid;
    const context = await this.app.evaluate(({app,BrowserWindow})=>({isPackaged:app.isPackaged,
      version:app.getVersion(), appPath:app.getAppPath(), exe:app.getPath('exe'), userData:app.getPath('userData'), logs:app.getPath('logs'), windows:BrowserWindow.getAllWindows().length}));
    assert.equal(context.isPackaged,true);
    this.report.runtime=context;
    this.report.initial_processes=processTable().filter(p=>p.pid===this.app.process().pid||p.ppid===this.app.process().pid);
    this.check('installed_app_home','passed',{url:this.page.url(),runtime:context});
    await this.shot('01-home');
    return context;
  }
  async shot(name) {
    const output=path.join(OUTPUT,name+'.png');
    await this.page.screenshot({path:output,fullPage:true});
    this.report.screenshots.push(output);this.save();return output;
  }
  async currentOrigin() {
    const value=await this.page.evaluate(()=>window.neuralDesktop?.currentBackend());
    return value?.origin || new URL(this.page.url()).origin;
  }
  async getProject(id) {
    const response=await this.page.request.get((await this.currentOrigin())+'/api/projects/'+id);
    assert.equal(response.ok(),true);return response.json();
  }
  async newProject(template,suffix) {
    const name=this.report.named_test_prefix+'-'+suffix;
    await this.page.getByRole('button',{name:'＋ 新建项目',exact:true}).click();
    await this.page.getByLabel('项目名称',{exact:true}).fill(name);
    if(template==='digits')await this.page.getByRole('button',{name:/手写数字.*真实/}).click();
    if(template==='regression')await this.page.getByRole('button',{name:/数值回归.*明确/}).click();
    const response=this.page.waitForResponse(r=>new URL(r.url()).pathname==='/api/projects'&&r.request().method()==='POST');
    await this.page.getByRole('button',{name:'创建并进入画布',exact:true}).click();
    const project=await(await response).json();
    assert.ok(project.id);
    this.report.projects.push({id:project.id,name:project.name,template,role:suffix});this.save();
    await this.page.getByLabel('项目名称',{exact:true}).waitFor();
    await this.page.getByRole('button',{name:'保存项目',exact:true}).waitFor({state:'visible'});
    await this.page.waitForFunction(()=>!document.querySelector('.project-actions button')?.disabled);
    this.check('create_'+suffix,'passed',{project_id:project.id,template});return project;
  }
  async home() { await this.page.getByTitle('保存并返回项目首页',{exact:true}).click();await this.page.getByRole('heading',{name:'神经网络工作台',exact:true}).waitFor(); }
  async openProject(name) {await this.page.getByRole('button',{name:new RegExp(name)}).click();await this.page.getByLabel('项目名称',{exact:true}).waitFor();await this.page.waitForFunction(()=>!document.querySelector('.project-actions button')?.disabled);}
  async missingData() {
    await this.page.getByRole('button',{name:'检查项目',exact:true}).click();
    await this.page.locator('.statusbar.error').waitFor();
    const detail=await this.page.locator('.statusbar').innerText();
    const invalid=await this.page.locator('.studio-node').evaluateAll(nodes=>nodes.map(x=>({className:x.className,text:x.textContent}))).catch(()=>[]);
    await this.shot('02-missing-data');
    this.check('missing_data_feedback','passed',{detail,nodes:invalid});return detail;
  }
  async saveAndReopen(id) {
    const updated=this.report.named_test_prefix+'-空白-已保存';
    await this.page.getByLabel('项目名称',{exact:true}).fill(updated);
    await this.page.getByRole('button',{name:'保存项目',exact:true}).click();
    await this.page.locator('.statusbar').filter({hasText:'项目已保存。数据、设置与结果目录保持项目隔离。'}).waitFor();
    await this.home();await this.openProject(updated);
    assert.equal(await this.page.getByLabel('项目名称',{exact:true}).inputValue(),updated);
    const saved=await this.getProject(id);assert.equal(saved.name,updated);
    this.check('save_and_reopen','passed',{project_id:id,name:updated});return updated;
  }
  async trainDigits(projectId) {
    await this.page.getByRole('button',{name:'训练设置',exact:true}).click();
    await this.page.getByLabel('训练轮数',{exact:true}).fill('3');
    await this.page.getByLabel('批次大小',{exact:true}).fill('64');
    await this.page.getByLabel('学习率',{exact:true}).fill('0.01');
    await this.page.getByLabel(/执行设备/).selectOption('cpu');
    await this.page.getByLabel('保存轨迹',{exact:true}).check();
    const response=this.page.waitForResponse(r=>new URL(r.url()).pathname===`/api/projects/${projectId}/runs`&&r.request().method()==='POST');
    await this.page.getByRole('button',{name:/开始训练/}).click();
    const run=await(await response).json();assert.ok(run.run_id);
    this.report.runs.push({project_id:projectId,run_id:run.run_id,kind:'digits-ui',settings:{epochs:3,batch_size:64,learning_rate:0.01,device:'cpu',record_trace:true}});this.save();return run;
  }
  async runStatus(projectId,runId) {
    const response=await this.page.request.get((await this.currentOrigin())+`/api/projects/${projectId}/runs/${runId}`);
    const run=await response.json();
    return run;
  }
  async finishTraining(projectId,runId) {
    const run=await this.runStatus(projectId,runId);assert.equal(run.status,'completed',JSON.stringify(run.error));
    await this.page.locator('.run-badge.status-completed').waitFor();
    await this.page.getByRole('button',{name:'训练指标',exact:true}).click();
    await this.page.locator('.metric-summary').waitFor();
    const metrics=await this.page.locator('.metric-summary').innerText();
    await this.shot('03-digits-metrics');
    this.check('real_digits_training','passed',{project_id:projectId,run_id:runId,metrics:run.metrics||run.result?.metrics,visible_metrics:metrics,saved_model:run.result?.model_saved});
    await this.page.getByRole('button',{name:/^样本轨迹/}).click();
    const pause=this.page.getByRole('button',{name:'Ⅱ 暂停回放',exact:true});if(await pause.count())await pause.click();
    const first=await this.page.getByLabel('事件回放进度',{exact:true}).inputValue();
    await this.page.getByRole('button',{name:'下一事件',exact:true}).click();
    const second=await this.page.getByLabel('事件回放进度',{exact:true}).inputValue();
    await this.page.getByRole('button',{name:'▶ 播放轨迹',exact:true}).click();
    await delay(900);
    const third=await this.page.getByLabel('事件回放进度',{exact:true}).inputValue();
    await this.page.getByRole('button',{name:'Ⅱ 暂停回放',exact:true}).click();
    assert.notEqual(first,second);assert.notEqual(second,third);
    await this.shot('04-trace-playback');
    this.check('trace_playback_advances','passed',{progress:[first,second,third],visible_rows:await this.page.locator('.event-row').count()});
    return run;
  }
  async beginExport(kind) {
    this.nativeDownload={kind,started_at:new Date().toISOString(),status:'waiting_native_dialog'};
    this.report.native_dialogs.push(this.nativeDownload);this.save();
    if(kind==='project')await this.page.getByRole('button',{name:'导出项目',exact:true}).click();
    else if(kind==='module')await this.page.getByRole('button',{name:'下载模块文件',exact:true}).click();
    else if(kind==='code')await this.page.getByRole('button',{name:'下载 Python 代码',exact:true}).click();
    return {kind,state:'native save dialog should be inspected with CUA'};
  }
  async finishNativeExport(savedPath,cuaEvidence) {
    // Electron's internal-browser-default preserves NSSavePanel but does not
    // deliver a Playwright download artifact. Verify its real file and app log.
    const start=Date.parse(this.nativeDownload.started_at);let completion;
    for(let n=0;n<100&&!completion;n++){
      const log=fs.readFileSync(path.join(this.report.runtime.logs,'desktop.log'),'utf8');
      completion=log.split('\n').find(line=>line.includes('导出 ')&&line.endsWith('：completed')&&Date.parse(line.slice(0,24))>=start);
      if(!completion)await delay(100);
    }
    assert.ok(completion,'App must report a completed native download');
    assert.equal(fs.existsSync(savedPath),true);assert.ok(fs.statSync(savedPath).size>0);
    assert.ok(fs.statSync(savedPath).mtimeMs>=start-1000);
    Object.assign(this.nativeDownload,{status:'passed',saved_path:savedPath,bytes:fs.statSync(savedPath).size,completion_log:completion,native_ui_evidence:cuaEvidence});
    this.save();return this.nativeDownload;
  }
  async publishModule(name) {
    await this.page.getByRole('button',{name:'封装为模块',exact:true}).click();
    await this.page.getByLabel('模块名称',{exact:true}).last().fill(name);
    const response=this.page.waitForResponse(r=>new URL(r.url()).pathname.endsWith('/modules')&&r.request().method()==='POST');
    await this.page.getByRole('button',{name:'保存到模块库',exact:true}).click();
    const module=await(await response).json();this.report.modules.push(module);this.save();
    await this.page.getByRole('button',{name:'下载模块文件',exact:true}).waitFor();return module;
  }
  async openCode() {await this.page.getByRole('button',{name:'执行代码',exact:true}).click();await this.page.getByRole('button',{name:'下载 Python 代码',exact:true}).waitFor();}
  async importProject(file) {
    const response=this.page.waitForResponse(r=>new URL(r.url()).pathname==='/api/projects/import'&&r.request().method()==='POST');
    await this.page.locator('input[type=file][accept=".nfproject,.zip"]').setInputFiles(file);
    const project=await(await response).json();assert.ok(project.id);
    this.report.projects.push({id:project.id,name:project.name,role:'imported-export'});this.save();
    await this.page.getByLabel('项目名称',{exact:true}).waitFor();
    this.check('project_import_ui','passed',{project_id:project.id,file});return project;
  }
  async importModule(file) {
    const response=this.page.waitForResponse(r=>new URL(r.url()).pathname==='/api/modules/import'&&r.request().method()==='POST');
    await this.page.locator('input[type=file][accept=".nfmodule,.zip"]').setInputFiles(file);
    const result=await(await response).json();this.report.modules.push({...result,role:'imported-export'});this.save();
    await this.page.locator('.statusbar').filter({hasText:'已导入模块'}).waitFor();
    this.check('module_import_ui','passed',{module:result,file});return result;
  }
  async singleInstance(executablePath) {
    const before=await this.currentOrigin();const env={...process.env};delete env.ELECTRON_RUN_AS_NODE;
    const second=spawn(executablePath,[],{env,stdio:['ignore','pipe','pipe']});
    const result=await new Promise((resolve,reject)=>{const timer=setTimeout(()=>reject(new Error('Second instance did not exit within 15s')),15000);second.once('exit',(code,signal)=>{clearTimeout(timer);resolve({pid:second.pid,code,signal});});second.once('error',reject);});
    assert.equal(result.code,0);assert.equal(await this.currentOrigin(),before);
    const windows=await this.app.evaluate(({BrowserWindow})=>BrowserWindow.getAllWindows().length);assert.equal(windows,1);
    this.check('single_instance','passed',{...result,windows,origin:before});return result;
  }
  backendProcesses() {return processTable().filter(p=>p.ppid===this.app.process().pid&&p.command.includes('/backend-runtime/neural-studio-backend')&&p.command.includes(' --serve '));}
  async injectBackendFailure() {
    const processes=this.backendProcesses();assert.equal(processes.length,1,'Must identify exactly this App backend');
    this.report.backend_fault={backend:processes[0],origin:await this.currentOrigin(),document_url:this.page.url(),unsaved_name:await this.page.getByLabel('项目名称',{exact:true}).inputValue(),time:new Date().toISOString()};this.save();
    process.kill(processes[0].pid,'SIGKILL');return this.report.backend_fault;
  }
  async verifyBackendRecovery() {
    const before=this.report.backend_fault;const origin=await this.currentOrigin();
    assert.notEqual(origin,before.origin);assert.equal(this.page.url(),before.document_url);
    assert.equal(await this.page.getByLabel('项目名称',{exact:true}).inputValue(),before.unsaved_name);
    await this.page.getByRole('button',{name:'保存项目',exact:true}).click();
    await this.page.locator('.statusbar').filter({hasText:'项目已保存。数据、设置与结果目录保持项目隔离。'}).waitFor();
    await this.shot('08-backend-recovered');
    this.check('backend_restart_preserves_canvas','passed',{old_origin:before.origin,new_origin:origin,document_url:this.page.url(),unsaved_name:before.unsaved_name,backend_processes:this.backendProcesses()});
    return origin;
  }
  async normalQuit() {
    const origin=await this.currentOrigin();const pid=this.app.process().pid;
    const backends=this.backendProcesses();const table=processTable();const owned=table.filter(p=>p.pid===pid||backends.some(b=>b.pgid===p.pgid));
    const closed=this.app.waitForEvent('close',{timeout:45000});
    await this.app.evaluate(({Menu})=>Menu.getApplicationMenu().items[0].submenu.items.find(x=>x.label==='退出 Neural Flow Studio').click());
    await closed;
    let portClosed=false;try{await fetch(origin+'/api/health',{signal:AbortSignal.timeout(1500)});}catch{portClosed=true;}
    assert.equal(portClosed,true);
    const after=processTable();const left=after.filter(p=>owned.some(o=>o.pid===p.pid));assert.deepEqual(left,[]);
    this.check('normal_quit_releases_service','passed',{electron_pid:pid,origin,port_closed:portClosed,owned_processes_before:owned,surviving_owned_processes:left});return {pid,origin};
  }
}
module.exports={DesktopAcceptance,OUTPUT,REPORT};
if(require.main===module){console.error('Import DesktopAcceptance from a persistent Node session. Launch only after the installed App path is confirmed.');}
