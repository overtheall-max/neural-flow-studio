'use strict';
const path=require('node:path');
const assert=require('node:assert/strict');
const {_electron}=require('/Users/burningwithmydream/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
const {BackendProcess,runtimeEnvironment}=require('../desktop/backend-process.cjs');
const installed='/Applications/Neural Flow Studio.app/Contents';
let lockOwner;
module.exports={
  async lockFailure(qa){
    const start=Date.now();const home=path.join(qa.report.runtime.userData,'studio');
    lockOwner=new BackendProcess({executable:installed+'/Resources/backend-runtime/neural-studio-backend',home,frontend:installed+'/Resources/frontend/dist',timeout:15000});
    const ready=await lockOwner.start();
    qa.report.startup_lock_owner={pid:lockOwner.child.pid,home,origin:ready.origin};qa.save();
    qa.app=await _electron.launch({executablePath:installed+'/MacOS/Neural Flow Studio',env:runtimeEnvironment(),timeout:15000});
    qa.page=await qa.app.firstWindow({timeout:10000});qa.page.setDefaultTimeout(10000);
    await qa.page.getByRole('heading',{name:'无法启动本机工作台',exact:true}).waitFor({timeout:Math.max(1000,30000-(Date.now()-start))});
    const text=await qa.page.locator('body').innerText();
    assert.ok(qa.page.url().startsWith('file:'));await qa.page.getByRole('button',{name:'重新启动服务',exact:true}).waitFor();
    await qa.shot('09-startup-lock-failure');
    qa.check('startup_lock_failure_html','passed',{elapsed_ms:Date.now()-start,url:qa.page.url(),text,lock_owner:qa.report.startup_lock_owner});return {text,elapsed_ms:Date.now()-start};
  },
  async retry(qa){
    assert.ok(lockOwner);await lockOwner.stop();
    qa.report.startup_lock_owner.released=true;qa.save();
    await qa.page.getByRole('button',{name:'重新启动服务',exact:true}).click();
    await qa.page.getByRole('heading',{name:'神经网络工作台',exact:true}).waitFor({timeout:30000});
    await qa.page.getByRole('button',{name:/手写数字演示（已训练）/}).waitFor();
    await qa.shot('10-retry-recovered-home');
    qa.check('startup_retry_html','passed',{origin:await qa.currentOrigin(),demo_preserved:true,lock_owner_released:!lockOwner.groupAlive()});return await qa.normalQuit();
  },
  async release(){if(lockOwner)await lockOwner.stop();}
  ,cleanupNative(qa,projectId,moduleId){
    const fs=require('node:fs');const home=path.join(qa.report.runtime.userData,'studio');
    const targets=[{kind:'project',id:projectId,dir:path.join(home,'projects',projectId),file:'project.json',name:'桌面验收-20261030-重启保留未保存'},
      {kind:'module',id:moduleId,dir:path.join(home,'modules',moduleId),file:'manifest.json',name:'桌面验收-20261030-原生模块'}];
    const demo=JSON.parse(fs.readFileSync(path.join(home,'projects',qa.report.retained_demo.id,'project.json'),'utf8'));
    assert.equal(demo.active_model_run_id,qa.report.retained_demo.run_id);
    for(const target of targets){assert.match(target.id,/^[a-f0-9]{32}$/);assert.equal(fs.lstatSync(target.dir).isSymbolicLink(),false);const metadata=JSON.parse(fs.readFileSync(path.join(target.dir,target.file),'utf8'));assert.equal(metadata.id,target.id);assert.equal(metadata.name,target.name);assert.equal(JSON.stringify(demo.graph).includes(target.id),false);}
    qa.report.native_cleanup={prepared_at:new Date().toISOString(),targets};qa.save();
    for(const target of targets){fs.rmSync(target.dir,{recursive:true});target.removed_at=new Date().toISOString();qa.save();}
    return qa.report.native_cleanup;
  }
};
