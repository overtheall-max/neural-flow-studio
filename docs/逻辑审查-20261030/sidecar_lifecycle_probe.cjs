'use strict';
// Actual BackendProcess + source sidecar + owned real training worker.
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const assert = require('node:assert/strict');
const root = path.resolve(__dirname, '../..');
const { BackendProcess, runtimeEnvironment } = require(path.join(root, 'desktop/backend-process.cjs'));
async function until(fn, label, timeout=20000) {
  const deadline=Date.now()+timeout;
  while(Date.now()<deadline){ const value=await fn(); if(value)return value; await new Promise(r=>setTimeout(r,20)); }
  throw new Error('timeout: '+label);
}
async function request(origin, suffix, body, method) {
  const response=await fetch(origin+suffix,{method:method||(body?'POST':'GET'),headers:body?{'Content-Type':'application/json'}:{},body:body?JSON.stringify(body):undefined});
  const value=await response.json();assert.ok(response.ok,JSON.stringify(value));return value;
}
async function main(){
  const report={timestamp:new Date().toISOString(),scope:'Actual source sidecar, BackendProcess supervisor and training workers; no Electron GUI',checks:[]};
  for(const shutdown of ['command','eof']){
    const home=fs.mkdtempSync(path.join(os.tmpdir(),'NFS sidecar 审查 '));
    const config={executable:path.join(root,'.build-venv/bin/python'),prefixArgs:['-B','-m','neural_studio.desktop_entry'],home,
      frontend:path.join(root,'frontend/dist'),env:{...runtimeEnvironment(),PYTHONPATH:path.join(root,'backend')},timeout:20000};
    const logs=[];
    let service=new BackendProcess({...config,log:text=>logs.push(text)});
    try{
      const ready=await service.start(), origin=ready.origin;
      const project=await request(origin,'/api/projects',{name:'活动任务退出审查 '+shutdown,template:'regression'});
      const started=await request(origin,`/api/projects/${project.id}/runs`,{mode:'train',settings:{epochs:500,batch_size:16,record_trace:true}});
      const runPath=`/api/projects/${project.id}/runs/${started.run_id}`;
      await request(origin,runPath+'/control',{action:'pause'});
      await until(async()=>{const s=await request(origin,runPath);return s.status==='paused'&&s;},'pause');
      // Exercise normal resume and subsequent pause with genuine batch progress.
      await request(origin,runPath+'/control',{action:'resume'});
      const progressed=await until(async()=>{const s=await request(origin,runPath);return s.node_stats?.network?.processed_samples>0&&s;},'resume progress');
      await request(origin,runPath+'/control',{action:'pause'});
      await until(async()=>(await request(origin,runPath)).status==='paused','pause after progress');
      const pid=service.child.pid, start=Date.now();
      if(shutdown==='command')await service.stop();
      else {service.child.stdin.end();assert.equal(await service.waitForExit(15000),true);}
      assert.equal(service.groupAlive(),false);
      let endpointReleased=false;
      try{await fetch(origin+'/api/health',{signal:AbortSignal.timeout(1000)});}catch{endpointReleased=true;}
      assert.equal(endpointReleased,true);
      const saved=JSON.parse(fs.readFileSync(path.join(home,'projects',project.id,'runs',started.run_id,'run.json')));
      assert.equal(saved.status,'cancelled');
      const firstLogs=[...logs];
      service=new BackendProcess({...config,log:text=>logs.push(text)});
      const restarted=await service.start();
      const recovered=await request(restarted.origin,runPath);
      const history=await request(restarted.origin,`/api/projects/${project.id}/runs`);
      assert.equal(recovered.status,'cancelled');assert.equal(history.runs.length,1);
      await service.stop();
      report.checks.push({shutdown,pid,elapsed_ms:Date.now()-start,worker_processed_samples:progressed.node_stats.network.processed_samples,
        group_released:true,port_released:endpointReleased,persisted_status:saved.status,recovered_status:recovered.status,
        history_count:history.runs.length,logs:firstLogs});
    }finally{
      await service.stop().catch(()=>service.signal('SIGKILL'));
      fs.rmSync(home,{recursive:true,force:true});
    }
  }
  const destination=path.join(__dirname,'sidecar-lifecycle-evidence.json');
  fs.writeFileSync(destination,JSON.stringify(report,null,2)+'\n');
  console.log(JSON.stringify(report,null,2));
}
main().catch(error=>{console.error(error.stack);process.exitCode=1;});
