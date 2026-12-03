'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { BackendProcess, parseReady, runtimeEnvironment } = require('../backend-process.cjs');

test('ready handshake identifies the spawned backend and exact loopback endpoint', () => {
  const value = { type:'ready', host:'127.0.0.1', port:48501, instance_id:'current', version:'0.2.0' };
  assert.equal(parseReady(JSON.stringify(value),'current').origin,'http://127.0.0.1:48501');
  for (const patch of [{instance_id:'other'},{host:'0.0.0.0'},{port:0},{port:'48501'},{type:'health'}]) {
    assert.throws(()=>parseReady(JSON.stringify({...value,...patch}),'current'));
  }
});
test('runtime removes Python and loader injection without modifying the host environment', () => {
  const source = { HOME:'/tmp/home', PATH:'/fake/venv/bin', PYTHONPATH:'/external', PYTHONHOME:'/external', CONDA_PREFIX:'/opt/a', DYLD_LIBRARY_PATH:'/external', ELECTRON_RUN_AS_NODE:'1' };
  const cleaned = runtimeEnvironment(source);
  assert.equal(cleaned.HOME,source.HOME);
  assert.equal(cleaned.PATH,'/usr/bin:/bin:/usr/sbin:/sbin');
  assert.equal(cleaned.PYTHONPATH,undefined);assert.equal(cleaned.CONDA_PREFIX,undefined);assert.equal(cleaned.DYLD_LIBRARY_PATH,undefined);assert.equal(cleaned.ELECTRON_RUN_AS_NODE,undefined);
  assert.equal(source.PYTHONPATH,'/external');
});
test('real child process handshakes and exits through the private control pipe with Unicode paths', async () => {
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'NFS 中文 空格 '));
  const script=path.join(root,'fake-server.cjs');
  fs.writeFileSync(script, `const args=process.argv;const id=args[args.indexOf('--instance')+1];\nconsole.log(JSON.stringify({type:'ready',host:'127.0.0.1',port:49100,instance_id:id,version:'test'}));\nprocess.stdin.on('data',data=>{if(String(data).includes('shutdown'))process.exit(0)});process.stdin.resume();`);
  const service=new BackendProcess({executable:process.execPath,prefixArgs:[script],home:root,frontend:root,timeout:2000});
  try {
    const ready=await service.start();assert.equal(ready.origin,'http://127.0.0.1:49100');assert.equal(service.exited,false);
    await service.stop();assert.equal(service.exited,true);assert.equal(service.groupAlive(),false);
  } finally { service.signal('SIGKILL');fs.rmSync(root,{recursive:true,force:true}); }
});
test('a missing executable produces an actionable start failure', async () => {
  const service=new BackendProcess({executable:'/no-such-neural-flow-backend',home:os.tmpdir(),frontend:os.tmpdir(),timeout:1000});
  await assert.rejects(service.start(),/无法启动本地服务/);await service.stop();
});
