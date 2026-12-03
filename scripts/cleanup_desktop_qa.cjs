'use strict';
// Deletes only named acceptance objects whose identifiers were recorded by this run.
module.exports = function cleanup(qa) {
  const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
  const home=path.join(qa.report.runtime.userData,'studio');
  const retained=qa.report.retained_demo.id;
  const demo=JSON.parse(fs.readFileSync(path.join(home,'projects',retained,'project.json'),'utf8'));
  assert.equal(demo.name,'手写数字演示（已训练）');
  const targets=[];
  for(const project of qa.report.projects.filter(p=>p.id!==retained)) targets.push({kind:'project',id:project.id,dir:path.join(home,'projects',project.id),meta:'project.json'});
  for(const id of new Set(qa.report.modules.map(m=>m.module_id||m.id))) targets.push({kind:'module',id,dir:path.join(home,'modules',id),meta:'manifest.json'});
  for(const t of targets) {
    assert.match(t.id,/^[a-f0-9]{32}$/);
    assert.equal(fs.lstatSync(t.dir).isSymbolicLink(),false);
    const data=JSON.parse(fs.readFileSync(path.join(t.dir,t.meta),'utf8'));
    assert.equal(data.id,t.id);assert.equal(data.name.startsWith(qa.report.named_test_prefix),true);
    assert.equal(JSON.stringify(demo.graph).includes(t.id),false);
    t.name=data.name;
  }
  qa.report.cleanup={prepared_at:new Date().toISOString(),retained:{id:retained,name:demo.name,model:demo.active_model_run_id},removed:targets};qa.save();
  for(const t of targets){fs.rmSync(t.dir,{recursive:true});t.removed_at=new Date().toISOString();qa.save();}
  for(const file of ['qa-export.nfproject','qa-export.nfmodule']){const p=path.join(require('./accept_desktop.cjs').OUTPUT,file);if(fs.existsSync(p))fs.rmSync(p);}
  qa.report.completed_at=new Date().toISOString();qa.save();return qa.report.cleanup;
};
