'use strict';
// Invoked only by accept_wifi_offline.py while a separate restore guard is active.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {DesktopAcceptance}=require('./accept_desktop.cjs');
const root=path.resolve(__dirname,'..');
const output=path.join(root,'build/qa/offline-window');
const reportFile=path.join(root,'docs/技术方案/整App离线窗口验收.json');
fs.mkdirSync(output,{recursive:true});
const qa=new DesktopAcceptance();
qa.report.scope='Installed App cold start and real GUI training while physical Wi-Fi is disabled';
qa.report.named_test_prefix='离线整App验收-20261030';
qa.save=()=>fs.writeFileSync(reportFile,JSON.stringify(qa.report,null,2)+'\n');
qa.shot=async name=>{const p=path.join(output,name+'.png');await qa.page.screenshot({path:p,fullPage:true});qa.report.screenshots.push(p);qa.save();return p;};
let project,completed=false;
process.on('SIGTERM',()=>{
  qa.report.interrupted=true;qa.save();process.exitCode=1;
  if(qa.app&&qa.app.process().exitCode===null)qa.app.process().kill('SIGTERM');
});
async function main(){
  try{
    await qa.launch('/Applications/Neural Flow Studio.app/Contents/MacOS/Neural Flow Studio');
    qa.report.security=await qa.app.evaluate(({BrowserWindow})=>BrowserWindow.getAllWindows()[0].webContents.getLastWebPreferences());
    assert.equal(qa.report.security.sandbox,true);
    assert.equal(qa.report.security.contextIsolation,true);
    assert.equal(qa.report.security.nodeIntegration,false);
    project=await qa.newProject('digits','本地数据');
    const run=await qa.trainDigits(project.id);
    const deadline=Date.now()+20000;
    for(;;){
      const status=await qa.runStatus(project.id,run.run_id);
      if(status.status==='completed')break;
      assert.ok(!['failed','cancelled','interrupted'].includes(status.status),JSON.stringify(status));
      assert.ok(Date.now()<deadline,'Training deadline');
      await new Promise(r=>setTimeout(r,200));
    }
    await qa.finishTraining(project.id,run.run_id);
    await qa.home();
    completed=true;
  }catch(error){qa.report.error=error.stack||String(error);throw error;}
  finally{
    if(qa.app&&qa.app.process().exitCode===null){
      for(const run of qa.report.runs){
        try{await fetch((await qa.currentOrigin())+`/api/projects/${run.project_id}/runs/${run.run_id}/control`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({action:'cancel'}),signal:AbortSignal.timeout(1000)});}catch{}
      }
      try{await qa.normalQuit();}catch(error){
        qa.report.quit_error=String(error);
        if(qa.app.process().exitCode===null)qa.app.process().kill('SIGTERM');
      }
    }
    if(project&&qa.report.runtime){
      const p=path.join(qa.report.runtime.userData,'studio/projects',project.id);
      const meta=JSON.parse(fs.readFileSync(path.join(p,'project.json'),'utf8'));
      assert.equal(meta.id,project.id);assert.ok(meta.name.startsWith(qa.report.named_test_prefix));
      assert.equal(fs.lstatSync(p).isSymbolicLink(),false);
      fs.rmSync(p,{recursive:true});qa.report.cleaned_project_id=project.id;
    }
    qa.report.status=completed&&!qa.report.interrupted?'passed':'failed';qa.report.completed_at=new Date().toISOString();qa.save();
  }
}
main().catch(error=>{console.error(error.stack||error);process.exitCode=1;});
