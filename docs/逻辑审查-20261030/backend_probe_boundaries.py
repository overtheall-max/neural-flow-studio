from pathlib import Path
import sys,json,tempfile,time,io
sys.path.insert(0,str(Path.cwd()/'backend'))
import numpy as np
from fastapi.testclient import TestClient
from neural_studio.api import create_app
from neural_studio.projects import default_graph
from neural_studio.classification import classification_outputs_graph
from neural_studio.graph import validate_graph
REPORT=Path.cwd()/'docs/逻辑审查-20261030/backend-reproductions.json'
results=json.loads(REPORT.read_text());ROOT=Path(results['temporary_home'])
def log(name,**kw):
 results['cases'].append({'name':name,**kw});REPORT.write_text(json.dumps(results,ensure_ascii=False,indent=2));print(name,kw.get('confirmed'),flush=True)
def done(c,pid,rid):
 end=time.monotonic()+30
 while time.monotonic()<end:
  s=c.get(f'/api/projects/{pid}/runs/{rid}').json()
  if s['status'] in ['completed','failed','cancelled','interrupted']:return s
  time.sleep(.015)
 raise TimeoutError(rid)
def upload(c,pid,X):
 b=io.BytesIO();np.savez(b,X=np.asarray(X,dtype=np.float32),y=np.arange(len(X)),ids=np.array([f'id-{i}' for i in range(len(X))]))
 r=c.post(f'/api/projects/{pid}/datasets/upload',files=[('files',('data.npz',b.getvalue(),'application/octet-stream'))],data={'kind':'npz','options':'{}'});r.raise_for_status();return r.json()
with TestClient(create_app(ROOT/'home')) as c:
 p=c.post('/api/projects',json={'name':'Audit batch size bounds','template':'digits'}).json();pid=p['id']
 settings={'batch_size':2048,'epochs':1,'device':'cpu'}
 validation=c.post(f'/api/projects/{pid}/validate',json={'mode':'train','settings':settings})
 r=c.post(f'/api/projects/{pid}/runs',json={'mode':'train','settings':settings})
 s=done(c,pid,r.json()['run_id']) if r.status_code==201 else r.json()
 log('accepted_batch_size_exceeds_engine_limit',confirmed=validation.json().get('valid') is True and r.status_code==201 and s.get('status')=='failed',project_id=pid,validation=validation.json(),start_status=r.status_code,run_status=s.get('status'),error=s.get('error'))
 p=c.post('/api/projects',json={'name':'Audit seventeen class export','template':'blank'}).json();pid=p['id']
 g=classification_outputs_graph(default_graph(),classes=list(range(17)),preserve_output=False)
 put=c.put(f'/api/projects/{pid}',json={'graph':g});put.raise_for_status()
 publication=c.post(f'/api/projects/{pid}/modules',json={'name':'17 classes','include_weights':False})
 log('valid_seventeen_class_graph_cannot_be_published',confirmed=validate_graph(g,'run')['valid'] and publication.status_code==422,project_id=pid,graph_validation=validate_graph(g,'run'),publish_status=publication.status_code,publish_error=publication.json(),output_count=17)
 p=c.post('/api/projects',json={'name':'Audit external output backup','template':'blank'}).json();pid=p['id'];d=upload(c,pid,[[1,0],[0,1]])
 g={'format_version':'0.2','nodes':[{'id':'input','type':'input','parameters':{'run_dataset':d['id']}},{'id':'output','type':'output','parameters':{'task':'classification','adapter':'argmax','output_dir':str(ROOT/'external')}}],'edges':[{'id':'a','source':'input','source_port':'out','target':'output','target_port':'in'}]}
 c.put(f'/api/projects/{pid}',json={'graph':g}).raise_for_status();r=c.post(f'/api/projects/{pid}/runs',json={'mode':'run'});r.raise_for_status();s=done(c,pid,r.json()['run_id']);rid=s['run_id']
 original=c.get(f'/api/projects/{pid}/runs/{rid}/classification')
 export=c.get(f'/api/projects/{pid}/export');export.raise_for_status()
 restored=c.post('/api/projects/import',files={'file':('audit.nfproject',export.content,'application/zip')});restored.raise_for_status();newpid=restored.json()['id']
 history=c.get(f'/api/projects/{newpid}/runs/{rid}/classification')
 newrun=c.post(f'/api/projects/{newpid}/runs',json={'mode':'run'});newrun.raise_for_status();current=done(c,newpid,newrun.json()['run_id'])
 log('external_output_backup_has_unreadable_history',confirmed=original.status_code==200 and history.status_code==422,project_id=pid,imported_project_id=newpid,original_results=original.json()['summary'],imported_history_status=history.status_code,imported_history_error=history.json(),new_run_status=current['status'],imported_output_dir=restored.json()['graph']['nodes'][-1]['parameters']['output_dir'],scope='Known external-output omission, but history remains listed without availability marker')
 # Negative checks: imported project ownership, preserving source originals, input bindings survive.
 foreign=c.get(f'/api/projects/{pid}/runs/{current["run_id"]}')
 log('import_isolation_and_future_run',confirmed=False,covered=True,foreign_run_http_status=foreign.status_code,new_run_status=current['status'],restored_dataset_ids=[d['id'] for d in restored.json()['datasets']])
