from pathlib import Path
import sys,tempfile,json,time,copy,io
sys.path.insert(0,str(Path.cwd()/'backend'))
import numpy as np
from fastapi.testclient import TestClient
from neural_studio.api import create_app
from neural_studio.projects import default_graph
ROOT=Path(tempfile.mkdtemp(prefix='nfs-backend-audit-',dir='/private/tmp'))
REPORT=Path.cwd()/'docs/逻辑审查-20261030/backend-reproductions.json'
results={'temporary_home':str(ROOT),'production_modified':False,'cases':[]}
def log(name,**kw):
 results['cases'].append({'name':name,**kw});REPORT.write_text(json.dumps(results,ensure_ascii=False,indent=2));print(name,kw.get('confirmed'),flush=True)
def getdone(c,pid,rid,timeout=40):
 until=time.monotonic()+timeout
 while time.monotonic()<until:
  r=c.get(f'/api/projects/{pid}/runs/{rid}').json()
  if r['status'] in ['completed','failed','cancelled','interrupted']:return r
  time.sleep(.015)
 raise TimeoutError(rid)
def upload(c,pid,name,X,y=None):
 buff=io.BytesIO();np.savez(buff,X=np.asarray(X,dtype=np.float32),ids=np.array([f'id-{i}' for i in range(len(X))]),**({'y':np.asarray(y)} if y is not None else {}))
 r=c.post(f'/api/projects/{pid}/datasets/upload',files=[('files',(name+'.npz',buff.getvalue(),'application/octet-stream'))],data={'kind':'npz','options':'{}'});r.raise_for_status();return r.json()
def run(c,pid,graph,settings,mode='train'):
 r=c.post(f'/api/projects/{pid}/runs',json={'mode':mode,'graph':graph,'settings':settings});
 if r.status_code>=400: print(r.text,flush=True)
 r.raise_for_status();return getdone(c,pid,r.json()['run_id'])
def rows(c,pid,state,node=None):
 return [json.loads(line) for output in state['result']['outputs'] if node is None or output['node_id']==node for line in c.get(f'/api/projects/{pid}/file',params={'path':output['path']}).text.splitlines()]
with TestClient(create_app(ROOT/'home')) as c:
 # Same-source train/validation is blocked for single, but accepted for multiple/combined.
 p=c.post('/api/projects',json={'name':'Audit split isolation','template':'blank'}).json();pid=p['id']
 a=upload(c,pid,'left',[[0],[1],[2],[3]],[0,2,4,6]);b=upload(c,pid,'right',[[1],[1],[1],[1]]);bv=upload(c,pid,'right_val',[[2],[2],[2],[2]])
 g=default_graph('regression');g['nodes'][0]['parameters']={'input_mode':'combined','sources':[{'port':'left','train_dataset':a['id'],'validation_dataset':a['id']},{'port':'right','train_dataset':b['id'],'validation_dataset':bv['id']}]}
 v=c.post(f'/api/projects/{pid}/validate',json={'mode':'train','graph':g}).json()
 log('multi_input_split_reuse_rejected',confirmed=False,covered=True,validation=v,actual='Validation rejects reuse in every named source')
 # Probability adaptation maps original labels [10,20] into indices [0,1].
 p=c.post('/api/projects',json={'name':'Audit output class mapping','template':'blank'}).json();pid=p['id']
 X=np.array([[-2],[-1],[1],[2]]*8,dtype=np.float32);y=np.array([10,10,20,20]*8)
 d=upload(c,pid,'labels',X,y);g=default_graph();g['nodes'][0]['parameters'].update(train_dataset=d['id'],run_dataset=d['id'])
 g['nodes'][-1]['parameters']['adapter']='softmax'
 s=run(c,pid,g,{'epochs':12,'device':'cpu','learning_rate':.03,'batch_size':32,'training_replay':False})
 last=[r for r in rows(c,pid,s) if r['epoch']==12]
 log('softmax_output_loses_nonzero_class_labels',confirmed=s['status']=='completed' and set(r['prediction'] for r in last)<=set([0,1]) and not any(r['correct'] for r in last),project_id=pid,run_id=s['run_id'],network_metric=s['result']['metrics']['train'],output_last_summary=s['result']['outputs'][-1],sample_rows=last[:4])
 # Stop after real output has been produced, without deleting its files.
 p=c.post('/api/projects',json={'name':'Audit cancel results','template':'digits'}).json();pid=p['id']
 r=c.post(f'/api/projects/{pid}/runs',json={'mode':'train','settings':{'epochs':500,'batch_size':32,'device':'cpu','training_replay':False}});r.raise_for_status();rid=r.json()['run_id']
 until=time.monotonic()+30
 before={}
 while time.monotonic()<until:
  before=c.get(f'/api/projects/{pid}/runs/{rid}').json()
  if sum(v.get('output_summary',{}).get('count',0) for v in before.get('node_stats',{}).values())>=32:break
  time.sleep(.01)
 control=c.post(f'/api/projects/{pid}/runs/{rid}/control',json={'action':'cancel'})
 s=getdone(c,pid,rid);time.sleep(.15);s=c.get(f'/api/projects/{pid}/runs/{rid}').json()
 result_file=ROOT/'home'/'projects'/pid/'runs'/rid/'result.json'
 saved=json.loads(result_file.read_text()) if result_file.exists() else {}
 page=c.get(f'/api/projects/{pid}/runs/{rid}/classification').json()
 log('cancelled_outputs_not_available_in_results_api',confirmed=s['status']=='cancelled' and bool(saved.get('outputs')) and s['result'] is None and page['summary']['count']==0,project_id=pid,run_id=rid,status=s['status'],api_result=s['result'],saved_output_rows=sum(x['count'] for x in saved.get('outputs',[])),api_classification=page,control_status=control.status_code)
print(REPORT,flush=True)
