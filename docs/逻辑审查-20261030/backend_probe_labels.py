from pathlib import Path
import sys,json,time,io,copy
sys.path.insert(0,str(Path.cwd()/'backend'))
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
from neural_studio.api import create_app
from neural_studio.projects import default_graph
from neural_studio.classification import classification_outputs_graph
REPORT=Path.cwd()/'docs/逻辑审查-20261030/backend-reproductions.json'; results=json.loads(REPORT.read_text());ROOT=Path(results['temporary_home'])
def log(name,**kw):
 results['cases'].append({'name':name,**kw});REPORT.write_text(json.dumps(results,ensure_ascii=False,indent=2));print(name,kw.get('confirmed'),flush=True)
def done(c,pid,rid):
 end=time.monotonic()+40
 while time.monotonic()<end:
  s=c.get(f'/api/projects/{pid}/runs/{rid}').json()
  if s['status'] in ['completed','failed','cancelled','interrupted']:return s
  time.sleep(.015)
 raise TimeoutError(rid)
def run(c,pid,g,mode,**settings):
 r=c.post(f'/api/projects/{pid}/runs',json={'mode':mode,'graph':g,'settings':{'device':'cpu','training_replay':False,**settings}});r.raise_for_status();return done(c,pid,r.json()['run_id'])
with TestClient(create_app(ROOT/'home')) as c:
 p=c.post('/api/projects',json={'name':'Audit string class mapping','template':'blank'}).json();pid=p['id']
 b=io.BytesIO();np.savez(b,X=np.array([[-2],[-1],[1],[2]]*8,dtype=np.float32),y=np.array(['cat','cat','dog','dog']*8))
 d=c.post(f'/api/projects/{pid}/datasets/upload',files=[('files',('strings.npz',b.getvalue(),'application/octet-stream'))],data={'kind':'npz','options':'{}'}).json()
 g=default_graph();g['nodes'][0]['parameters'].update(train_dataset=d['id'],run_dataset=d['id'])
 trained=run(c,pid,g,'train',epochs=12,batch_size=32,learning_rate=.03)
 variants={}
 for adapter in ['identity','softmax','argmax']:
  g['nodes'][-1]['parameters']['adapter']=adapter
  s=run(c,pid,g,'run')
  rows=[json.loads(line) for output in s['result']['outputs'] for line in c.get(f'/api/projects/{pid}/file',params={'path':output['path']}).text.splitlines()]
  variants[adapter]={'status':s['status'],'run_id':s['run_id'],'predictions':sorted(set(r['prediction'] for r in rows)),'truths':sorted(set(r['truth'] for r in rows)),'correct':sum(r['correct'] for r in rows),'total':len(rows)}
 g['nodes'][-1]['parameters']['adapter']='identity'
 g=classification_outputs_graph(g,classes=['cat','dog'],preserve_output=False)
 g['nodes'].append({'id':'adapt','type':'adapt','parameters':{'task':'classification','adapter':'softmax'}})
 edge=next(e for e in g['edges'] if e['source']=='network'); edge['source']='adapt'
 g['edges'].append({'id':'net-to-adapt','source':'network','source_port':'out','target':'adapt','target_port':'in'})
 r=run(c,pid,g,'run')
 log('string_labels_adapter_and_route',confirmed=variants['identity']['correct']==32 and variants['softmax']['correct']==variants['argmax']['correct']==0 and r['status']=='failed',project_id=pid,variants=variants,route_run_id=r['run_id'],route_status=r['status'],route_error=r['error'])
 # Normal user image folders named 0 and 1 yield string labels, unlike numeric digits demo.
 p=c.post('/api/projects',json={'name':'Audit user digit images','template':'digits'}).json();pid=p['id'];folder=ROOT/'user-digit-images'
 for label in ['0','1']:
  (folder/label).mkdir(parents=True,exist_ok=True)
  for i in range(4):Image.fromarray(np.full((8,8),20+int(label)*180+i,dtype=np.uint8)).save(folder/label/f'{i}.png')
 d=c.post(f'/api/projects/{pid}/datasets/import-path',json={'path':str(folder),'kind':'image_folder','options':{'size':[8,8],'channels':1,'labels_mode':'folders'}});d.raise_for_status();d=d.json()
 g=copy.deepcopy(p['graph']);inp=next(n for n in g['nodes'] if n['type']=='input');inp['parameters'].update(train_dataset=d['id'],validation_dataset=None,test_dataset=None,run_dataset=d['id'])
 v=c.post(f'/api/projects/{pid}/validate',json={'mode':'train','graph':g}).json();s=run(c,pid,g,'train',epochs=1,batch_size=8)
 preview=c.get(f'/api/projects/{pid}/datasets/{d["id"]}/preview').json()
 log('numeric_digit_folder_labels_do_not_match_template_routes',confirmed=v['valid'] and s['status']=='failed' and '预测类别未列入' in s['error'],project_id=pid,run_id=s['run_id'],validation=v,dataset_labels=preview['labels'],route_classes=next(n['parameters']['classes'] for n in g['nodes'] if n['type']=='route'),status=s['status'],error=s['error'])
