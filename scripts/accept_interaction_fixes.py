#!/usr/bin/env python3
"""Frozen interaction acceptance, isolated data, no UI or system-setting changes."""
import argparse,json,tempfile,hashlib
from pathlib import Path
from accept_backend import Sidecar,Acceptance

def main():
 p=argparse.ArgumentParser();p.add_argument('--executable',type=Path,required=True);p.add_argument('--frontend',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--expected-version',default='0.3.2');a=p.parse_args()
 report={'status':'running','scope':'frozen HTTP and real worker','checks':[],'executable_sha256':hashlib.sha256(a.executable.read_bytes()).hexdigest()}
 with tempfile.TemporaryDirectory(prefix='nfs-interaction-fixes-') as temp:
  side=Sidecar(a.executable.resolve(),a.frontend.resolve(),Path(temp)/'home')
  try:
   api=side.start();suite=Acceptance(api,report,'cpu');health=api.json('GET','/api/health');assert health['version']==a.expected_version
   project=suite.create('十路回放验收','digits');pid=project['id'];outputs=[n for n in project['graph']['nodes'] if n['type']=='output'];assert len(outputs)==10
   assert project['settings']['training_replay'] is False
   report['checks'].append({'name':'version_default_and_ten_outputs','passed':True})
   predictions=[]
   for replay in [False,True]:
    rid=suite.run(pid,settings={'epochs':1,'training_replay':replay,'record_trace':True});state=suite.completed(pid,rid);events=suite.events(pid,rid);samples=[e for e in events if e['type'].startswith('sample_')];assert bool(samples)==replay
    pages=[api.json('GET',f'/api/projects/{pid}/runs/{rid}/classification',query={'node_id':n['id'],'limit':200}) for n in outputs]
    assert sum(page['summary']['count'] for page in pages)==200
    per_id={row['sample_id']:row['prediction'] for page in pages for row in page['samples']}
    assert len(per_id)==200
    for node,page in zip(outputs,pages):
     assert all(row['prediction']==node['parameters']['class_label'] for row in page['samples'])
     assert all(row['correct']==(row['prediction']==row['truth']) for row in page['samples'])
     wrong=api.json('GET',f'/api/projects/{pid}/runs/{rid}/classification',query={'node_id':node['id'],'incorrect_only':'true','limit':200})
     assert wrong['matched_count']==page['summary']['incorrect_count']
     assert all(row['correct'] is False and 'pixels' in row['preview'] for row in wrong['samples'])
    predictions.append(per_id)
    report['checks'].append({'name':'training_replay_'+str(replay).lower(),'passed':True,'event_count':len(events),'sample_events':len(samples),'test_count':200,'correct':sum(page['summary']['correct_count'] for page in pages)})
   assert predictions[0]==predictions[1];report['checks'].append({'name':'replay_does_not_change_predictions','passed':True})
   rid=suite.run(pid,mode='run',settings={'training_replay':False,'record_trace':False});suite.completed(pid,rid);events=suite.events(pid,rid)
   assert any(e['type']=='sample_emitted' and str(e.get('output_port','')).startswith('class_') for e in events)
   report['checks'].append({'name':'run_mode_still_traces_real_class_ports','passed':True})
   report['status']='passed'
  finally:
   report['service_exit']=side.stop();report['forced_cleanup']=side.forced_cleanup;a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps({'status':report['status'],'checks':len(report['checks'])}))
if __name__=='__main__':main()
