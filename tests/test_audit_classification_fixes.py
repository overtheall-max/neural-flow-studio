"""Regression coverage for audited label meaning and accepted single-step requests."""
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import signal
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from neural_studio.api import create_app
from neural_studio.catalog import node_parameters
from neural_studio.classification import classification_outputs_graph, route_label_key
from neural_studio.engine import Batch, Cancelled, ExecutionContext, combine_batches, execute
from neural_studio.graph import validate_graph
from neural_studio.projects import default_graph, atomic_json


def output_rows(root, result):
    return [json.loads(line) for record in result['outputs'] for line in (root/record['path']).read_text().splitlines()]


@pytest.mark.parametrize('labels', [[10,20], ['cat','dog']])
def test_saved_classifier_adapters_and_routes_preserve_real_labels(tmp_path, labels):
    X=np.array([[-2],[-1],[1],[2]]*8,dtype=np.float32)
    np.savez(tmp_path/'data.npz',X=X,y=np.array([labels[0],labels[0],labels[1],labels[1]]*8))
    dataset={'id':'data','kind':'npz','path':'data.npz','options':{}}
    graph=default_graph();graph['nodes'][0]['parameters'].update(train_dataset='data',run_dataset='data')
    def run(g,run_id,mode='run',model=None):
        events=[]
        result=execute({'project_dir':str(tmp_path),'run_dir':str(tmp_path/'runs'/run_id),'run_id':run_id,
            'graph':g,'datasets':[dataset],'mode':mode,'model_dir':model,
            'settings':{'device':'cpu','epochs':12,'batch_size':32,'learning_rate':.03}},events.append)
        return result,events
    trained,_=run(graph,'train','train')
    model=str(tmp_path/trained['model_dir'])
    reference,reference_events=run(graph,'identity',model=model)
    expected={r['sample_id']:r['prediction'] for r in output_rows(tmp_path,reference)}
    assert sum(r['correct'] for r in output_rows(tmp_path,reference))==32
    probs=[e['details']['probabilities'] for e in reference_events if e['type']=='sample_decided' and e.get('node_id')=='output']
    for adapter in ('softmax','argmax'):
        adapted=deepcopy(graph);adapted['nodes'][-1]['parameters']['adapter']=adapter
        result,events=run(adapted,adapter,model=model)
        rows=output_rows(tmp_path,result)
        assert {r['sample_id']:r['prediction'] for r in rows}==expected
        assert result['outputs'][0]['correct_count']==32 and result['outputs'][0]['incorrect_count']==0
        if adapter=='softmax':
            actual=[e['details']['probabilities'] for e in events if e['type']=='sample_decided' and e.get('node_id')=='output']
            np.testing.assert_allclose(actual,probs,rtol=0,atol=0)  # existing probabilities are not softmaxed twice
        routed=classification_outputs_graph(graph,classes=labels,preserve_output=False)
        routed['nodes'].append({'id':'adapt','type':'adapt','parameters':{'task':'classification','adapter':adapter}})
        next(e for e in routed['edges'] if e['source']=='network')['source']='adapt'
        routed['edges'].append({'id':'n-to-a','source':'network','source_port':'out','target':'adapt','target_port':'in'})
        result,_=run(routed,'route-'+adapter,model=model)
        assert sum(r['count'] for r in result['outputs'])==32
        assert sum(r['correct_count'] for r in result['outputs'])==32
        assert {r['sample_id']:r['prediction'] for r in output_rows(tmp_path,result)}==expected
    # A threshold is a numerical 0/1 transform, not an original-label judgment.
    threshold=deepcopy(graph)
    threshold['nodes'].insert(-1,{'id':'indices','type':'adapt','parameters':{'task':'classification','adapter':'argmax'}})
    next(e for e in threshold['edges'] if e['source']=='network')['source']='indices'
    threshold['edges'].append({'id':'n-to-i','source':'network','source_port':'out','target':'indices','target_port':'in'})
    threshold['nodes'][-1]['parameters']['adapter']='threshold'
    result,_=run(threshold,'threshold',model=model)
    assert result['outputs'][0]['correct_count']==result['outputs'][0]['incorrect_count']==0
    assert result['outputs'][0]['unscored_count']==result['outputs'][0]['labelled_count']==32
    assert result['outputs'][0]['unlabelled_count']==0 and result['outputs'][0]['accuracy'] is None
    assert all(r['correct'] is None and r['correctness_reason']=='adapted_numeric_result_not_class_label' for r in output_rows(tmp_path,result))


def test_score_format_is_explicit_and_branch_metadata_does_not_survive_combination(tmp_path):
    graph=default_graph()
    ctx=ExecutionContext({'project_dir':str(tmp_path),'run_dir':str(tmp_path/'run'),'run_id':'probe','graph':graph,'datasets':[],'mode':'run'},lambda event:None)
    batch=Batch(np.array([[.2,.8]],dtype=np.float32),np.array(['dog']),['a'],['p'],[time.perf_counter()],[{}])
    raw=ctx._adapt_output({'adapter':'softmax'},batch)
    np.testing.assert_allclose(raw.X,np.exp(batch.X)/np.exp(batch.X).sum(axis=1,keepdims=True))
    probabilities=deepcopy(batch);probabilities.class_labels=['cat','dog'];probabilities.score_kind='probabilities';probabilities.predictions=['dog']
    converted=ctx._adapt_output({'adapter':'softmax'},probabilities)
    np.testing.assert_array_equal(converted.X,batch.X)
    sliced=converted.select([0]);assert sliced.class_labels==['cat','dog'] and sliced.score_kind=='probabilities'
    merged=combine_batches({'left':sliced,'right':sliced})
    assert merged.class_labels is None and merged.score_kind is None and merged.predictions is None
    # Custom code produces new numerical columns; it cannot inherit an old classifier's map.
    custom={'id':'code','type':'custom_algorithm','parameters':{'input_ports':['in'],'output_ports':['out']}}
    ctx.nodes['code']=custom;ctx.stats['code']=deepcopy(ctx.stats['network']);ctx.timings['code']=deepcopy(ctx.timings['network'])
    class Transformation:
        def invoke(self,inputs):return {'out':np.ones((len(inputs['in']),3),dtype=np.float32)}
    ctx.algorithms['code']=Transformation()
    transformed=ctx.invoke('code','custom_algorithm',custom['parameters'],{'in':sliced},{})['out']
    assert transformed.class_labels is None and transformed.score_kind is None and transformed.predictions is None


@pytest.mark.parametrize('legacy', [False,True])
def test_digit_template_accepts_folder_labels_without_changing_identity(tmp_path, legacy):
    folder=tmp_path/'original-images'
    for label in ('0','1'):
        (folder/label).mkdir(parents=True)
        for index in range(4):Image.fromarray(np.full((8,8),20+int(label)*180+index,dtype=np.uint8)).save(folder/label/f'{index}.png')
    with TestClient(create_app(tmp_path/'home')) as client:
        project=client.post('/api/projects',json={'name':'folder labels','template':'digits'}).json();pid=project['id']
        imported=client.post(f'/api/projects/{pid}/datasets/import-path',json={'path':str(folder),'kind':'image_folder','options':{'size':[8,8],'channels':1,'labels_mode':'folders'}})
        assert imported.status_code==201,imported.text
        did=imported.json()['id'];graph=project['graph']
        graph['nodes'][0]['parameters'].update(train_dataset=did,validation_dataset=None,test_dataset=None,run_dataset=did)
        route=next(node for node in graph['nodes'] if node['type']=='route')
        if legacy:route['parameters'].pop('label_matching',None)
        # New templates resolve the actual label domain; old generated digit
        # routes without this field retain their explicit compatibility policy.
        assert node_parameters(route)['label_matching']==('digit_string' if legacy else 'exact')
        response=client.post(f'/api/projects/{pid}/runs',json={'mode':'train','graph':graph,'settings':{'epochs':1,'batch_size':8,'device':'cpu'}})
        assert response.status_code==201,response.text
        end=time.monotonic()+20
        while time.monotonic()<end:
            meta=client.get(f'/api/projects/{pid}/runs/{response.json()["run_id"]}').json()
            if meta['status'] in {'completed','failed'}:break
            time.sleep(.02)
        assert meta['status']=='completed',meta
        rows=output_rows(tmp_path/'home'/'projects'/pid,meta['result'])
        assert len(rows)==8 and {row['truth'] for row in rows}=={'0','1'}
        assert all(isinstance(row['prediction'],str) and row['prediction'] in {'0','1'} for row in rows)
        assert all(row['correct']==(row['prediction']==row['truth']) for row in rows)
        assert all((folder/label/'0.png').is_file() for label in ('0','1'))


def test_digit_matching_is_opt_in_and_does_not_merge_distinct_class_names():
    assert route_label_key('1','digit_string')==1
    for value in ['01','1.0','+1',' 1','١','10','cat']:
        assert route_label_key(value,'digit_string')==value
    assert route_label_key('1','exact')=='1'
    graph=classification_outputs_graph(default_graph(),classes=[1,'1'],preserve_output=False)
    route=next(n for n in graph['nodes'] if n['type']=='route')
    assert validate_graph(graph,'run')['valid']
    route['parameters']['label_matching']='digit_string'
    assert any(e['field']=='classes' and '同一个数字' in e['message'] for e in validate_graph(graph,'run')['errors'])


def test_two_accepted_step_requests_run_two_actual_batches(tmp_path):
    with TestClient(create_app(tmp_path/'home')) as client:
        project=client.post('/api/projects',json={'name':'step accounting','template':'digits'}).json();pid=project['id']
        response=client.post(f'/api/projects/{pid}/runs',json={'mode':'train','settings':{'epochs':50,'batch_size':16,'device':'cpu','training_replay':False}})
        assert response.status_code==201,response.text
        rid=response.json()['run_id'];base=f'/api/projects/{pid}/runs/{rid}'
        assert client.post(base+'/control',json={'action':'pause'}).status_code==200
        until=time.monotonic()+20
        while time.monotonic()<until:
            state=client.get(base).json()
            if state['status']=='paused':break
            time.sleep(.01)
        assert state['status']=='paused',state
        before=state['node_stats'].get('input',{}).get('processed_samples',0)
        worker=client.app.state.manager.active_state(pid,rid).process
        assert worker is not None and worker.poll() is None
        os.kill(worker.pid,signal.SIGSTOP)
        try:
            assert client.post(base+'/control',json={'action':'step'}).status_code==200
            assert client.post(base+'/control',json={'action':'step'}).status_code==200
        finally:
            os.kill(worker.pid,signal.SIGCONT)
        until=time.monotonic()+15
        while time.monotonic()<until:
            state=client.get(base).json();processed=state['node_stats'].get('input',{}).get('processed_samples',0)
            if state['status']=='paused' and processed>=before+32:break
            time.sleep(.015)
        assert state['status']=='paused' and processed==before+32,state
        time.sleep(.1)
        assert client.get(base).json()['node_stats']['input']['processed_samples']==processed
        assert client.post(base+'/control',json={'action':'cancel'}).status_code==200
        until=time.monotonic()+10
        while time.monotonic()<until and client.get(base).json()['status']!='cancelled':time.sleep(.02)
        assert client.get(base).json()['status']=='cancelled'


def test_resume_discards_pending_step_quota_and_final_check_does_not_consume(tmp_path):
    ctx=ExecutionContext({'project_dir':str(tmp_path),'run_dir':str(tmp_path/'run'),'run_id':'probe','graph':default_graph(),'datasets':[],'mode':'run'},lambda e:None)
    atomic_json(ctx.control_path,{'state':'paused','step_token':3})
    ctx.checkpoint();assert ctx.last_step_token==1
    atomic_json(ctx.control_path,{'state':'running','step_token':3})
    ctx.checkpoint();assert ctx.last_step_token==3
    atomic_json(ctx.control_path,{'state':'paused','step_token':4})
    ctx.checkpoint();assert ctx.last_step_token==4
    ctx.checkpoint(consume_step=False);assert ctx.last_step_token==4
    atomic_json(ctx.control_path,{'state':'cancelled','step_token':4})
    with pytest.raises(Cancelled):ctx.checkpoint(consume_step=False)
