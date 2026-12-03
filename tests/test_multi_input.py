"""Independent source joins preserve samples, ports, predictions and provenance."""
from copy import deepcopy
import json
import numpy as np
import pytest
from neural_studio.engine import execute
from neural_studio.graph import validate_graph, compile_graph
from neural_studio.catalog import node_ports


def dataset(root, name, values, ids, y=None):
    arrays = dict(X=np.asarray(values, dtype=np.float32), ids=np.asarray(ids))
    if y is not None:
        arrays['y'] = np.asarray(y)
    np.savez_compressed(root / (name + '.npz'), **arrays)
    return dict(id=name, kind='npz', path=name + '.npz', options={})


def run(root, graph, datasets, mode='run', **settings):
    events=[]
    result=execute(dict(project_dir=str(root),run_dir=str(root/'runs'/'test'),run_id='test',graph=graph,datasets=datasets,mode=mode,settings=dict(epochs=2,batch_size=2,device='cpu',**settings)), events.append)
    rows=[json.loads(line) for output in result['outputs'] for line in (root/output['path']).read_text().splitlines()]
    return result,events,rows


def graph(input_mode='multiple',operation='concat'):
    nodes=[dict(id='source',type='input',parameters=dict(input_mode=input_mode,sources=[dict(port='left',run_dataset='left'),dict(port='right',run_dataset='right')])),dict(id='result',type='output',parameters=dict(task='values'))]
    if input_mode=='combined':
        edges=[dict(id='last',source='source',source_port='out',target='result',target_port='in')]
    else:
        nodes.insert(1,dict(id='join',type='combine',parameters=dict(ports=['left','right'],operation=operation)))
        edges=[dict(id=p,source='source',source_port=p,target='join',target_port=p) for p in ['left','right']]+[dict(id='last',source='join',source_port='out',target='result',target_port='in')]
    return dict(format_version='0.2',nodes=nodes,edges=edges)


@pytest.mark.parametrize('mode',['multiple','combined'])
def test_independent_sources_align_by_id_and_preserve_composite_identity(tmp_path,mode):
    datasets=[dataset(tmp_path,'left',[[1],[2],[3]],['a','b','c']),dataset(tmp_path,'right',[[30],[10],[20]],['c','a','b'])]
    g=graph(mode)
    result,events,rows=run(tmp_path,g,datasets)
    assert [row['values'] for row in rows]==[[1,10],[2,20],[3,30]]
    assert [row['sample_id'] for row in rows]==['left:a','left:b','left:c']
    assert all(v['queue_depth']==v['active_samples']==0 for v in result['node_stats'].values())
    final=next(e for e in events if e['type']=='sample_decided' and e['node_id']=='result')
    assert set(final['details']['origins'])=={'left','right'}
    if mode=='multiple':
        emitted={e['packet_id']:e for e in events if e['type']=='sample_emitted'}
        joins=[e for e in emitted.values() if e['node_id']=='join']
        assert all(len(e['parent_packet_ids'])==2 for e in joins)
        entries=[e for e in events if e['type']=='sample_entered' and e['node_id']=='join']
        assert len(entries)==6
        assert {e['input_port'] for e in entries}=={'left','right'}
        assert all(e['packet_id'] in emitted for e in entries)
    else:
        composite=[e for e in events if e['type']=='sample_emitted' and e['node_id']=='source']
        assert all(set(e['details']['fields'])=={'left','right'} for e in composite)


def test_distinct_input_nodes_join_and_no_silent_id_loss(tmp_path):
    datasets=[dataset(tmp_path,'left',[[2],[3]],['a','b']),dataset(tmp_path,'right',[[5],[7]],['b','a'])]
    g=graph();g['nodes'][0]=dict(id='left',type='input',parameters=dict(run_dataset='left'))
    g['nodes'].insert(1,dict(id='right',type='input',parameters=dict(run_dataset='right')))
    for edge in g['edges'][:2]:edge.update(source=edge['id'],source_port='out')
    g['nodes'][2]['parameters']['operation']='multiply'
    _,_,rows=run(tmp_path,g,datasets)
    assert [r['values'] for r in rows]==[[14],[15]]
    datasets[1]=dataset(tmp_path,'right',[[5],[7]],['a','missing'])
    with pytest.raises(ValueError,match='sample_id'):
        run(tmp_path,g,datasets)


def test_explicit_position_join_keeps_original_source_ids(tmp_path):
    datasets=[dataset(tmp_path,'left',[[1],[2]],['a','b']),dataset(tmp_path,'right',[[5],[6]],['x','y'])]
    g=graph('combined');g['nodes'][0]['parameters']['alignment']='position'
    _,events,rows=run(tmp_path,g,datasets)
    assert rows[0]['values']==[1,5]
    last=next(e for e in events if e['type']=='sample_decided' and e['sample_id']=='left:a')
    assert last['details']['origins']['right']['sample_id']=='right:x'


def test_single_image_is_one_sample_and_output_adapter_is_real(tmp_path):
    d=dataset(tmp_path,'image',np.arange(12).reshape(1,3,4),['image-1'])
    g=dict(format_version='0.2',nodes=[dict(id='source',type='input',parameters=dict(run_dataset='image',sample_mode='image')),dict(id='result',type='output',parameters=dict(task='classification',adapter='argmax'))],edges=[dict(id='e',source='source',source_port='out',target='result',target_port='in')])
    result,events,rows=run(tmp_path,g,[d])
    assert result['sample_count']==len(rows)==1
    assert rows[0]['prediction']==11
    assert next(e for e in events if e['type']=='sample_emitted')['preview']['shape']==[1,3,4]


def test_training_without_optional_validation_uses_joined_labels(tmp_path):
    values=np.arange(8,dtype=np.float32).reshape(-1,1)
    datasets=[dataset(tmp_path,'left',values,[str(x) for x in range(8)],values[:,0]*2),dataset(tmp_path,'right',values+1,[str(x) for x in range(8)])]
    g=graph('combined')
    for source in g['nodes'][0]['parameters']['sources']:
        source['train_dataset']=source.pop('run_dataset')
    g['nodes'].insert(1,dict(id='net',type='network',parameters=dict(task='regression',architecture=[dict(type='linear',out_features='auto')])))
    g['nodes'][-1]['parameters']['task']='regression'
    g['edges']=[dict(id='a',source='source',source_port='out',target='net',target_port='in'),dict(id='b',source='net',source_port='out',target='result',target_port='in')]
    result,events,rows=run(tmp_path,g,datasets,'train')
    assert result['model_saved']
    assert set(e['phase'] for e in events)=={'train'}
    assert len(rows)==16
    assert validate_graph(g,'train',datasets)['valid']
