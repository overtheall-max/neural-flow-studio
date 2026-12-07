"""Every executed sample keeps its real source, destination and measured load."""
import numpy as np
from neural_studio.engine import execute
from neural_studio.graph import validate_graph


def test_capsule_port_aliases_preserve_real_broadcast_packet_identity(tmp_path):
    np.savez_compressed(tmp_path/'data.npz',X=np.array([[2.],[4.]],dtype=np.float32),ids=np.array(['one','two']))
    graph=dict(format_version='0.2',nodes=[dict(id='source',type='input',parameters={'run_dataset':'numbers'}),dict(id='capsule::math',type='normalize',parameters={'method':'divide','divisor':2}),dict(id='first',type='output',parameters={'task':'values'}),dict(id='second',type='output',parameters={'task':'values'})],edges=[dict(id='a',source='source',source_port='out',target='capsule::math',target_port='in',display_target_port='in_1'),dict(id='b',source='capsule::math',source_port='out',target='first',target_port='in',display_source_port='out_1'),dict(id='c',source='capsule::math',source_port='out',target='second',target_port='in',display_source_port='out_2')])
    events=[]
    result=execute(dict(project_dir=str(tmp_path),run_dir=str(tmp_path/'runs'/'trace'),run_id='trace',graph=graph,datasets=[dict(id='numbers',kind='npz',path='data.npz')],mode='run',settings={'batch_size':2},display_nodes={'capsule::math':'capsule'}),events.append)
    source={e['packet_id']:e for e in events if e['type']=='sample_emitted' and e['node_id']=='source'}
    inside=[e for e in events if e['type']=='sample_entered' and e['node_id']=='capsule::math']
    assert len(inside)==2
    assert all(e['display_input_port']=='in_1' and e['packet_id'] in source for e in inside)
    outside={e['packet_id']:e for e in events if e['type']=='sample_emitted' and e['node_id']=='capsule::math'}
    assert all(e['display_output_ports']==['out_1','out_2'] for e in outside.values())
    targets=[e for e in events if e['type']=='sample_entered' and e['node_id'] in {'first','second'}]
    assert len(targets)==4 and all(e['packet_id'] in outside for e in targets)
    observed=[e for e in events if e['type']=='node_stats' and e['node_id']=='capsule::math']
    assert any(e['details']['queue_depth']==2 for e in observed)
    assert any(e['details']['active_samples']==2 for e in observed)
    assert result['node_stats']['capsule']['queue_depth']==0
    assert result['node_stats']['capsule']['peak_queue_depth']==2
    assert result['node_stats']['capsule']['peak_active_samples']==2
    assert result['node_stats']['capsule::math']['peak_queue_depth']==2
    assert result['node_stats']['capsule::math']['peak_active_samples']==2
    durations=[e['details'] for e in events if e['type']=='sample_decided' and e['node_id'] in {'first','second'}]
    assert len(durations)==4
    assert all(d['end_to_end_ms']>=0 and 'batch' in d['latency_scope'] for d in durations)
    assert result['node_stats']['capsule::math']['timing_scope']=='batch'


def test_invalid_multiple_ports_are_reported_not_executed():
    for sources in [None,'bad',[{'port':[]},{'port':'ok'}],[{'port':'same'},{'port':'same'}]]:
        graph={'format_version':'0.2','nodes':[{'id':'input','type':'input','parameters':{'input_mode':'multiple','sources':sources}},{'id':'out','type':'output','parameters':{'task':'values'}}],'edges':[]}
        result=validate_graph(graph,'run',[])
        assert not result['valid']
        assert any(error['field']=='sources' for error in result['errors'])
