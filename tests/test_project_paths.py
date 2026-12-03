"""Configured external folders stay project-owned, including imported projects."""
import io
import json
import time
from pathlib import Path
import numpy as np
import pytest
from fastapi.testclient import TestClient
from neural_studio.api import create_app
from neural_studio.data import artifact_directory
from neural_studio.projects import ProjectStore


def numbers():
    b=io.BytesIO();np.savez_compressed(b,X=np.array([[3.],[6.]],dtype=np.float32),ids=np.array(['a','b']));return b.getvalue()


def graph(binding,folder):
    return dict(format_version='0.2',nodes=[dict(id='input',type='input',parameters=dict(run_dataset=binding)),dict(id='math',type='normalize',parameters=dict(method='divide',divisor=3,workdir=str(folder/'intermediate'))),dict(id='out',type='output',parameters=dict(task='values',output_dir=str(folder/'results')))],edges=[dict(id='a',source='input',source_port='out',target='math',target_port='in'),dict(id='b',source='math',source_port='out',target='out',target_port='in')])


def test_two_projects_use_same_external_root_without_sharing_write_paths(tmp_path, monkeypatch):
    import neural_studio.runs as runs
    monkeypatch.setattr(runs, "MAX_MEMORY_RUNS", 1)
    home=tmp_path/'home';external=tmp_path/'external'
    with TestClient(create_app(home)) as client:
        stores=client.app.state.store
        records=[]
        for name in ['A','B']:
            project=stores.create(name)
            data=stores.add_dataset_bytes(project['id'],[('input.npz',numbers())],'npz')
            g=graph(data['id'],external)
            response=client.post('/api/projects/'+project['id']+'/runs',json=dict(mode='run',graph=g))
            assert response.status_code==201,response.text
            run_id=response.json()['run_id']
            for _ in range(200):
                meta=client.get(f'/api/projects/{project["id"]}/runs/{run_id}').json()
                if meta['status'] not in ['queued','running','paused']:break
                time.sleep(.02)
            assert meta['status']=='completed',meta.get('error')
            file=meta['result']['outputs'][0]['path']
            assert Path(file).is_relative_to(external/'results'/('neural-flow-'+project['id']))
            output=client.get('/api/projects/'+project['id']+'/file',params={'path':file})
            assert output.status_code==200
            assert [json.loads(line)['values'] for line in output.text.splitlines()]==[[1.],[2.]]
            assert list((external/'intermediate'/('neural-flow-'+project['id'])).rglob('*.npz'))
            records.append((project,file,run_id))
        assert client.get('/api/projects/'+records[1][0]['id']+'/file',params={'path':records[0][1]}).status_code==422
        old=client.get(f'/api/projects/{records[0][0]["id"]}/runs/{records[0][2]}/events').json()
        assert old['events'][0]['seq']==1 and not old['gap']
        assert old['observation_scope']=='complete_current_service_session'
        assert not list(home.rglob('trace.jsonl'))


def test_other_project_and_management_paths_rejected_before_write(tmp_path):
    store=ProjectStore(tmp_path/'home');a=store.create('A');b=store.create('B')
    root=store.directory(a['id'])
    for forbidden in [store.directory(b['id'])/'outputs',store.projects_root,root,root/'datasets']:
        with pytest.raises(ValueError):artifact_directory(root,str(forbidden))
    destination=tmp_path/'external';destination.mkdir()
    (destination/('neural-flow-'+a['id'])).symlink_to(store.directory(b['id']),target_is_directory=True)
    with pytest.raises(ValueError,match='符号链接'):
        artifact_directory(root,str(destination))


def test_project_import_rebinds_external_write_locations(tmp_path):
    store=ProjectStore(tmp_path/'home');project=store.create('A')
    data=store.add_dataset_bytes(project['id'],[('input.npz',numbers())],'npz')
    project=store.update(project['id'],graph=graph(data['id'],tmp_path/'external'))
    imported=store.import_archive(store.export(project['id']))
    params=[n['parameters'] for n in imported['graph']['nodes']]
    assert params[1]['workdir']=='intermediates'
    assert params[2]['output_dir']=='outputs'
    assert store.get(project['id'])['graph']['nodes'][1]['parameters']['workdir']==str(tmp_path/'external'/'intermediate')
