#!/usr/bin/env python3
"""Validate generic classification using the actual frozen service and CPU worker."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
from accept_backend import Acceptance, Sidecar


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--executable', type=Path, required=True)
    parser.add_argument('--frontend', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--legacy-fixture', type=Path)
    args = parser.parse_args()
    report = {'status': 'running', 'checks': []}
    with tempfile.TemporaryDirectory(prefix='nfs-generic-classification-') as temporary:
        root = Path(temporary)
        if args.legacy_fixture:
            legacy = json.loads((args.legacy_fixture / 'project.json').read_text())
            shutil.copytree(args.legacy_fixture, root / 'home' / 'projects' / legacy['id'])
        service = Sidecar(args.executable.resolve(), args.frontend.resolve(), root / 'home')
        try:
            api = service.start()
            report['version'] = api.json('GET', '/api/health')['version']
            assert report['version'] == '0.3.4'
            suite = Acceptance(api, report, 'cpu')
            if args.legacy_fixture:
                pid = legacy['id']
                prefix = f'/api/projects/{pid}'
                graph = legacy['graph']
                prepared = api.json('POST', prefix + '/classification-outputs/preview',
                                    {'graph': graph, 'mode': 'run', 'synchronize': True})
                assert prepared['changed'] and any(n['type'] == 'route' for n in prepared['graph']['nodes'])
                assert api.json('GET', prefix)['graph'] == graph
                started = suite.run(pid, mode='run', graph=prepared['graph'])
                completed = suite.completed(pid, started)
                outputs = completed['result']['outputs']
                branches = [o for o in outputs if o.get('class_label') is not None]
                summary = [o for o in outputs if o['node_id'] == 'output']
                assert len(branches) == 10 and summary
                assert sum(o['count'] for o in branches) == summary[0]['count'] == 200
                assert api.json('GET', prefix)['active_model_run_id'] == legacy['active_model_run_id']
                report['checks'].append({'name': 'existing_softmax_model_compatibility',
                                         'retraining_required': False, 'classes': 10, 'samples': 200})
            for labels in ([10, 20], ['cat', 'dog']):
                project = suite.create('通用分类与无标签推理', 'blank')
                pid = project['id']
                prefix = f'/api/projects/{pid}'
                train_path = root / f'{pid}-train.npz'
                run_path = root / f'{pid}-unlabelled.npz'
                x = np.array([[-2], [-1], [1], [2]] * 4, dtype=np.float32)
                np.savez(train_path, X=x, y=np.array([labels[0], labels[0], labels[1], labels[1]] * 4))
                np.savez(run_path, X=x)
                def dataset(file):
                    return api.json('POST', prefix + '/datasets/import-path',
                                    {'path': str(file), 'kind': 'npz', 'options': {}}, expected=(201,))['id']
                train_id, run_id = dataset(train_path), dataset(run_path)
                graph = deepcopy(project['graph'])
                next(n for n in graph['nodes'] if n['type'] == 'input')['parameters'].update(
                    train_dataset=train_id, run_dataset=run_id)
                next(n for n in graph['nodes'] if n['type'] == 'output')['parameters']['adapter'] = 'softmax'
                before = api.json('GET', prefix)
                prepared = api.json('POST', prefix + '/classification-outputs/preview',
                                    {'graph': graph, 'mode': 'train', 'synchronize': True})
                assert api.json('GET', prefix) == before, 'Preview modified the stored project'
                routes = [n for n in prepared['graph']['nodes'] if n['type'] == 'route']
                assert len(routes) == 1 and routes[0]['parameters']['classes'] == labels, prepared
                again = api.json('POST', prefix + '/classification-outputs/preview',
                                 {'graph': prepared['graph'], 'mode': 'train', 'synchronize': True})
                assert again['graph'] == prepared['graph'], 'Repeated preparation grew or changed the graph'
                trained = suite.run(pid, graph=graph, settings={'epochs': 12, 'batch_size': 16,
                                                             'learning_rate': .03, 'training_replay': False})
                suite.completed(pid, trained)
                # Inference must derive classes from the saved model even without training bindings or run labels.
                next(n for n in graph['nodes'] if n['type'] == 'input')['parameters']['train_dataset'] = None
                prepared = api.json('POST', prefix + '/classification-outputs/preview',
                                    {'graph': graph, 'mode': 'run', 'synchronize': True})
                assert any(r.get('source') == 'model' and r.get('classes') == labels for r in prepared['resolutions'])
                rid = suite.run(pid, mode='run', graph=graph)
                completed = suite.completed(pid, rid)
                outputs = completed['result']['outputs']
                branches = [o for o in outputs if o.get('class_label') is not None]
                assert {o['class_label'] for o in branches} == set(labels), outputs
                assert sum(o['count'] for o in branches) == len(x), outputs
                def rows(records):
                    result = []
                    for record in records:
                        _, blob = api.request('GET', prefix + '/file', query={'path': record['path']})
                        result.extend(json.loads(line) for line in blob.decode().splitlines())
                    return result
                samples = rows(branches)
                aggregate = rows([o for o in outputs if o['node_id'] == 'output'])
                assert len(samples) == len({r['sample_id'] for r in samples}) == len(x)
                assert all(r['prediction'] in labels and r['correct'] is None for r in samples)
                if aggregate:
                    assert {r['sample_id']: r['prediction'] for r in aggregate} == {r['sample_id']: r['prediction'] for r in samples}
                report['checks'].append({'labels': labels, 'adapter': 'softmax', 'samples': len(samples),
                                         'preview_read_only': True, 'idempotent': True,
                                         'unlabelled_model_classes': True, 'real_cpu_worker': True})
            report['status'] = 'passed'
        finally:
            service.stop()
            report.update(service_exit=service.process.returncode, forced_cleanup=service.forced_cleanup)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'status': report['status'], 'checks': len(report['checks'])}))


if __name__ == '__main__':
    main()
