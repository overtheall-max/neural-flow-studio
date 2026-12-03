#!/usr/bin/env python3
"""0.3.2 packaged API/worker regression; creates only an isolated temporary home."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
from accept_backend import Acceptance, Sidecar


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--executable', type=Path, required=True)
    parser.add_argument('--frontend', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--expected-version', default='0.3.2')
    args = parser.parse_args()
    report = {'status': 'running', 'scope': 'packaged backend HTTP and real CPU worker', 'checks': [],
              'executable_sha256': hashlib.sha256(args.executable.read_bytes()).hexdigest()}
    with tempfile.TemporaryDirectory(prefix='nfs-audit-fixes-') as temp:
        root = Path(temp)
        side = Sidecar(args.executable.resolve(), args.frontend.resolve(), root / 'home')
        try:
            api = side.start()
            assert api.json('GET', '/api/health')['version'] == args.expected_version
            suite = Acceptance(api, report, 'cpu')
            for labels in ([10, 20], ['cat', 'dog']):
                project = suite.create('类别映射回归', 'blank')
                pid = project['id']
                source = root / ('labels-' + pid + '.npz')
                np.savez(source, X=np.array([[-2], [-1], [1], [2]] * 8, dtype=np.float32),
                         y=np.array([labels[0], labels[0], labels[1], labels[1]] * 8))
                data = api.json('POST', f'/api/projects/{pid}/datasets/import-path',
                                {'path': str(source), 'kind': 'npz', 'options': {}}, expected=(201,))
                graph = copy.deepcopy(project['graph'])
                inp = next(n for n in graph['nodes'] if n['type'] == 'input')
                inp.setdefault('parameters', {}).update(train_dataset=data['id'], run_dataset=data['id'])
                rid = suite.run(pid, graph=graph, settings={'epochs': 12, 'batch_size': 32, 'learning_rate': .03})
                suite.completed(pid, rid)
                variants = {}
                for adapter in ('identity', 'softmax', 'argmax'):
                    next(n for n in graph['nodes'] if n['type'] == 'output').setdefault('parameters', {})['adapter'] = adapter
                    rid = suite.run(pid, mode='run', graph=graph)
                    state = suite.completed(pid, rid)
                    rows = []
                    for item in state['result']['outputs']:
                        _, raw = api.request('GET', f'/api/projects/{pid}/file', query={'path': item['path']})
                        rows.extend(json.loads(line) for line in raw.decode().splitlines())
                    assert len(rows) == 32
                    assert all(row['prediction'] in labels for row in rows), rows[:2]
                    assert all(row['correct'] == (row['prediction'] == row['truth']) for row in rows)
                    variants[adapter] = {row['sample_id']: row['prediction'] for row in rows}
                assert variants['identity'] == variants['softmax'] == variants['argmax']
                report['checks'].append({'name': 'adapter_preserves_labels', 'labels': labels, 'passed': True, 'samples': 32})
            project = suite.create('真实数字图片目录', 'digits')
            pid = project['id']
            folder = root / 'images'
            for label in ['0', '1']:
                (folder / label).mkdir(parents=True)
                for i in range(4):
                    Image.fromarray(np.full((8, 8), 20 + int(label) * 180 + i, dtype=np.uint8)).save(folder / label / f'{i}.png')
            data = api.json('POST', f'/api/projects/{pid}/datasets/import-path',
                            {'path': str(folder), 'kind': 'image_folder',
                             'options': {'size': [8, 8], 'channels': 1, 'labels_mode': 'folders'}}, expected=(201,))
            graph = copy.deepcopy(project['graph'])
            next(n for n in graph['nodes'] if n['type'] == 'input')['parameters'].update(
                train_dataset=data['id'], run_dataset=data['id'], validation_dataset=None, test_dataset=None)
            rid = suite.run(pid, graph=graph, settings={'epochs': 1, 'batch_size': 8})
            state = suite.completed(pid, rid)
            assert sum(x['count'] for x in state['result']['outputs']) == 8
            report['checks'].append({'name': 'digit_image_folders_route_to_numeric_template', 'passed': True, 'samples': 8})
            status, raw = api.request('POST', f'/api/projects/{pid}/validate',
                                      {'mode': 'train', 'graph': graph, 'settings': {'batch_size': 2048}}, expected=(200, 422))
            reply = json.loads(raw)
            assert status == 422 or reply.get('valid') is False, reply
            report['checks'].append({'name': 'invalid_batch_rejected_before_execution', 'passed': True, 'http': status})
            # Real archive round trip must keep external historical output readable.
            project = suite.create('外部结果备份', 'blank')
            pid = project['id']
            source = root / 'scores.npz'
            np.savez(source, X=np.eye(2, dtype=np.float32), y=np.array([0, 1]))
            data = api.json('POST', f'/api/projects/{pid}/datasets/import-path',
                            {'path': str(source), 'kind': 'npz', 'options': {}}, expected=(201,))
            graph = {'format_version': '0.2', 'nodes': [
                {'id': 'input', 'type': 'input', 'parameters': {'run_dataset': data['id']}},
                {'id': 'output', 'type': 'output', 'parameters': {'task': 'classification', 'adapter': 'argmax', 'output_dir': str(root / 'external')}}],
                'edges': [{'id': 'edge', 'source': 'input', 'source_port': 'out', 'target': 'output', 'target_port': 'in'}]}
            api.json('PUT', f'/api/projects/{pid}', {'graph': graph})
            rid = suite.run(pid, mode='run')
            suite.completed(pid, rid)
            _, archive = api.request('GET', f'/api/projects/{pid}/export')
            restored = api.upload('/api/projects/import', 'regression.nfproject', archive)
            restored_pid = restored['id']
            page = api.json('GET', f'/api/projects/{restored_pid}/runs/{rid}/classification')
            assert page['summary']['correct_count'] == page['summary']['count'] == 2
            state = api.json('GET', f'/api/projects/{restored_pid}/runs/{rid}')
            assert all(not Path(item['path']).is_absolute() for item in state['result']['outputs'])
            report['checks'].append({'name': 'external_historical_results_survive_backup', 'passed': True, 'samples': 2})
            # Public graph transformation and module publication must agree on 17 ports.
            project = suite.create('十七类封装', 'blank')
            pid = project['id']
            # Build a typed route with 17 legitimate outputs; no training needed to publish structure.
            graph = copy.deepcopy(project['graph'])
            graph['nodes'] = [n for n in graph['nodes'] if n['type'] != 'output']
            graph['edges'] = [e for e in graph['edges'] if e['target'] != 'output']
            graph['nodes'].append({'id': 'route', 'type': 'route', 'parameters': {'mode': 'per_class', 'classes': list(range(17))}})
            graph['edges'].append({'id': 'network-route', 'source': 'network', 'source_port': 'out', 'target': 'route', 'target_port': 'in'})
            for i in range(17):
                graph['nodes'].append({'id': f'out_{i}', 'type': 'output', 'parameters': {}})
                graph['edges'].append({'id': f'route-{i}', 'source': 'route', 'source_port': f'class_{i}', 'target': f'out_{i}', 'target_port': 'in'})
            api.json('PUT', f'/api/projects/{pid}', {'graph': graph})
            definition = api.json('POST', f'/api/projects/{pid}/modules', {'name': '17类封装回归', 'include_weights': False}, expected=(201,))
            assert len(definition['outputs']) == 17, definition
            report['checks'].append({'name': 'seventeen_class_publication', 'passed': True, 'ports': 17})
            report['status'] = 'passed'
        except Exception as exc:
            report['status'] = 'failed'
            report['error'] = repr(exc)
            raise
        finally:
            report['service_exit'] = side.stop()
            report['forced_cleanup'] = side.forced_cleanup
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'status': report['status'], 'checks': len(report['checks'])}))


if __name__ == '__main__':
    main()
