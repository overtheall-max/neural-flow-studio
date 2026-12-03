# Neural Flow Studio 0.2 — shared implementation contract

Build a real local neural-network workbench with project home/canvas, isolated project files, PyTorch training/inference, uniform callable modules, graph encapsulation, actual per-sample events, measured timing and honest queue statistics. User-facing UI and errors are Chinese. This is an implementation contract, not a claim that planned code already exists.

## Ownership

- runtime agent: `backend/neural_studio/{engine.py,worker.py,networks.py,data.py,graph.py,catalog.py}` plus `tests/test_engine.py`.
- project/API agent: `backend/neural_studio/{api.py,projects.py,registry.py,runs.py}` plus `tests/test_projects.py`.
- UI agent: all `frontend/`.
- root: `__init__.py`, packaging, launcher, docs, integration tests and fixes after coordination.

Use package `neural_studio`, Python >=3.12 for the tested dependency set. PyTorch CPU first; configurable cpu/auto/mps/cuda with explicit unsupported-device errors. No torch dependency in project storage/import itself.

## Project document

```
{id,name,created_at,updated_at,revision,
 graph:{format_version:"0.2",nodes:[{id,type,name,parameters,position:{x,y}}],
        edges:[{id,source,source_port,target,target_port}]},
 settings:{epochs:8,batch_size:32,learning_rate:0.003,seed:42,device:"cpu",record_trace:false,save_model:true},
 datasets:[{id,name,kind:"npz"|"csv"|"image_folder",path:"datasets/<id>/...",options:{},...}],
 active_model_run_id:null|string}
```

`STUDIO_HOME` is the app data root (default repo-local `.studio`). Every project lives under `projects/<uuid>/`. Data paths, run outputs, traces, models and optional intermediate workdirs are relative to that project; resolve and containment-check including symlinks, reject absolute/drive/traversal writes. Shared registry `modules/` is only populated by explicit import/publish actions. Input data may be explicitly imported/copied from a chosen external file/folder. Every run owns a new immutable graph/config snapshot and unique run directory. Graph changes cannot overwrite an in-flight run or silently reuse incompatible weights.

## Nodes (uniform UI, internal type for execution only)

`input`: no in, out `out`; parameters `train_dataset`, `validation_dataset`, `test_dataset`, `run_dataset` (dataset IDs, nullable). Train requires train+validation; optional test only evaluated after final training. Run requires run_dataset (demo binds held-out test explicitly). Missing bindings are validation errors attached to input node.

`normalize`: in `in`, out `out`; parameters `method:"divide"|"standard"`, `divisor:16`, optional `workdir`. Standard fits ONLY training data; frozen state reused on validation/test/run. Divide is deterministic.

`flatten`: in `in`, out `out`; optional workdir. Preserve sample identity.

`network`: in `in`, out `out`; parameters `architecture:[{type:"flatten"},{type:"linear",out_features:64},{type:"relu"},{type:"linear",out_features:"auto"}]`, `task:"classification"|"regression"`, optional `frozen:false`, optional workdir. Support editable sequential architecture including flatten/linear/relu/tanh/sigmoid/dropout/conv2d/maxpool2d/adaptive_avg_pool2d as feasible. Built-in MLP/CNN are presets of the same type. Validate architecture with actual input shape before long work. Data batch contains features, labels, IDs, predictions; network output features can be scores, and prediction details retained.

`route`: in `in`, out `match` and `other`; parameters `classes:[0]` (predicted-label membership). Actually partition samples using current predictions; keep rows, labels and IDs aligned. Useful for visible category paths.

`output`: in `in`, no out; parameters `task:"classification"|"regression"|"values"`, `output_dir:"outputs"`, `format:"jsonl"|"csv"`. Outputs written only below this project's chosen output_dir plus run_id/node_id. Show class counts or numeric outputs. Unknown truth labels remain unknown.

`module`: in `in`, out `out`; parameters `module_id`, `trainable:false`. A shared reusable callable may contain one operation, a trained network, or an encapsulated graph. UI uses its name and mini internal topology icon, not forced algorithm/model categories. Registry expands callable body into namespaced nodes and emits `display_node_id` for the containing module; internal node details remain inspectable. Initial capsule export supports one input and one output boundary; interior may be DAG. Export strips source data bindings and project output/workdir paths.

Each built-in catalog record:
`{type,name,description,inputs:[{name,kind}],outputs:[{name,kind}],defaults,icon,presets?:[]}`.
Shared modules add `module_id`, `name`, `mini_graph:{nodes,edges}`, `ready_for_run`.

## Dataset descriptors / engine loading

`data.load_dataset(project_dir: Path, descriptor: dict, require_labels: bool=True) -> Dataset` with attributes `X` numpy.float32 (N,...), `y` numpy array or None, `sample_ids` list[str], `class_names` list optional, `metadata` dict. Accept NPZ keys X/y/ids (`allow_pickle=False`), CSV numeric feature columns + optional label column/id column (options), image folders whose class subdirs label PNG/JPEG; image options size [H,W], channels 1|3, labels_optional for inference. Input values must be finite and arrays shape-compatible. At least two classes for classification training. IDs are stable within dataset and distinguish dataset origin.

Project template `digits` copies sklearn's small 8x8 digits into project-local stratified disjoint train/validation/test NPZ (roughly 800/200/200 samples for fast demo). Preset graph input→normalize(divisor16)→network→output. Run binds test explicitly. `regression` template uses clearly labelled synthetic numeric data, separate splits, an MLP with output_features auto=1, MSE. `blank` creates input→network→output with empty data bindings so pressing Train highlights missing addresses.

## Core interface

`catalog.builtin_catalog() -> list[dict]`

`graph.validate_graph(graph, mode="train", datasets=None, model_available=False) -> {valid,errors:[{node_id,field,message}],warnings:[...],order:[ids]}`. Graph structural validation must reject cycles, bad ports/types, multiple input edges at single port, absent mandatory ports. Single source supported in this release; clearly error on unsupported shapes/multiple-source rather than fake handling.

`graph.compile_graph(graph) -> str`: actual node-specific Python function `execute_batch(ctx,batch)` calling `ctx.invoke(...)` in graph order; safe internal variable names and literal encoding, not arbitrary code interpolation. Runtime executes its generated plan for real batches. Input invocation consumes current batch.

`engine.execute(request:dict, emit:Callable[[dict],None]) -> dict`:
```
request = {
 project_dir: absolute path,
 run_dir: absolute project-owned run directory,
 graph: expanded immutable graph,
 datasets: project dataset descriptors,
 mode:"train"|"run", run_id:string, settings:{...},
 model_dir: previous saved run's model dir or null,
 initial_states: {expanded_node_id: {weights: absolute npz path, metadata: absolute json path}} optional,
 control_path: run_dir/control.json,
 display_nodes: {expanded_node_id: parent_canvas_node_id} optional
}
```

Core owns sequential strictly-increasing event seq from 1. Saves final model states when settings.save_model is true under `run_dir/model/` using numerical NPZ plus JSON metadata, no arbitrary pickle loading. `model/index.json` maps node IDs to metadata/weights; includes graph execution signature excluding positions/data binding paths but including architecture/preprocessing. Run must reject incompatible project models. Imported module states map by namespaced IDs. Training an imported frozen node reuses its state without overwriting shared files; trainable uses a private copy. Training/validation/test use proper train/eval and no_grad semantics. Persist fitted normalizers too. Save final-epoch model (no hidden early-stopping selection).

Result `{mode,metrics,model_saved:boolean,model_dir:string|null,outputs:[{node_id,path,count}],sample_count,node_stats,...}`. Model path is project-relative in returned public result. Process final result saved to run_dir/result.json. Worker CLI `python -m neural_studio.worker --request <request.json>` emits JSONL events to stdout (flush); diagnostics to stderr; exits 0 success, nonzero failure. Root/API validate all file paths before handing request to worker.

## True training traces / timing / queues

Train loops epochs and minibatches, executes compiled plan for each real batch and evaluates validation each epoch, optional test at end. Every sample reaches actual output/route nodes for that pass. Predictions during training belong to that forward pass before its parameter update; annotate epoch/step/model state. Batch loss stays batch-level unless individual losses computed. Evaluation labels may be unknown for run mode.

Events common keys `{schema_version:"0.2",run_id,seq,timestamp,type,mode,phase:"train"|"validation"|"test"|"run",epoch,step,node_id?,display_node_id?,sample_id?,packet_id?,parent_packet_ids?,input_port?,output_port?,preview?,details?}`.

Types: run_started/run_finished/run_failed/run_paused/run_resumed/run_cancelled, node_started/node_finished/node_stats, sample_entered/sample_emitted/sample_decided, epoch_metrics, model_saved. Prediction details `{prediction,truth,correct,probabilities?}` bounded; null truth => null correct. Image preview a small pixel grid or bounded thumbnail/shape; never whole large tensor per event.

Stats per node `{queue_depth,active_samples,processed_samples,mean_service_ms,p95_service_ms,last_service_ms,timing_scope:"batch",last_batch_size}`. Measure perf_counter with device sync when required. Batch service time and amortized per-item time must be labelled; do not claim batch division is exact independent sample latency. Keep real queue bookkeeping: ready packets enqueued minus consumed, not random animation or future-not-arrived dataset rows. End-to-end elapsed may include waiting. Serial batch pipeline is acceptable; report its real small queues honestly. UI playback speed never affects measured computation.

Control file `{state:"running"|"paused"|"cancelled",step_token:int}`. At batch safe points core checks state; paused waits, new step_token permits one batch. Emit paused/resumed only when actually reached safe point. Cancel honoured at safe point. Do not mislabel animation pause as execution pause.

## API consumed by frontend

- GET `/api/health`
- GET `/api/projects` → `{projects:[project summaries]}`
- POST `/api/projects` `{name,template:"blank"|"digits"|"regression"}` → project
- GET `/api/projects/{pid}` → project
- PUT `/api/projects/{pid}` `{name?,graph?,settings?,expected_revision?}` → project
- GET `/api/catalog` → `{modules:[builtins + registry modules]}`
- GET `/api/projects/{pid}/datasets` → `{datasets:[...]}`
- POST `/api/projects/{pid}/datasets/upload` multipart `files` list, `kind`, `options` JSON string → dataset descriptor (relative file paths from webkitdirectory accepted safely)
- POST `/api/projects/{pid}/datasets/import-path` `{path,kind,options}` → copied project dataset descriptor
- GET `/api/projects/{pid}/datasets/{did}/preview` → `{count,shape,labels,samples:[{sample_id,label,preview}],...}`
- POST `/api/projects/{pid}/validate` `{graph?,mode,settings?}` → validation object (HTTP200 valid false for correctable user graph errors)
- POST `/api/projects/{pid}/runs` `{graph?,mode,settings?}` → `{run_id,status,recording}`; invalid input 422 detail validation object
- GET `/api/projects/{pid}/runs` → `{runs:[...]}`
- GET `/api/projects/{pid}/runs/{rid}` → `{run_id,status,mode,recording,result,error,metrics,node_stats,last_seq,graph,...}`
- GET `/api/projects/{pid}/runs/{rid}/events?after=0&limit=500&sample_id=...` → `{events,first_seq,last_seq,gap,status,recording,partial?,has_more?,next_after?}`; saved records accessible after restart; after=last consumed seq, never silently skip backlog
- POST `/api/projects/{pid}/runs/{rid}/control` `{action:"pause"|"resume"|"step"|"cancel"}` → acknowledged/requested state
- PATCH `/api/projects/{pid}/runs/{rid}/recording` `{enabled:boolean}` → `{recording,effective_after_seq}`
- GET `/api/projects/{pid}/runs/{rid}/files` → `{files:[{path,name,size}]}`
- GET `/api/projects/{pid}/file?path=<relative>` → download project-owned output only (no escaping)
- POST `/api/projects/{pid}/modules` `{name,include_weights:true|false}` → registry metadata; exports callable stripped of project paths, using saved compatible model if requested
- GET `/api/modules/{mid}/download` → .nfmodule package
- POST `/api/modules/import` multipart file → registry metadata; safe zip, JSON+NPZ, no arbitrary Python execution
- GET `/api/projects/{pid}/export` → .nfproject backup (project-owned files, exclude transient run buffers/locks as appropriate)
- POST `/api/projects/import` multipart file → independent new project
- POST `/api/projects/{pid}/compile` `{graph?}` → `{source}`

Static built frontend served by FastAPI when `frontend/dist` exists. Production-local launch one backend process on127.0.0.1:8765; Vite development proxy /api→8765. Never publicly publish app in this task.

## UI essentials

Home with new/open recent/import project. Canvas unified module library; icons for built-ins, mini topology for capsule; rename modules. Mode switch 训练/运行. Input inspector dataset import/select per split; node turns red with actionable missing-path errors. Network inspector friendly layer list with add/remove/type/units plus JSON advanced fallback; two presets MLP/CNN. Output classification/regression/values and project-relative folder. Per-node workdir opt-in. Run toolbar training settings, save model, record toggle, actual pause/continue/one-batch/cancel and separate playback controls. Metrics chart, per-node real timing/queue counts, sample trajectories with actual labels and selected output, historical recorded runs. Keep chart and trace rendering bounded while durable full trace may be larger. Save/reopen and project isolation are mandatory. No UI buttons claiming unimplemented behavior.
