import {useCallback,useEffect,useMemo,useRef,useState} from 'react';
import {ReactFlow,Background,Controls,applyNodeChanges,applyEdgeChanges,type Connection,type NodeChange,type EdgeChange,type ReactFlowInstance} from '@xyflow/react';
import {ApiError,api,download,downloadUrl,errorText,errorsFrom,post,projectPath,runPath} from './api';
import {ModuleTile,StudioNode,StudioEdge,portsFor} from './FlowComponents';
import {Inspector,SettingsInspector} from './Inspector';
import {DatasetDialog} from './DatasetDialog';
import {TracePanel} from './TracePanel';
import {ClassificationResults} from './ClassificationResults';
import {Modal} from './Modal';
import {classificationSignature,needsClassification,preserveGraphPresentation,routeEdit,resolutionsForGraph,outputRoute,type ClassificationPreview,type ClassResolution,type ClassificationLabel,type RouteUpdate} from './classification';
import {CustomModuleDialog,CodeTrustDialog} from './CustomModuleDialog';
import {FlowTimeline,visibleTransits,type Transit} from './flowTimeline';
import './game-workspace.css';
import {ACTIVE_STATUSES,DEFAULT_SETTINGS,STATUS_NAMES,type Dataset,type Definition,type EventBatch,type FlowEdge,type FlowNode,type Graph,type Json,type Metric,type Mode,type NodeStats,type Project,type RunInfo,type Settings,type TraceEvent,type Validation,type ValidationError} from './types';

const nodeTypes={module:StudioNode},edgeTypes={trace:StudioEdge};
const MAX_EVENTS=10000;
const marker=undefined;
const fallback=(type:string):Definition=>({type,name:type,description:'未在当前模块目录找到定义。',inputs:type==='input'?[]:[{name:'in',kind:'batch'}],outputs:type==='output'?[]:[{name:'out',kind:'batch'}],defaults:{}});
function definitionFor(node:{type:string;parameters:Json},catalog:Definition[]){return catalog.find(d=>d.type===node.type&&(node.type!=='module'||(d.module_id||d.id)===node.parameters.module_id))||fallback(node.type);}
function toNodes(graph:Graph,catalog:Definition[]):FlowNode[]{return graph.nodes.map((n,i)=>({id:n.id,type:'module',position:n.position||{x:60+i*290,y:180},data:{spec:definitionFor(n,catalog),name:n.name||definitionFor(n,catalog).name,parameters:n.parameters||{}}}));}
function toEdges(graph:Graph):FlowEdge[]{return graph.edges.map(e=>({id:e.id,source:e.source,target:e.target,sourceHandle:e.source_port,targetHandle:e.target_port,type:'trace',markerEnd:marker}));}
function motionEdges(edges:FlowEdge[],nodes:FlowNode[]):FlowEdge[]{
 return edges.map(edge=>{const source=nodes.find(n=>n.id===edge.source),target=nodes.find(n=>n.id===edge.target);if(!source||!target)return edge;const width=source.measured?.width||Math.max(216,Math.min(320,window.innerWidth*.17))*.8;const distance=Math.hypot(target.position.x-source.position.x-width+14,target.position.y-source.position.y);return {...edge,data:{travelMs:Math.max(180,Math.min(5000,distance/120*1000))}};});
}
function normalizeMetrics(input:unknown):Metric[]{
 if(Array.isArray(input))return input.flatMap(normalizeMetrics);
 if(!input||typeof input!=='object')return [];
 const o=input as Json;
 if(typeof o.phase==='string'&&(typeof o.loss==='number'||typeof o.accuracy==='number'||typeof o.mae==='number'))return [{...o,phase:o.phase,epoch:Number(o.epoch||0)} as Metric];
 return Object.entries(o).flatMap(([key,value])=>{if(value&&typeof value==='object'&&!Array.isArray(value)&&['train','validation','test','run'].includes(key))return normalizeMetrics({...value,phase:key});return normalizeMetrics(value);});
}
function mergeMetrics(previous:Metric[],next:Metric[]){const merged=new Map<string,Metric>();for(const m of [...previous,...next])merged.set(m.phase+':'+m.epoch+':'+(m.node_id||''),m);return [...merged.values()].slice(-1500);}
function publicName(event:TraceEvent){return event.display_node_id||event.node_id;}
function canonical(value:unknown):string{return JSON.stringify(value,(_key,item)=>item&&typeof item==='object'&&!Array.isArray(item)?Object.fromEntries(Object.keys(item).sort().map(key=>[key,item[key]])):item);}
function editableDocument(project:Project){return canonical({name:project.name,graph:project.graph,settings:project.settings});}

export function Workspace({project,catalog,onCatalogRefresh,onMetadata,onHome}:{project:Project;catalog:Definition[];onCatalogRefresh:()=>Promise<Definition[]>;onMetadata:(p:Project)=>void;onHome:()=>Promise<void>}){
 const [name,setName]=useState(project.name);
 const [revision,setRevision]=useState(project.revision);
 const editBaseline=useRef(project);
 const [saveConflict,setSaveConflict]=useState<'choice'|'discard'|null>(null);
 const [nodes,setNodes]=useState<FlowNode[]>(()=>toNodes(project.graph,catalog));
 const [edges,setEdges]=useState<FlowEdge[]>(()=>toEdges(project.graph));
 const [settings,setSettings]=useState<Settings>({...DEFAULT_SETTINGS,...project.settings});
 const [datasets,setDatasets]=useState(project.datasets||[]);
 const [activeModel,setActiveModel]=useState(project.active_model_run_id);
 const [selectedId,setSelectedId]=useState<string|undefined>();
 const [inspectorOpen,setInspectorOpen]=useState(false);
 const [detailsOpen,setDetailsOpen]=useState(false);
 const [resultsNode,setResultsNode]=useState<{id:string;name:string}|null>(null);
 const [codeOpen,setCodeOpen]=useState(false);
 const [reviewModule,setReviewModule]=useState<string|null>(null);
 const [libraryTab,setLibraryTab]=useState<'base'|'custom'>('base');
 const [transits,setTransits]=useState<Transit[]>([]);
 const [sampleTrace,setSampleTrace]=useState<{sampleId:string;events:TraceEvent[];transits:Transit[];duration:number;gap:boolean;partial:boolean}|null>(null);
 const timeline=useRef(new FlowTimeline());
 const [playhead,setPlayhead]=useState(0);
 const playheadRef=useRef(0);
 const [inspectorTab,setInspectorTab]=useState<'module'|'settings'>('module');
 const [mode,setMode]=useState<Mode>(project.active_model_run_id?'run':'train');
 const editModeBeforeHistory=useRef<Mode>(project.active_model_run_id?'run':'train');
 const [dirty,setDirty]=useState(false);
 const [busy,setBusy]=useState(true);
 const [desktopClosing,setDesktopClosing]=useState(false);
 const [message,setMessage]=useState({text:'选择输入数据与模块结构，然后开始训练。',error:false});
 const [errors,setErrors]=useState<ValidationError[]>([]);
 const [warnings,setWarnings]=useState<string[]>([]);
 const [classResolutions,setClassResolutions]=useState<ClassResolution[]>([]);
 const [classificationMode,setClassificationMode]=useState<Mode>(project.active_model_run_id?'run':'train');
 const preparedClassification=useRef<string|null>(null);
 const initialClassification=useRef(true);
 const [classificationReady,setClassificationReady]=useState(false);
 const [search,setSearch]=useState('');
 const [runId,setRunId]=useState<string|null>(null);
 const [run,setRun]=useState<RunInfo|null>(null);
 const [events,setEvents]=useState<TraceEvent[]>([]);
 const [focusedEvents,setFocusedEvents]=useState<TraceEvent[]>([]);
 const [metrics,setMetrics]=useState<Metric[]>([]);
 const [stats,setStats]=useState<Record<string,NodeStats>>({});
 const [sample,setSample]=useState('');
 const [phase,setPhase]=useState('all');
 const [selectedSeq,setSelectedSeq]=useState<number|null>(null);
 const [playing,setPlaying]=useState(false);
 const [speed,setSpeed]=useState(1);
 const [gap,setGap]=useState(false);
 const [truncated,setTruncated]=useState(false);
 const [partial,setPartial]=useState(false);
 const [history,setHistory]=useState<RunInfo[]>([]);
 const [historyGraph,setHistoryGraph]=useState<Graph|null>(null);
 const [historyNodes,setHistoryNodes]=useState<FlowNode[]|null>(null);
 const [files,setFiles]=useState<Array<{path:string;name:string;size?:number}>>([]);
 const [recording,setRecording]=useState(false);
 const [recordPending,setRecordPending]=useState(false);
 const [controlPending,setControlPending]=useState<string|null>(null);
 const [monitorKey,setMonitorKey]=useState(0);
 const [disconnected,setDisconnected]=useState(false);
 const [importBinding,setImportBinding]=useState<{nodeId:string;binding:string;sourceIndex?:number}|null>(null);
 const [publishOpen,setPublishOpen]=useState(false);
 const [publishName,setPublishName]=useState(project.name);
 const [includeWeights,setIncludeWeights]=useState(Boolean(project.active_model_run_id));
 const [published,setPublished]=useState<Json|null>(null);
 const [source,setSource]=useState<string|null>(null);
 const instance=useRef<ReactFlowInstance<FlowNode,FlowEdge>|null>(null);
 const canvasRef=useRef<HTMLDivElement>(null);
 const moduleImport=useRef<HTMLInputElement>(null);
 const graphVersion=useRef(0);
 const recordVersion=useRef(0);
 const recordingBusy=useRef(false);
 const active=!!run&&ACTIVE_STATUSES.includes(run.status);
 const historical=historyGraph!==null;
 const shownSettings=historical&&run?.settings?run.settings:settings;
 const locked=busy||desktopClosing||active||historical;
 const modalOpen=inspectorOpen||detailsOpen||!!resultsNode||codeOpen||!!reviewModule||!!importBinding||publishOpen||source!==null||saveConflict!==null;
 const canvasLocked=locked||modalOpen;
 const report=useCallback((text:string,error=false)=>setMessage({text,error}),[]);
 const graph=useCallback(():Graph=>({format_version:'0.2',nodes:nodes.map(n=>({id:n.id,type:n.data.spec.type,name:n.data.name,parameters:n.data.parameters,position:n.position})),edges:edges.map(e=>({id:e.id,source:e.source,target:e.target,source_port:e.sourceHandle||'out',target_port:e.targetHandle||'in'}))}),[nodes,edges]);

 useEffect(()=>{let cancelled=false;(async()=>{try{const result=await api<{runs:RunInfo[]}>(projectPath(project.id)+'/runs');if(cancelled)return;setHistory(result.runs);const current=result.runs.find(r=>ACTIVE_STATUSES.includes(r.status));if(current){initialClassification.current=false;const info=await api<RunInfo>(runPath(project.id,current.run_id));if(cancelled)return;if(info.graph){setNodes(toNodes(info.graph,catalog));setEdges(toEdges(info.graph));preparedClassification.current=classificationSignature(info.graph,info.mode);}setRun(info);setRunId(info.run_id);setMode(info.mode);setClassificationMode(info.mode);setRecording(info.recording);setSettings(old=>({...old,record_trace:info.recording}));setMetrics(normalizeMetrics(info.metrics??info.result?.metrics));setStats(info.node_stats||{});report('已恢复当前实际运行，使用其冻结画布；可以继续观察、暂停或取消计算。');}setClassificationReady(true);}catch(e){if(!cancelled)report('读取运行状态失败：'+errorText(e),true);}finally{if(!cancelled)setBusy(false);}})();return()=>{cancelled=true;};},[project.id]);

 const resetTrace=useCallback(()=>{graphVersion.current++;timeline.current=new FlowTimeline();setTransits([]);setSampleTrace(null);setPlayhead(0);playheadRef.current=0;setRunId(null);setRun(null);setEvents([]);setFocusedEvents([]);setMetrics([]);setStats({});setSelectedSeq(null);setPlaying(false);setSample('');setPhase('all');setGap(false);setTruncated(false);setPartial(false);setWarnings([]);setFiles([]);setHistoryGraph(null);setHistoryNodes(null);setDisconnected(false);setControlPending(null);},[]);
 function markEdit(){resetTrace();setDirty(true);}
 const refreshMetadata=useCallback(async()=>{const updated=await api<Project>(projectPath(project.id));
  // A dataset import changes revision too. Only acknowledge that revision if
  // the editable document still matches the last saved/loaded baseline.
  if(editableDocument(updated)===editableDocument(editBaseline.current)){setRevision(updated.revision);editBaseline.current=updated;}
  setDatasets(updated.datasets||[]);setActiveModel(updated.active_model_run_id);onMetadata(updated);return updated;
 },[project.id,onMetadata]);
 async function requestClassification(snapshot:Graph,requestedMode:Mode,routeUpdates?:RouteUpdate[]){
  if(!needsClassification(snapshot))return {graph:snapshot,changed:false,preserved_output:true,resolutions:[],warnings:[]} as ClassificationPreview;
  return post<ClassificationPreview>(projectPath(project.id)+'/classification-outputs/preview',{graph:snapshot,mode:requestedMode,synchronize:true,...(routeUpdates?{route_updates:routeUpdates}:{})});
 }
 function applyClassification(result:ClassificationPreview,current:Graph,requestedMode:Mode,requested:Graph=current){
  const prepared=preserveGraphPresentation(result.graph,current,requested);
  preparedClassification.current=classificationSignature(prepared,requestedMode);
  if(canonical(prepared)!==canonical(current)){markEdit();setNodes(toNodes(prepared,catalog));setEdges(toEdges(prepared));}
  setClassResolutions(resolutionsForGraph(result));
  setWarnings([...new Set([...(result.warnings||[]),...(result.resolutions||[]).filter(item=>item.status==='unresolved').map(item=>item.reason||'分类类别尚无法确定，请打开分类模块设置。')])]);
  return prepared;
 }
 async function prepareWorking(snapshot:Graph,requestedMode:Mode){return applyClassification(await requestClassification(snapshot,requestedMode),snapshot,requestedMode);}
 async function save(snapshot?:Graph){
  const savedGraph=snapshot||(!active&&!historical?await prepareWorking(graph(),classificationMode):graph());
  const version=graphVersion.current;
  try{const saved=await api<Project>(projectPath(project.id),{method:'PUT',body:JSON.stringify({name,graph:savedGraph,settings,expected_revision:revision})});setRevision(saved.revision);editBaseline.current=saved;onMetadata(saved);if(version===graphVersion.current)setDirty(false);return saved;}
  catch(error){if(error instanceof ApiError&&error.status===409)setSaveConflict('choice');throw error;}
 }
 // Reconcile only the editable working document. Stale responses, active runs,
 // historical snapshots and unrelated modal/save operations cannot replace it.
 const liveClassification=useRef({graph:graph(),mode:classificationMode,blocked:locked});
 liveClassification.current={graph:graph(),mode:classificationMode,blocked:locked};
 useEffect(()=>{
  const snapshot=graph(),key=classificationSignature(snapshot,classificationMode);
  if(!classificationReady||locked||!needsClassification(snapshot)||preparedClassification.current===key)return;
  let cancelled=false;
  const timer=setTimeout(()=>{void requestClassification(snapshot,classificationMode).then(result=>{
   const current=liveClassification.current;
   if(cancelled||current.blocked||classificationSignature(current.graph,current.mode)!==key)return;
   const fitInitial=initialClassification.current&&result.graph.nodes.some(node=>!current.graph.nodes.some(existing=>existing.id===node.id));
   initialClassification.current=false;
   applyClassification(result,current.graph,classificationMode,snapshot);
   if(fitInitial)setTimeout(()=>instance.current?.fitView({padding:.15,maxZoom:1}),80);
  }).catch(error=>{if(!cancelled){preparedClassification.current=key;setWarnings(['分类输出准备失败：'+errorText(error)+'。可在分类模块设置、检查或执行时重试。']);}});},350);
  return()=>{cancelled=true;clearTimeout(timer);};
 },[nodes,edges,classificationMode,classificationReady,locked]);

 async function reloadAfterConflict(){setBusy(true);
  try{const updated=await api<Project>(projectPath(project.id));const current=await findActiveRun();resetTrace();setName(updated.name);setNodes(toNodes(updated.graph,catalog));setEdges(toEdges(updated.graph));setSettings({...DEFAULT_SETTINGS,...updated.settings});setRevision(updated.revision);editBaseline.current=updated;setDatasets(updated.datasets||[]);setActiveModel(updated.active_model_run_id);onMetadata(updated);setDirty(false);setErrors([]);setSaveConflict(null);setDetailsOpen(false);setInspectorOpen(false);if(current)restoreActiveRun(current);else{setMode(classificationMode);}report('已按确认丢弃本地草稿，并载入最新保存版本。');}
  catch(error){report('重新载入失败，草稿仍保留：'+errorText(error),true);}
  finally{setBusy(false);}
 }
 useEffect(()=>{const desktop=window.neuralDesktop;if(!desktop)return;
  const removeClose=desktop.onPrepareClose(async()=>{
   if(busy)return {ok:false,error:'当前操作尚未完成，请稍后再退出。'};
   setDesktopClosing(true);
   try{if(dirty)await save();return {ok:true};}
   catch(e){setDesktopClosing(false);report('退出前保存失败：'+errorText(e),true);return {ok:false,error:errorText(e)};}
  });
  const removeCancel=desktop.onCloseCancelled(()=>setDesktopClosing(false));
  return()=>{removeClose();removeCancel();};
 });
 useEffect(()=>{const onReconnect=()=>{setDisconnected(false);setMonitorKey(k=>k+1);report('本地服务已重启。当前画布已保留，请保存项目；上次未完成的运行会标记为中断。');};window.addEventListener('studio-backend-reconnected',onReconnect);return()=>window.removeEventListener('studio-backend-reconnected',onReconnect);},[report]);
 async function saveClick(){setBusy(true);try{await save();report('项目已保存。数据、设置与结果目录保持项目隔离。');}catch(e){report(errorText(e),true);}finally{setBusy(false);}}
 async function home(){setBusy(true);try{if(dirty)await save();await onHome();}catch(e){report(errorText(e),true);}finally{setBusy(false);}}
 function changeMode(next:Mode){if(locked)return;resetTrace();setErrors([]);setMode(next);setClassificationMode(next);report(next==='train'?'训练模式：检查训练与验证数据，设置轮数和网络结构。':'运行模式：使用已保存的兼容模型，选择运行数据。');}
 function editParams(id:string,parameters:Json){if(locked)return;const node=nodes.find(n=>n.id===id);if(node?.data.spec.type==='route'){void editRoute(id,parameters);return;}markEdit();if(node){const inputs=portsFor(node.data.spec,parameters,'inputs').map(p=>p.name),outputs=portsFor(node.data.spec,parameters,'outputs').map(p=>p.name);setEdges(old=>old.filter(e=>(e.source!==id||outputs.includes(e.sourceHandle||'out'))&&(e.target!==id||inputs.includes(e.targetHandle||'in'))));}setNodes(old=>old.map(n=>n.id===id?{...n,data:{...n.data,parameters}}:n));setErrors(old=>old.filter(e=>e.node_id!==id));}
 function editNodeName(id:string,value:string){if(locked)return;markEdit();setNodes(old=>old.map(n=>n.id===id?{...n,data:{...n.data,name:value}}:n));}
 function remove(id:string){if(locked)return;markEdit();setNodes(old=>old.filter(n=>n.id!==id));setEdges(old=>old.filter(e=>e.source!==id&&e.target!==id));setSelectedId(undefined);}
 function add(spec:Definition,drop?:{x:number;y:number}){if(locked)return;markEdit();const id=spec.type+'-'+crypto.randomUUID().slice(0,8);const rect=canvasRef.current?.getBoundingClientRect();let position=drop||instance.current?.screenToFlowPosition({x:(rect?.x||260)+(rect?.width||800)/2-110,y:(rect?.y||180)+160})||{x:100,y:100};if(!drop){let tries=0;while(tries++<30&&nodes.some(n=>Math.abs(n.position.x-position.x)<230&&Math.abs(n.position.y-position.y)<160))position={x:position.x+(tries%4===0?250:0),y:position.y+(tries%4===0?-540:180)};}setNodes(old=>[...old,{id,type:'module',position,data:{spec,name:spec.name,parameters:structuredClone(spec.defaults||{})}}]);setSelectedId(id);setInspectorTab('module');}
 function onNodesChange(changes:NodeChange<FlowNode>[]){const allowed=canvasLocked?changes.filter(c=>c.type==='dimensions'||c.type==='select'):changes;if(historical){if(allowed.length)setHistoryNodes(old=>applyNodeChanges(allowed,old||[]));return;}if(allowed.some(c=>c.type==='remove'))markEdit();else if(allowed.some(c=>c.type==='position'))setDirty(true);if(allowed.length)setNodes(old=>applyNodeChanges(allowed,old));}
 function onEdgesChange(changes:EdgeChange<FlowEdge>[]){const allowed=canvasLocked?changes.filter(c=>c.type==='select'):changes;if(allowed.some(c=>c.type==='remove'))markEdit();if(allowed.length)setEdges(old=>applyEdgeChanges(allowed,old));}
 function connect(c:Connection){if(canvasLocked)return;if(edges.some(e=>e.target===c.target&&e.targetHandle===c.targetHandle)){report('这个输入口已经有连线，请先移除原连接。',true);return;}markEdit();setEdges(old=>[...old,{...c,id:'edge-'+crypto.randomUUID(),type:'trace',markerEnd:marker}]);setErrors([]);}

 async function editRoute(id:string,parameters:Json){
  if(locked)return;setBusy(true);
  try{const snapshot=graph();const edit=routeEdit(snapshot,id,parameters);const prepared=await requestClassification(edit.graph,classificationMode,[edit.update]);applyClassification(prepared,snapshot,classificationMode);setErrors(old=>old.filter(error=>error.node_id!==id));report('分类配置已应用；同类别的已有连线保持关联。');}
  catch(error){report(errorText(error),true);}finally{setBusy(false);}
 }
 async function prepareOutput(classes?:ClassificationLabel[]){
  if(locked||!selectedId)return;setBusy(true);
  try{const snapshot=graph();const result=await post<ClassificationPreview>(projectPath(project.id)+'/classification-outputs/preview',{graph:snapshot,mode:classificationMode,synchronize:true,output_node_id:selectedId,...(classes?{classes}:{})});const prepared=applyClassification(result,snapshot,classificationMode);const route=outputRoute(prepared,selectedId);if(route){setSelectedId(route.id);report('分类出口已准备，可在当前模块设置调整类别。');}else report(result.warnings?.join('；')||'类别尚无法确定，请指定类别或检查数据、模型连接。',true);}
  catch(error){report(errorText(error),true);}finally{setBusy(false);}
 }
 async function validateCurrent(){setBusy(true);try{const snapshot=await prepareWorking(graph(),mode);setClassificationMode(mode);const v=await post<Validation>(projectPath(project.id)+'/validate',{graph:snapshot,mode,settings});setErrors(v.errors||[]);setWarnings(old=>[...new Set([...old,...(v.warnings||[]).map(errorText)])]);if(!v.valid){const target=v.errors?.find(e=>e.node_id)?.node_id;if(target)setSelectedId(target.split('::')[0]);setInspectorTab('module');setInspectorOpen(true);report(v.errors.map(e=>e.message).join('；'),true);}else report('检查通过，当前数据绑定与模块结构可执行。');return v.valid;}catch(e){report(errorText(e),true);setErrors(errorsFrom(e));return false;}finally{setBusy(false);}}

 async function start(){
  resetTrace();let version=graphVersion.current;setBusy(true);setErrors([]);
  try{
   const snapshot=await prepareWorking(graph(),mode);setClassificationMode(mode);version=graphVersion.current;
   const v=await post<Validation>(projectPath(project.id)+'/validate',{graph:snapshot,mode,settings});
   setWarnings((v.warnings||[]).map(errorText));
   if(!v.valid){setErrors(v.errors||[]);const target=v.errors?.find(e=>e.node_id)?.node_id;if(target)setSelectedId(target.split('::')[0]);setInspectorTab('module');setInspectorOpen(true);report(v.errors.map(e=>e.message).join('；'),true);return;}
   await save(snapshot);
   const result=await post<{run_id:string;status:RunInfo['status'];recording:boolean}>(projectPath(project.id)+'/runs',{graph:snapshot,mode,settings});
   if(version!==graphVersion.current)return;
   setRecording(result.recording);setRun({run_id:result.run_id,status:result.status,recording:result.recording,mode});setRunId(result.run_id);setPlaying(mode==='run'||settings.training_replay);report(mode==='train'?(settings.training_replay?'训练已提交，已开启训练回放。':'训练已提交，训练回放已关闭；仍会保留指标和分类结果。'):'运行已提交，正在使用保存状态处理输入数据。');
  }catch(e){if(version===graphVersion.current){report(errorText(e),true);setErrors(errorsFrom(e));}}finally{setBusy(false);}
 }

 useEffect(()=>{
  if(!runId)return;let cancelled=false;const version=graphVersion.current;
  (async()=>{
   let after=0;let polls=0;let terminalMetadataLoaded=false;
   try{
    while(!cancelled&&version===graphVersion.current){
     const recVersion=recordVersion.current;
     const batch=await api<EventBatch>(runPath(project.id,runId)+'/events?after='+after+'&limit=1000');
     if(cancelled||version!==graphVersion.current)return;
     if(batch.gap)setGap(true);if(batch.partial)setPartial(true);
     if(!recordingBusy.current&&recVersion===recordVersion.current)setRecording(batch.recording);
     if(batch.events.length){
      after=batch.next_after??batch.events[batch.events.length-1].seq;
      const added=timeline.current.append(batch.events,motionEdges(historyGraph?toEdges(historyGraph):edges,historyNodes||nodes),playheadRef.current);
      if(added.length)setTransits(old=>old.concat(added));
      setEvents(old=>{const map=new Map<number,TraceEvent>();for(const e of [...old,...batch.events])map.set(e.seq,e);const all=[...map.values()].sort((a,b)=>a.seq-b.seq);if(all.length>MAX_EVENTS){setTruncated(true);return all.slice(-MAX_EVENTS);}return all;});
      const nextMetrics=batch.events.filter(e=>e.type==='epoch_metrics').flatMap(e=>normalizeMetrics({...e.details,phase:e.phase??e.details?.phase,epoch:e.epoch??e.details?.epoch}));
      if(nextMetrics.length)setMetrics(old=>mergeMetrics(old,nextMetrics));
      const failure=batch.events.find(e=>e.type==='run_failed'&&e.node_id);
      if(failure)setErrors([{node_id:publicName(failure),field:'runtime',message:errorText(failure.details?.error||failure.details?.message||'模块执行失败')}]);
      const statEvents=batch.events.filter(e=>e.type==='node_stats'&&e.node_id&&e.details);
      if(statEvents.length)setStats(old=>{const next={...old};for(const e of statEvents)next[e.node_id!]={...e.details} as unknown as NodeStats;return next;});
     }else if(batch.next_after!==undefined)after=batch.next_after;
     if(++polls%3===0||!ACTIVE_STATUSES.includes(batch.status)){
      const info=await api<RunInfo>(runPath(project.id,runId));
      if(cancelled||version!==graphVersion.current)return;
      if(!ACTIVE_STATUSES.includes(info.status)&&!terminalMetadataLoaded){await refreshMetadata();terminalMetadataLoaded=true;if(cancelled||version!==graphVersion.current)return;}
      setRun(info);if(!recordingBusy.current&&recVersion===recordVersion.current)setRecording(info.recording);
      const availableMetrics=normalizeMetrics(info.metrics??info.result?.metrics);if(availableMetrics.length)setMetrics(old=>mergeMetrics(old,availableMetrics));
      if(info.node_stats)setStats(old=>({...old,...info.node_stats}));
      if(info.status==='paused')setControlPending(null);
      if(!ACTIVE_STATUSES.includes(info.status)){
       setControlPending(null);
       if(info.error)report(errorText(info.error),true);
       else report(info.status==='completed'?(info.mode==='train'&&info.settings?.training_replay===false?'训练完成，未生成训练回放；点击各输出的查看结果可检查分类对错。':'实际计算完成。可筛选样本、回放路径或查看结果文件。'):STATUS_NAMES[info.status]||info.status);
      }
     }else setRun(old=>old?{...old,status:batch.status}:old);
     if(!ACTIVE_STATUSES.includes(batch.status)&&!batch.has_more&&(after>=batch.last_seq||!batch.events.length)){
      if(!cancelled&&!terminalMetadataLoaded)await refreshMetadata();break;
     }
     await new Promise(resolve=>setTimeout(resolve,batch.events.length>=1000?0:180));
    }
   }catch(e){if(!cancelled&&version===graphVersion.current){setDisconnected(true);setPlaying(false);report('事件连接中断，后端计算状态需重新查询：'+errorText(e),true);}}
  })();return()=>{cancelled=true;};
 },[runId,project.id,monitorKey,report,refreshMetadata]);

 const activeSampleTrace=sampleTrace?.sampleId===sample?sampleTrace:null;
 const observedEvents=activeSampleTrace?.events||events;
 const shownTransits=activeSampleTrace?.transits||transits;
 const visibleEvents=useMemo(()=>observedEvents.filter(e=>(!sample||e.sample_id===sample)&&(phase==='all'||e.phase===phase)),[observedEvents,sample,phase]);
 const sortedTransits=useMemo(()=>[...shownTransits].sort((a,b)=>a.start-b.start),[shownTransits]);
 const duration=activeSampleTrace?.duration??timeline.current.duration;
 useEffect(()=>{
  if(!playing)return;
  let last=performance.now();
  const timer=setInterval(()=>{const now=performance.now();const next=Math.min(duration,playheadRef.current+(now-last)*speed);last=now;playheadRef.current=next;setPlayhead(next);},32);
  return()=>clearInterval(timer);
 },[playing,speed,duration]);
 useEffect(()=>{if(playing&&!active&&duration>0&&playhead>=duration)setPlaying(false);},[playing,active,duration,playhead]);
 const currentTransits=useMemo(()=>visibleTransits(sortedTransits,playhead).filter(t=>(!sample||t.sampleId===sample)&&(phase==='all'||t.event.phase===phase)),[sortedTransits,playhead,sample,phase]);
 const selectedEvent=focusedEvents.find(e=>e.seq===selectedSeq)||observedEvents.find(e=>e.seq===selectedSeq)||shownTransits.find(t=>t.arrival.seq===selectedSeq)?.arrival;
 const canvasNodes=useMemo(()=>historyGraph?(historyNodes||[]):nodes.map(n=>({...n,data:{...n.data,spec:definitionFor({type:n.data.spec.type,parameters:n.data.parameters},catalog)}})),[historyGraph,historyNodes,nodes,catalog]);
 const canvasEdges=useMemo(()=>historyGraph?toEdges(historyGraph):edges,[historyGraph,edges]);
 const drawnNodes=useMemo(()=>canvasNodes.map(n=>({...n,data:{...n.data,onSettings:()=>{setSelectedId(n.id);setInspectorTab('module');setInspectorOpen(true);},onResults:()=>setResultsNode({id:n.id,name:n.data.name}),active:publicName(selectedEvent||({} as TraceEvent))===n.id,event:selectedEvent,stats:stats[n.id],errors:errors.filter(e=>e.node_id===n.id||e.node_id?.startsWith(n.id+'::'))}})),[canvasNodes,selectedEvent,stats,errors]);
 const drawnEdges=useMemo(()=>canvasEdges.map(e=>({...e,data:{packets:currentTransits.filter(t=>t.edgeId===e.id).map(t=>({id:t.id,sampleId:t.sampleId,progress:(playhead-t.start)/(t.end-t.start),event:t.event,arrival:t.arrival,preview:t.preview})),onSample:(event:TraceEvent)=>{void inspectIndividual(event);}}})),[canvasEdges,currentTransits,playhead]);
 const selectedNode=drawnNodes.find(n=>n.id===selectedId);
 const filteredCatalog=catalog.filter(d=>d.type!=='custom_algorithm'&&(d.type!=='module'||!!(d.module_id||d.id||d.defaults.module_id))&&(libraryTab==='custom'?d.type==='module':d.type!=='module')&&(d.name+' '+d.description).toLowerCase().includes(search.toLowerCase()));
 function selectEvent(event:TraceEvent){setSelectedSeq(event.seq);const t=shownTransits.find(t=>t.arrival.seq===event.seq||t.event.seq===event.seq);if(t){playheadRef.current=(t.start+t.end)/2;setPlayhead(playheadRef.current);}if(publicName(event))setSelectedId(publicName(event));}
 function nextEvent(){setPlaying(false);const index=visibleEvents.findIndex(e=>e.seq===selectedSeq);if(visibleEvents.length)selectEvent(visibleEvents[Math.min(visibleEvents.length-1,Math.max(0,index+1))]);}

 async function control(action:'pause'|'resume'|'step'|'cancel'){
  if(!runId)return;setControlPending(action);
  try{await post(runPath(project.id,runId)+'/control',{action});report(action==='pause'?'已请求暂停，等待后端到达批次安全点。':action==='step'?'允许后端执行一个批次；完成后重新暂停。':action==='cancel'?'已请求取消，等待当前安全点。':'已请求继续计算。');if(action==='resume'||action==='step')setControlPending(null);}catch(e){report(errorText(e),true);setControlPending(null);}
 }
 async function changeRecord(enabled:boolean){
  if(recordingBusy.current)return;
  if(!active||!runId){setSettings(old=>({...old,record_trace:enabled}));setDirty(true);report(enabled?'下次执行会持久保存已生成的记录；训练逐样本轨迹还需开启训练回放。':'停止持久保存记录；训练是否生成逐样本轨迹由训练回放开关决定。');return;}
  recordingBusy.current=true;recordVersion.current++;setRecordPending(true);
  try{const ack=await api<{recording:boolean;effective_after_seq:number}>(runPath(project.id,runId)+'/recording',{method:'PATCH',body:JSON.stringify({enabled})});setRecording(ack.recording);setSettings(old=>({...old,record_trace:ack.recording}));setDirty(true);report('记录设置已确认，从序号 '+(ack.effective_after_seq+1)+' 起'+(ack.recording?'保存':'停止保存')+'；此前记录保留。');}catch(e){report(errorText(e),true);}finally{recordingBusy.current=false;setRecordPending(false);}
 }
 async function importedDataset(dataset:Dataset){const binding=importBinding;await refreshMetadata();if(binding){markEdit();setNodes(old=>old.map(n=>n.id===binding.nodeId?{...n,data:{...n.data,parameters:binding.sourceIndex===undefined?{...n.data.parameters,[binding.binding]:dataset.id}:{...n.data.parameters,sources:(n.data.parameters.sources as Json[]).map((source,i)=>i===binding.sourceIndex?{...source,[binding.binding]:dataset.id}:source)}}}:n));setErrors(old=>old.filter(e=>e.node_id!==binding.nodeId));}report('数据已复制到当前项目，并绑定到选择的输入。');}
 async function importModule(file?:File){if(!file)return;setBusy(true);try{const data=new FormData();data.append('file',file);const result=await api<Json>('/api/modules/import',{method:'POST',body:data});await onCatalogRefresh();report('已导入模块：'+String(result.name||result.module_id||result.id));}catch(e){report(errorText(e),true);}finally{setBusy(false);if(moduleImport.current)moduleImport.current.value='';}}
 async function publish(){setBusy(true);try{await save();const result=await post<Json>(projectPath(project.id)+'/modules',{name:publishName.trim()||name,include_weights:includeWeights});setPublished(result);await onCatalogRefresh();report('模块已封装，可从模块库放入其他项目。项目数据与输出地址不会带入共享模块。');}catch(e){report(errorText(e),true);}finally{setBusy(false);}}
 async function exportProject(){setBusy(true);try{if(dirty)await save();downloadUrl(projectPath(project.id)+'/export');report('正在导出项目备份，导入时会生成新的独立项目。');}catch(e){report(errorText(e),true);}finally{setBusy(false);}}
 async function compile(){setBusy(true);try{const result=await post<{source:string}>(projectPath(project.id)+'/compile',{graph:graph()});setSource(result.source);}catch(e){report(errorText(e),true);}finally{setBusy(false);}}
 async function refreshHistory(){try{setHistory((await api<{runs:RunInfo[]}>(projectPath(project.id)+'/runs')).runs);}catch(e){report(errorText(e),true);}}
 async function openHistory(info:RunInfo){if(busy)return;if(!historical)editModeBeforeHistory.current=mode;setBusy(true);try{const detail=await api<RunInfo>(runPath(project.id,info.run_id));resetTrace();setHistoryGraph(detail.graph||graph());setHistoryNodes(toNodes(detail.graph||graph(),catalog));setRun(detail);setRunId(detail.run_id);setMode(detail.mode);setRecording(detail.recording);setMetrics(normalizeMetrics(detail.metrics??detail.result?.metrics));setStats(detail.node_stats||{});setPartial(Boolean(detail.partial));setPlaying(false);report('正在查看这次运行的冻结画布。退出历史后继续编辑当前项目。');setTimeout(()=>instance.current?.fitView({padding:.2,maxZoom:1}),100);}catch(e){report(errorText(e),true);}finally{setBusy(false);}}
 async function findActiveRun(){const result=await api<{runs:RunInfo[]}>(projectPath(project.id)+'/runs');setHistory(result.runs);const current=result.runs.find(item=>ACTIVE_STATUSES.includes(item.status));return current?await api<RunInfo>(runPath(project.id,current.run_id)):null;}
 function restoreActiveRun(info:RunInfo){setRun(info);setRunId(info.run_id);setMode(info.mode);setClassificationMode(info.mode);setRecording(info.recording);setMetrics(normalizeMetrics(info.metrics??info.result?.metrics));setStats(info.node_stats||{});setPartial(Boolean(info.partial));}
 async function exitHistory(){if(busy)return;setBusy(true);try{const current=await findActiveRun();resetTrace();if(current){restoreActiveRun(current);report('已返回当前活动任务，可以继续观察、暂停或停止。');}else{setMode(editModeBeforeHistory.current);report('已返回当前项目编辑画布。');}setTimeout(()=>instance.current?.fitView({padding:.2,maxZoom:1}),60);}catch(error){report('无法确认当前任务状态，仍保留历史视图：'+errorText(error),true);}finally{setBusy(false);}}
 function changeSample(value:string){setSample(value);setSampleTrace(null);setFocusedEvents([]);setSelectedSeq(null);setPlaying(false);playheadRef.current=0;setPlayhead(0);if(!value)report('已恢复该次运行的全部已取得轨迹。');}
 async function loadFiles(){if(!runId)return;try{setFiles((await api<{files:Array<{path:string;name:string;size?:number}>}>(runPath(project.id,runId)+'/files')).files);}catch(e){report(errorText(e),true);}}
 async function inspectIndividual(event:TraceEvent){
  setPlaying(false);setSampleTrace(null);setSelectedSeq(event.seq);setSample(event.sample_id||'');setFocusedEvents([event]);setDetailsOpen(true);
  if(!runId||!event.sample_id)return;
  const version=graphVersion.current;
  try{let after=0;const collected:TraceEvent[]=[];while(true){const batch=await api<EventBatch>(runPath(project.id,runId)+'/events?after='+after+'&limit=1000&sample_id='+encodeURIComponent(event.sample_id));collected.push(...batch.events);const next=batch.next_after??batch.events.at(-1)?.seq??after;if(!batch.has_more||next<=after)break;after=next;}if(version===graphVersion.current)setFocusedEvents(collected.length?collected:[event]);}
  catch(e){if(version===graphVersion.current)report('样本详情读取失败：'+errorText(e),true);}
 }
 async function querySample(){
  if(!runId||active||busy)return;const version=graphVersion.current;setBusy(true);setPlaying(false);
  try{let after=0;let collected:TraceEvent[]=[];let more=true;let anyGap=false;let anyPartial=false;while(more){const batch=await api<EventBatch>(runPath(project.id,runId)+'/events?after='+after+'&limit=1000'+(sample?'&sample_id='+encodeURIComponent(sample):''));anyGap ||= batch.gap;anyPartial ||= Boolean(batch.partial);collected=collected.concat(batch.events);const next=batch.next_after??batch.events.at(-1)?.seq??after;more=Boolean(batch.has_more)||(batch.events.length>=1000&&next<batch.last_seq);if(next<=after)break;after=next;}if(version!==graphVersion.current)return;const queriedTimeline=new FlowTimeline();const loadedTransits=queriedTimeline.append(collected,motionEdges(canvasEdges,canvasNodes));if(sample){setSampleTrace({sampleId:sample,events:collected,transits:loadedTransits,duration:queriedTimeline.duration,gap:anyGap,partial:anyPartial});setFocusedEvents(collected);}else{timeline.current=queriedTimeline;setTransits(loadedTransits);setEvents(collected.slice(-MAX_EVENTS));setSampleTrace(null);setFocusedEvents([]);setTruncated(collected.length>MAX_EVENTS);setGap(anyGap);setPartial(anyPartial);}playheadRef.current=0;setPlayhead(0);setSelectedSeq(collected[0]?.seq??null);report('已读取 '+collected.length+' 条'+(sample?'该样本的':'运行')+'事件。'+(anyPartial?'未记录区间保持缺失。':''));}catch(e){report(errorText(e),true);}finally{setBusy(false);}
 }

 return <div className="workspace-shell game-workspace">
  <header className="game-topbar">
   <button className="game-back" disabled={busy} onClick={()=>void home()} aria-label="保存并返回项目首页">↖</button>
   <div className="game-project"><input aria-label="项目名称" disabled={locked} value={name} onChange={e=>{setName(e.target.value);setDirty(true);}}/><small>{historical?'历史快照':dirty?'未保存':'已保存'}</small></div>
   <div className="mode-switch"><button className={mode==='train'?'selected':''} disabled={locked} onClick={()=>changeMode('train')}>训练</button><button className={mode==='run'?'selected':''} disabled={locked} onClick={()=>changeMode('run')}>运行</button></div>
   <span className="game-run-status">{disconnected?'连接待恢复':run?STATUS_NAMES[run.status]:'等待执行'}</span>
   <button disabled={locked} onClick={()=>void saveClick()}>保存</button>
   <button disabled={locked} onClick={()=>void validateCurrent()}>检查</button>
   <button onClick={()=>{setInspectorTab('settings');setInspectorOpen(true);}}>设置</button>
   <button onClick={()=>setDetailsOpen(true)}>记录 / 结果</button>
   <details className="project-menu"><summary>项目 ▾</summary><div><button disabled={locked} onClick={()=>void exportProject()}>导出项目</button><button disabled={locked} onClick={()=>{setPublishName(name);setIncludeWeights(Boolean(activeModel));setPublished(null);setPublishOpen(true);}}>封装为模块</button><button disabled={locked} onClick={()=>void compile()}>执行代码</button></div></details>
  </header>
  <main className="game-body">
   <section className="canvas" ref={canvasRef} onDragOver={e=>{e.preventDefault();e.dataTransfer.dropEffect='copy';}} onDrop={e=>{e.preventDefault();const payload=e.dataTransfer.getData('application/neural-module');if(!e.dataTransfer.types.includes('application/neural-module')||!/^\d+$/.test(payload))return;const index=Number(payload);if(!canvasLocked&&Number.isSafeInteger(index)&&catalog[index]&&instance.current)add(catalog[index],instance.current.screenToFlowPosition({x:e.clientX,y:e.clientY}));}}>
    <ReactFlow<FlowNode,FlowEdge> nodes={drawnNodes} edges={drawnEdges} nodeTypes={nodeTypes} edgeTypes={edgeTypes} onInit={v=>{instance.current=v;}} onNodesChange={onNodesChange} onEdgesChange={onEdgesChange} onConnect={connect} onNodeClick={(_,n)=>{setSelectedId(n.id);}} onPaneClick={()=>setSelectedId(undefined)} nodesDraggable={!canvasLocked} nodesConnectable={!canvasLocked} deleteKeyCode={canvasLocked?null:['Backspace','Delete']} fitView fitViewOptions={{padding:.2,maxZoom:1}} minZoom={.15} maxZoom={2} snapToGrid snapGrid={[10,10]} colorMode="dark"><Background color="#303f3e" gap={24} size={1.5}/><Controls showInteractive={false}/></ReactFlow>
    {(message.error||warnings.length>0||run?.warnings?.length)?<div className={'canvas-notice '+(message.error?'error':'')} role={message.error?'alert':'status'}>{message.error?message.text:[...new Set([...warnings,...(run?.warnings||[])])].join('；')}</div>:null}
    {currentTransits.length>0&&<div className="canvas-observation">{currentTransits.length} 个数据正在展示 · 点击个体查看</div>}
    {sample&&<button className="sample-filter-chip" onClick={()=>changeSample('')}>样本 {sample.split(':').pop()} × 显示全部</button>}
   </section>
   <aside className="game-library" aria-label="模块库">
    <div className="game-run-controls">{active?<><button className="game-start stop" disabled={controlPending==='cancel'} onClick={()=>void control('cancel')}>{controlPending==='cancel'?'停止中…':'停止'}</button><div className="run-secondary"><button disabled={!!controlPending} onClick={()=>void control(run?.status==='paused'?'resume':'pause')}>{run?.status==='paused'?'继续计算':'暂停计算'}</button><button disabled={run?.status!=='paused'||!!controlPending} onClick={()=>void control('step')}>单步批次</button></div></>:<button className="game-start" disabled={busy||desktopClosing||historical} onClick={()=>void start()}>▶ {mode==='train'?'训练':'运行'}</button>}</div>
    <input className="module-search" aria-label="搜索模块" value={search} placeholder="搜索模块" onChange={e=>setSearch(e.target.value)}/>
    <div className="game-module-list">{filteredCatalog.map((spec,index)=><button className="module-choice" key={spec.module_id||spec.id||spec.type+'-'+index} disabled={locked} draggable={!locked} onDragStart={e=>{e.dataTransfer.setData('application/neural-module',String(catalog.indexOf(spec)));e.dataTransfer.effectAllowed='copy';}} onClick={()=>add(spec)} title={spec.description+' · 拖到画布或点击添加'} aria-label={'添加'+spec.name}><ModuleTile spec={spec} parameters={spec.defaults||{}}/></button>)}</div>
    <div className="library-actions"><button disabled={locked} onClick={()=>setCodeOpen(true)}>新建代码模块</button><button disabled={locked} onClick={()=>moduleImport.current?.click()}>导入模块</button><input hidden ref={moduleImport} type="file" accept=".nfmodule,.zip" onChange={e=>void importModule(e.target.files?.[0])}/></div>
    <div className="game-library-tabs"><button className={libraryTab==='base'?'selected':''} onClick={()=>setLibraryTab('base')}>基础模块</button><button className={libraryTab==='custom'?'selected':''} onClick={()=>setLibraryTab('custom')}>自定义模块</button></div>
   </aside>
  </main>
  <footer className="game-bottom-bar">
   <button disabled={!shownTransits.length} onClick={()=>{if(playhead>=duration){playheadRef.current=0;setPlayhead(0);}setPlaying(!playing);}} aria-label={playing?'暂停数据动画':'播放数据动画'}>{playing?'Ⅱ':'▶'}</button>
   <select disabled={!shownTransits.length} aria-label="数据动画速度" value={speed} onChange={e=>setSpeed(Number(e.target.value))}>{[.5,1,2,4,8].map(v=><option key={v} value={v}>×{v}</option>)}</select>
   <input className="animation-progress" disabled={!shownTransits.length} aria-label="数据流回放位置" type="range" min="0" max={Math.max(1,duration)} value={playhead} onChange={e=>{setPlaying(false);playheadRef.current=Number(e.target.value);setPlayhead(playheadRef.current);}}/>
   <span className="animation-count" title="所有匹配真实数据包的传输均保留在播放队列中">{shownTransits.length} 次真实传输</span>
   <label className="checkbox-row" title="开始训练前选择；关闭时不生成训练、验证、测试的逐样本回放，指标和结果照常保留"><input type="checkbox" checked={Boolean(shownSettings.training_replay)} disabled={locked} onChange={e=>{setSettings(old=>({...old,training_replay:e.target.checked}));setDirty(true);}}/>训练回放</label>
   <label className="checkbox-row"><input type="checkbox" checked={active?recording:settings.record_trace} disabled={busy||recordPending||historical} onChange={e=>void changeRecord(e.target.checked)}/>保存记录</label>
   <span className="game-bottom-message" title={message.text}>{message.text}</span>
   <span className="time-note">播放速度 ≠ 计算耗时</span>
   {disconnected&&<button onClick={()=>{setDisconnected(false);setMonitorKey(k=>k+1);}}>重连</button>}
  </footer>
  {inspectorOpen&&<Modal title={inspectorTab==='settings'?'训练 / 运行设置':selectedNode?.data.name||'模块设置'} onClose={()=>setInspectorOpen(false)}><div className="inspector-popup">{inspectorTab==='module'?<Inspector node={selectedNode} classificationRoute={selectedId?outputRoute(historyGraph||graph(),selectedId):undefined} onOpenClassification={id=>setSelectedId(id)} onPrepareOutput={classes=>void prepareOutput(classes)} classResolution={historical?undefined:classResolutions.find(item=>item.node_id===selectedId)} datasets={datasets} projectId={project.id} mode={mode} locked={locked} onParams={editParams} onReviewCode={id=>{setInspectorOpen(false);setReviewModule(id);}} onName={editNodeName} onRemove={id=>{remove(id);setInspectorOpen(false);}} onImport={(binding:string,sourceIndex?:number)=>{if(selectedId)setImportBinding({nodeId:selectedId,binding,sourceIndex});}}/>:<SettingsInspector settings={shownSettings} onChange={s=>{if(!locked){setSettings(s);setDirty(true);}}} locked={locked} activeModel={historical?(run?.result?.model_saved?run.run_id:null):activeModel}/>}</div></Modal>}
  {detailsOpen&&<Modal title="真实数据记录与运行结果" onClose={()=>setDetailsOpen(false)} wide><TracePanel events={focusedEvents.length&&sample===focusedEvents[0]?.sample_id?focusedEvents:selectedEvent&&!observedEvents.some(e=>e.seq===selectedEvent.seq)?[selectedEvent,...observedEvents]:observedEvents} metrics={metrics} run={run} selectedSeq={selectedSeq} onSelect={selectEvent} sample={sample} onSample={changeSample} phase={phase} onPhase={v=>{setPhase(v);setSelectedSeq(null);setPlaying(false);}} playing={playing} onPlaying={v=>{if(v&&playhead>=duration){playheadRef.current=0;setPlayhead(0);}setPlaying(v);if(v)setDetailsOpen(false);}} speed={speed} onSpeed={setSpeed} onNext={nextEvent} history={history} onHistory={()=>void refreshHistory()} onOpenRun={r=>void openHistory(r)} onQuerySample={()=>void querySample()} files={files} onFiles={()=>void loadFiles()} onFile={path=>downloadUrl(projectPath(project.id)+'/file?path='+encodeURIComponent(path))} truncated={activeSampleTrace?false:truncated} gap={activeSampleTrace?.gap??gap} partial={activeSampleTrace?.partial??partial} historical={historical} onExitHistory={()=>void exitHistory()}/></Modal>}
  {resultsNode&&<ClassificationResults projectId={project.id} nodeId={resultsNode.id} nodeName={resultsNode.name} runId={runId} runStatus={run?.status} onClose={()=>setResultsNode(null)}/>}
  {codeOpen&&<CustomModuleDialog onClose={()=>setCodeOpen(false)} onCreated={async()=>{await onCatalogRefresh();setLibraryTab('custom');setCodeOpen(false);report('代码模块已加入模块库，可拖到画布连接使用。');}}/>}
  {reviewModule&&<CodeTrustDialog moduleId={reviewModule} onClose={()=>setReviewModule(null)} onTrusted={async()=>{await onCatalogRefresh();setReviewModule(null);report('模块代码授权已更新。');}}/>}
  {importBinding&&<DatasetDialog projectId={project.id} initialRun={importBinding.binding==='run_dataset'} onClose={()=>setImportBinding(null)} onImported={importedDataset}/>}
  {publishOpen&&<Modal title="封装为可调用模块" onClose={()=>setPublishOpen(false)} busy={busy}><div className="modal-body">{published?<div className="publish-success"><span>✓</span><h3>{String(published.name||publishName)}</h3><p>已经加入模块库。可下载后导入其他工作台。</p><small>数据地址、输出目录和项目内中间路径不会作为共享配置带出。</small></div>:<><label>模块名称<input value={publishName} disabled={busy} onChange={e=>setPublishName(e.target.value)}/></label><label className="checkbox-row"><input type="checkbox" checked={includeWeights} disabled={busy} onChange={e=>setIncludeWeights(e.target.checked)}/>包含当前兼容的已保存权重与预处理状态</label><p className="help-block">未勾选时封装调用结构，可在新项目训练。输入与输出边界会成为模块的外部端口，内部结构保存在模块中。</p></>}{message.error&&<div className="form-error">{message.text}</div>}</div><footer><button disabled={busy} onClick={()=>setPublishOpen(false)}>{published?'关闭':'取消'}</button>{published?<button className="primary" onClick={()=>downloadUrl('/api/modules/'+encodeURIComponent(String(published.module_id||published.id))+'/download')}>下载模块文件</button>:<button className="primary" disabled={busy} onClick={()=>void publish()}>{busy?'正在封装…':'保存到模块库'}</button>}</footer></Modal>}
  {saveConflict&&<Modal title="项目保存冲突" busy={busy} onClose={()=>setSaveConflict(null)}><div className="modal-body"><p>项目已在另一处修改。你的名称、画布和设置草稿仍完整保留，尚未覆盖已保存版本。</p>{saveConflict==='discard'?<p className="form-error">确认丢弃本地未保存的名称、画布和设置？重新载入后，这份草稿无法恢复。</p>:<p>可以保留草稿继续编辑，或明确丢弃草稿后载入最新保存版本。此处不会自动合并或覆盖另一处的修改。</p>}</div><footer><button disabled={busy} onClick={()=>setSaveConflict(null)}>保留草稿，继续编辑</button>{saveConflict==='discard'?<button className="danger-outline" disabled={busy} onClick={()=>void reloadAfterConflict()}>丢弃本地草稿并重载</button>:<button disabled={busy} onClick={()=>setSaveConflict('discard')}>重新载入已保存版本</button>}</footer></Modal>}
  {source!==null&&<Modal title="生成的执行代码" onClose={()=>setSource(null)} wide><div className="modal-body"><p className="help-block">这段代码描述实际批次中的节点调用，运行时由本项目提供数据、模型状态和追踪上下文。</p><pre className="source-preview">{source}</pre></div><footer><button onClick={()=>setSource(null)}>关闭</button><button className="primary" onClick={()=>download('workflow.py',source,'text/x-python')}>下载 Python 代码</button></footer></Modal>}
 </div>;
}
