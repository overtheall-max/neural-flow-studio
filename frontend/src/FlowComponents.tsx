import { memo, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { Handle, Position, useUpdateNodeInternals, BaseEdge, getBezierPath, type NodeProps, type EdgeProps } from '@xyflow/react';
import { brief, formatMs } from './api';
import {routePorts} from './classification';
import { type FlowNode, type FlowEdge, type MiniGraph, type Definition, type Json, type NodeStats, type TraceEvent } from './types';

export function ModuleIcon({type,icon,mini}:{type:string;icon?:string;mini?:MiniGraph}){
 if(mini&&(mini.nodes?.length>1||(mini.nodes?.length===1&&(!icon||icon==='capsule'))))return <MiniTopology graph={mini}/>;
 const kind=type==='module'&&icon?icon:type;
 const common={fill:'none',stroke:'currentColor',strokeWidth:1.7,strokeLinecap:'round' as const,strokeLinejoin:'round' as const};
 return <svg viewBox="0 0 40 40" aria-hidden="true" {...common}>
  {kind==='input'?<><path d="M7 9h15v22H7z"/><path d="M14 20h21m-7-7 7 7-7 7"/><path d="M11 13h6M11 27h6"/></>:
   kind==='output'?<><path d="M19 9h14v22H19"/><path d="M5 20h21m-7-7 7 7-7 7"/></>:
   kind==='network'?<>{[9,20,31].flatMap((y,i)=>[12,28].map((x,j)=><circle key={i+'-'+j} cx={x} cy={y} r={3}/>))}<path d="M15 9l10 11M15 9h10M15 20l10-11M15 20h10M15 20l10 11M15 31l10-11M15 31h10" opacity=".55"/></>:
   kind==='normalize'?<><path d="M8 30h25M10 30V9"/><path d="M14 24l6-5 5 2 7-12"/><path d="M15 10h4M15 14h8" opacity=".5"/></>:
   kind==='flatten'?<><path d="M8 8h15v15H8zM13 8v15M18 8v15M8 13h15M8 18h15"/><path d="M10 30h24m-4-4 4 4-4 4"/></>:
   kind==='route'?<><path d="M7 20h11m0 0 10-11h7M18 20l10 11h7"/><circle cx="18" cy="20" r="3"/></>:
   kind==='combine'?<><path d="M7 12h7l8 8h11M7 28h7l8-8m6-5 5 5-5 5"/><circle cx="22" cy="20" r="2.6"/></>:
   kind==='adapt'?<><path d="M7 13h10l6 14h10m-4-4 4 4-4 4"/><path d="M7 27h8m10-14h8" opacity=".5"/><circle cx="17" cy="13" r="2.2"/><circle cx="23" cy="27" r="2.2"/></>:
   kind==='custom_algorithm'||kind==='code'||kind==='algorithm'?<><path d="M14 12 7 20l7 8M26 12l7 8-7 8M22 10l-4 20"/></>:
   kind==='module'||kind==='capsule'?<><rect x="9" y="9" width="22" height="22" rx="4"/><rect x="15" y="15" width="10" height="10" rx="2"/><path d="M4 20h5M31 20h5"/></>:
   <><rect x="8" y="8" width="24" height="24" rx="5"/><path d="M13 20h14M20 13v14"/></>}
 </svg>;
}

export function MiniTopology({graph}:{graph:MiniGraph}){
 const nodes=graph.nodes;
 if(!nodes.length)return null;
 const coordinates=nodes.map((n,i)=>({id:n.id,x:n.position?.x??(i%4)*100,y:n.position?.y??Math.floor(i/4)*100}));
 const minX=Math.min(...coordinates.map(p=>p.x)),minY=Math.min(...coordinates.map(p=>p.y));
 const width=Math.max(1,Math.max(...coordinates.map(p=>p.x))-minX),height=Math.max(1,Math.max(...coordinates.map(p=>p.y))-minY);
 const point=(id:string)=>{const p=coordinates.find(p=>p.id===id);return p?{x:8+(p.x-minX)/width*64,y:height===1?24:8+(p.y-minY)/height*32}:null;};
 return <svg viewBox="0 0 80 48" aria-label="模块内部结构">{graph.edges.map((e,i)=>{const a=point(e.source),b=point(e.target);return a&&b?<path key={i} d={'M'+a.x+' '+a.y+'L'+b.x+' '+b.y} stroke="#6eba85" strokeWidth="1.5"/>:null;})}{nodes.map(n=>{const p=point(n.id)!;return <rect key={n.id} x={p.x-4} y={p.y-3} width="8" height="6" fill={n.type==='input'||n.type==='output'?'#71adca':'#b0d3b4'} stroke="#243c2b" strokeWidth="1"><title>{n.name||n.type||n.id}</title></rect>;})}</svg>;
}

const portNames:Record<string,string>={in:'输入',out:'输出',match:'匹配',other:'其他'};
export function portsFor(spec:Definition,parameters:Json,direction:'inputs'|'outputs'){
 if(spec.type==='route'&&direction==='outputs'&&parameters.mode==='per_class')return routePorts(parameters);
 if(spec.type==='input'&&direction==='outputs'&&parameters.input_mode==='multiple'&&Array.isArray(parameters.sources))return (parameters.sources as Json[]).map((s,i)=>({name:String(s.port||'out'+(i+1)),kind:'batch'}));
 if(spec.type==='combine'&&direction==='inputs'&&Array.isArray(parameters.ports))return parameters.ports.map(p=>({name:typeof p==='string'?p:String((p as Json).name),kind:'batch'}));
 return spec[direction];
}
/** The palette and canvas render this exact same tile. Handles are the only
 * surface-specific behavior; every visible part has identical markup. */
export function ModuleTile({spec,name,parameters,stats,event,handles=false,selected=false,active=false,error,onSettings,onResults}:{spec:Definition;name?:string;parameters:Json;stats?:NodeStats;event?:TraceEvent;handles?:boolean;selected?:boolean;active?:boolean;error?:string;onSettings?:()=>void;onResults?:()=>void}){
 const inputs=portsFor(spec,parameters,'inputs'),outputs=portsFor(spec,parameters,'outputs');
 const rows=Math.max(inputs.length,outputs.length,1);
 const port=(p:{name:string;label?:string},i:number,direction:'input'|'output')=><div className={'tile-port '+direction} key={p.name} style={{top:8+i*25}}>
  {handles?<Handle type={direction==='input'?'target':'source'} position={direction==='input'?Position.Left:Position.Right} id={p.name}/>:<i className="port-placeholder"/>}
  <span>{p.label??portNames[p.name]??p.name}</span>
 </div>;
 const gaugeRatio=stats&&stats.mean_service_ms>0?Math.min(1,Math.log10(1+stats.mean_service_ms)/Math.log10(201)):0;
 const gaugeAngle=Math.PI*(1-gaugeRatio);
 const needleX=(18+Math.cos(gaugeAngle)*12).toFixed(1),needleY=(21-Math.sin(gaugeAngle)*12).toFixed(1);
 const gaugeArcColor=gaugeRatio>0.75?'#ef7954':gaugeRatio>0.45?'#e4b74d':'#3ba97c';
 const liveLoad=(stats?.queue_depth??0)+(stats?.active_samples??0);
 const peakQueue=stats?.peak_queue_depth??stats?.queue_depth??0;
 const peakActive=stats?.peak_active_samples??stats?.active_samples??0;
 const showPeak=Boolean(stats&&liveLoad===0&&(peakQueue>0||peakActive>0));
 const loadLabel=stats?(showPeak?'峰 '+peakQueue+'/'+peakActive:stats.queue_depth+' / '+stats.active_samples):'0 / 0';
 const loadRatio=stats?(showPeak?peakQueue/Math.max(1,peakQueue+peakActive):liveLoad>0?stats.queue_depth/Math.max(1,liveLoad):0):0;
 const loadTitle=stats?(showPeak?`后端实测峰值：最大等待 ${peakQueue} / 最大处理中 ${peakActive}（当前队列已清空）`:`后端实测：当前等待 ${stats.queue_depth} / 处理中 ${stats.active_samples}（峰值 ${peakQueue} / ${peakActive}）`):'后端实测：等待 / 处理中';
 return <div className={'module-tile node-'+spec.type+(selected?' selected':'')+(active?' active':'')+(error?' invalid':'')} data-module-type={spec.type}>
  <div className="tile-title" title={spec.description}><span className="tile-icon"><ModuleIcon type={spec.type} icon={spec.icon} mini={spec.mini_graph}/></span><strong>{name||spec.name}</strong>{handles?<button className="tile-settings nodrag nopan" aria-label={(name||spec.name)+"设置"} title="模块设置" onPointerDown={e=>e.stopPropagation()} onClick={e=>{e.stopPropagation();onSettings?.();}}>⚙</button>:<span className="tile-settings" aria-hidden="true">⚙</span>}</div>
  <div className="tile-core" style={{minHeight:Math.max(spec.mini_graph?.nodes.length?114:65,rows*25+40)}}>
   <div className="tile-ports">{inputs.map((p,i)=>port(p,i,'input'))}{outputs.map((p,i)=>port(p,i,'output'))}</div>
   {spec.mini_graph?.nodes.length? <div className="tile-topology"><MiniTopology graph={spec.mini_graph}/></div>:null}
   <div className="tile-gauge" title={stats?`后端实测平均批次耗时：${formatMs(stats.mean_service_ms)} ms（P95 ${formatMs(stats.p95_service_ms)} ms）`:'模块实测耗时'}><svg viewBox="0 0 36 24" aria-hidden="true"><path d="M4 21a14 14 0 0 1 28 0" fill="none" stroke={gaugeArcColor} strokeWidth="5"/><path d={`M18 21L${needleX} ${needleY}`} stroke="#d6ded9" strokeWidth="3" strokeLinecap="round"/></svg><b>{stats?formatMs(stats.mean_service_ms):'—'}<small> ms</small></b></div>
   <div className="tile-load" title={loadTitle}><span>{loadLabel}</span><i><em style={{width:Math.min(100,Math.round(loadRatio*100))+'%'}}/></i></div>
  </div>
  {(spec.type==='input'||spec.type==='output')&&<div className="tile-stream">{spec.type==='output'&&parameters.class_label!==undefined?<strong className="output-class-label">{String(parameters.class_label)}</strong>:<><span className="stream-shape circle"/><span className="stream-shape square"/><span className="stream-shape triangle"/></>}<b>{stats?.output_summary?.count??stats?.processed_samples??0}</b></div>}
  {spec.type==='output'&&parameters.task==='classification'&&<div className="tile-output-results">
   {stats?.output_summary?<><span>共 {stats.output_summary.count} · 正确 {stats.output_summary.correct_count} · 错误 {stats.output_summary.incorrect_count}</span>{stats.output_summary.unlabelled_count>0&&<small>无标签 {stats.output_summary.unlabelled_count}</small>}{(stats.output_summary.unscored_count||0)>0&&<small>未判定 {stats.output_summary.unscored_count}</small>}<small>{({train:'训练',validation:'验证',test:'测试',run:'运行'} as Record<string,string>)[stats.output_summary.phase||'']||''}{stats.output_summary.epoch?' · 第 '+stats.output_summary.epoch+' 轮':''}</small></>:<span>等待分类结果</span>}
   {handles?<button className="nodrag nopan" onPointerDown={e=>e.stopPropagation()} onClick={e=>{e.stopPropagation();onResults?.();}}>查看结果</button>:<span className="tile-result-placeholder">查看结果</span>}
  </div>}
  {spec.type==='route'&&parameters.mode==='per_class'&&!outputs.length&&<div className="tile-error">类别待确定 · 打开设置配置</div>}
  {error&&<div className="tile-error">{error}</div>}
  {active&&event?.sample_id&&<div className="tile-sample" title={event.sample_id}>{brief(event.sample_id.split(':').pop(),24)}{event.details?.prediction!==undefined?' → '+brief(event.details.prediction,18):''}</div>}
 </div>;
}
export const StudioNode=memo(function StudioNode({id,data,selected}:NodeProps<FlowNode>){
 const update=useUpdateNodeInternals();
 const portKey=JSON.stringify([portsFor(data.spec,data.parameters,'inputs'),portsFor(data.spec,data.parameters,'outputs')]);
 useEffect(()=>{update(id);},[id,portKey,update]);
 return <ModuleTile spec={data.spec} name={data.name} parameters={data.parameters} stats={data.stats} event={data.event} onSettings={data.onSettings} onResults={data.onResults} handles selected={selected} active={data.active} error={data.errors?.[0]?.message}/>;
});
function SampleGlyph({preview}:{preview:unknown}){
 const p=(preview||{}) as {pixels?:number[][];values?:unknown;value?:unknown};
 if(Array.isArray(p.pixels)&&Array.isArray(p.pixels[0])){
  const rows=p.pixels,cols=rows[0].length;
  return <><rect x="-9" y="-9" width="18" height="18" fill="#f7faf4"/><svg x="-7" y="-7" width="14" height="14" viewBox={'0 0 '+cols+' '+rows.length}>{rows.flatMap((row,y)=>row.map((v,x)=><rect key={x+':'+y} x={x} y={y} width="1" height="1" fill={'rgb('+Math.round(v)+' '+Math.round(v)+' '+Math.round(v)+')'}/>))}</svg></>;
 }
 const value=p.value??(Array.isArray(p.values)&&p.values.length===1?p.values[0]:undefined);
 return <><circle r="9" fill="#f7faf4"/>{value!==undefined&&<text textAnchor="middle" dominantBaseline="central" fontSize="9" fill="#202c27">{brief(value,4)}</text>}</>;
}
export function StudioEdge({id,sourceX,sourceY,targetX,targetY,sourcePosition,targetPosition,data}:EdgeProps<FlowEdge>){
 const [path]=getBezierPath({sourceX,sourceY,targetX,targetY,sourcePosition,targetPosition});
 const ref=useRef<SVGPathElement>(null);
 const [length,setLength]=useState(0);
 useLayoutEffect(()=>{setLength(ref.current?.getTotalLength()||0);},[path]);
 return <><BaseEdge id={id} path={path} style={{stroke:'#57b36e',strokeWidth:2}}/><path d={path} ref={ref} fill="none" stroke="none"/>{data?.packets?.map(packet=>{
  const at=ref.current?.getPointAtLength(length*packet.progress);if(!at)return null;
  return <g key={packet.id} transform={'translate('+at.x+' '+at.y+')'} className="flow-individual" role="button" aria-label={'查看样本 '+packet.sampleId} tabIndex={0} onClick={e=>{e.stopPropagation();data.onSample?.(packet.arrival);}} onKeyDown={e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();data.onSample?.(packet.arrival);}}}>
   <circle r="13" fill="transparent"/><SampleGlyph preview={packet.preview||packet.event.preview}/><title>{packet.sampleId+' · '+(packet.event.output_port||'out')+' → '+(packet.arrival.input_port||'in')}</title>
  </g>;
 })}</>;
}

export function PixelPreview({preview}:{preview:unknown}){
 if(!preview||typeof preview!=='object')return null;
 const p=preview as {pixels?:unknown;kind?:string;shape?:number[]};
 if(!Array.isArray(p.pixels)||!p.pixels.length||!Array.isArray(p.pixels[0]))return null;
 const rows=p.pixels as number[][];
 return <div className="pixel-box"><div className="pixel-grid" style={{gridTemplateColumns:'repeat('+rows[0].length+',1fr)'}}>{rows.flat().map((v,i)=><i key={i} style={{background:'rgb('+Math.max(0,Math.min(255,Math.round(Number(v))))+' '+Math.max(0,Math.min(255,Math.round(Number(v))))+' '+Math.max(0,Math.min(255,Math.round(Number(v))))+')'}}/>)}</div>{p.shape&&<small>{p.shape.join(' × ')}</small>}</div>;
}
