import type {Graph,Json,Mode} from './types';

export type ClassificationLabel=string|number;
export type ClassSource='auto'|'manual';
export interface ClassResolution {node_id:string;status:'resolved'|'unresolved';source:'model'|'training_data'|'manual'|null;classes:ClassificationLabel[];reason?:string;predictor_node_id?:string}
export interface ClassificationPreview {graph:Graph;changed:boolean;preserved_output:boolean;resolutions:ClassResolution[];warnings:string[]}
export interface RouteUpdate {node_id:string;class_source:ClassSource;classes?:ClassificationLabel[]}

export function classSource(parameters:Json):ClassSource {
 return parameters.class_source==='auto'||parameters.class_source==='manual'?parameters.class_source:parameters.expanded_from_output?'auto':'manual';
}
export function parseClasses(draft:string):ClassificationLabel[] {
 let value:unknown;
 try{value=JSON.parse(draft);}catch{throw new Error('请填写 JSON 数组，例如 [10, 20] 或 ["cat", "dog"]。文字类别要加双引号。');}
 if(!Array.isArray(value)||value.length<1||value.length>64)throw new Error('类别必须是包含 1 至 64 项的 JSON 数组。');
 if(value.some(item=>(typeof item!=='string'&&typeof item!=='number')||(typeof item==='number'&&!Number.isFinite(item))))throw new Error('每个类别只能是文字或有限数字。');
 if(new Set(value.map(item=>typeof item+':'+JSON.stringify(item))).size!==value.length)throw new Error('类别不能重复；数字和文字保留各自的类型。');
 return value as ClassificationLabel[];
}
export function routePorts(parameters:Json){
 return Array.isArray(parameters.classes)?parameters.classes.map((label,index)=>({name:'class_'+index,kind:'batch',label:String(label)})):[];
}
export function routeEdit(graph:Graph,nodeId:string,parameters:Json):{graph:Graph;update:RouteUpdate}{
 const original=graph.nodes.find(node=>node.id===nodeId);
 if(!original||original.type!=='route')throw new Error('当前分类模块已不存在，请重新选择。');
 // Preserve old classes for the backend's typed-label edge remapping. It must
 // receive the new class list separately, never as a replacement of the old one.
 const next={...parameters,classes:original.parameters.classes,class_source:classSource(original.parameters)};
 const update:RouteUpdate={node_id:nodeId,class_source:classSource(parameters)};
 if(update.class_source==='manual')update.classes=parseClasses(JSON.stringify(parameters.classes||[]));
 return {graph:{...graph,nodes:graph.nodes.map(node=>node.id===nodeId?{...node,parameters:next}:node)},update};
}
export function classificationSignature(graph:Graph,mode:Mode){
 // Names and positions are presentation only. Moving a card must not re-read a
 // dataset, and a pending response must preserve its latest position and name.
 const semantic={mode,nodes:graph.nodes.map(({id,type,parameters})=>({id,type,parameters})),edges:graph.edges};
 return JSON.stringify(semantic,(_key,item)=>item&&typeof item==='object'&&!Array.isArray(item)?Object.fromEntries(Object.keys(item).sort().map(key=>[key,item[key]])):item);
}
export function preserveGraphPresentation(prepared:Graph,current:Graph,requested:Graph=current):Graph {
 const existing=new Map(current.nodes.map(node=>[node.id,node]));
 const baseline=new Map(requested.nodes.map(node=>[node.id,node]));
 return {...prepared,nodes:prepared.nodes.map(node=>{const previous=existing.get(node.id);return previous?{...node,position:previous.position,name:previous.name!==baseline.get(node.id)?.name?previous.name:node.name}:node;})};
}
export function needsClassification(graph:Graph){return graph.nodes.some(node=>node.type==='route'||(node.type==='output'&&(node.parameters.task||'classification')==='classification'));}

export function resolutionsForGraph(result:ClassificationPreview):ClassResolution[]{
 const resolutions=[...(result.resolutions||[])];
 for(const node of result.graph.nodes){
  if(node.type!=='route'||resolutions.some(item=>item.node_id===node.id))continue;
  const source=resolutions.find(item=>item.node_id===node.parameters.expanded_from_output);
  if(source)resolutions.push({...source,node_id:node.id});
 }
 return resolutions;
}
export function outputRoute(graph:Graph,outputId:string){
 const output=graph.nodes.find(node=>node.id===outputId);
 return graph.nodes.find(node=>node.type==='route'&&(node.id===output?.parameters.class_output_of||node.parameters.expanded_from_output===outputId||graph.edges.some(edge=>edge.source===node.id&&edge.target===outputId&&edge.source_port.startsWith('class_'))));
}
