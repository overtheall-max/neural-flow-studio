import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {classSource,parseClasses,routePorts,routeEdit,classificationSignature,preserveGraphPresentation,resolutionsForGraph,outputRoute,needsClassification} from './classification.ts';

const graph=()=>({format_version:'0.2',nodes:[
 {id:'route',type:'route',name:'分类',position:{x:0,y:0},parameters:{mode:'per_class',class_source:'manual',classes:['cat','dog']}},
 {id:'cat',type:'output',name:'猫',position:{x:200,y:0},parameters:{task:'classification',class_label:'cat',class_output_of:'route'}},
 {id:'dog',type:'output',name:'狗',position:{x:200,y:200},parameters:{task:'classification',class_label:'dog',class_output_of:'route'}},
],edges:[{id:'cat-edge',source:'route',source_port:'class_0',target:'cat',target_port:'in'},{id:'dog-edge',source:'route',source_port:'class_1',target:'dog',target_port:'in'}]});

test('manual JSON keeps noncontiguous numbers and literal string classes',()=>{
 assert.deepEqual(parseClasses('[10, 20]'),[10,20]);
 assert.deepEqual(parseClasses('["01", "1", "1.0", "cat,dog", 1]'),['01','1','1.0','cat,dog',1]);
 assert.deepEqual(parseClasses('["猫", "犬"]'),['猫','犬']);
});
test('manual array rejects ambiguous input, unsupported values and duplicates before request',()=>{
 for(const draft of ['cat,dog','[]','{}','[true]','[null]','[[1]]','[1e999]','[1,1.0]','["cat","cat"]',JSON.stringify(Array.from({length:65},(_,i)=>i))])assert.throws(()=>parseClasses(draft));
 assert.equal(parseClasses(JSON.stringify(Array.from({length:64},(_,i)=>i))).length,64);
});
test('route edits keep old class-to-edge mapping and submit new typed classes separately',()=>{
 const old=graph(),before=JSON.stringify(old);
 const edit=routeEdit(old,'route',{...old.nodes[0].parameters,classes:['dog','cat']});
 assert.deepEqual(edit.graph.nodes[0].parameters.classes,['cat','dog']);
 assert.deepEqual(edit.graph.edges,old.edges);
 assert.deepEqual(edit.update,{node_id:'route',class_source:'manual',classes:['dog','cat']});
 assert.equal(JSON.stringify(old),before);
 const remove=routeEdit(old,'route',{...old.nodes[0].parameters,classes:['dog','fox']});
 assert.deepEqual(remove.update.classes,['dog','fox']);
 assert.deepEqual(remove.graph.nodes[0].parameters.classes,['cat','dog']);
});
test('mode and matching edits preserve old labels for backend reconciliation',()=>{
 const old=graph();const edit=routeEdit(old,'route',{...old.nodes[0].parameters,mode:'binary',label_matching:'exact'});
 assert.equal(edit.graph.nodes[0].parameters.mode,'binary');
 assert.deepEqual(edit.graph.nodes[0].parameters.classes,['cat','dog']);
 assert.equal(edit.graph.edges[0].source_port,'class_0'); // Backend owns invalid-port removal.
});
test('automatic mode never sends a stale manual class override',()=>{
 const old=graph();const edit=routeEdit(old,'route',{...old.nodes[0].parameters,class_source:'auto'});
 assert.deepEqual(edit.update,{node_id:'route',class_source:'auto'});
 assert.equal(edit.graph.nodes[0].parameters.class_source,'manual');
 assert.equal(classSource({expanded_from_output:'result',classes:[0,1]}),'auto');
 assert.equal(classSource({classes:[0,1]}),'manual');
 assert.equal(classSource({expanded_from_output:'result',class_source:'manual'}),'manual');
});
test('shared route port labels use actual values, never fixed digits or index labels',()=>{
 assert.deepEqual(routePorts({classes:[10,20]}),[{name:'class_0',kind:'batch',label:'10'},{name:'class_1',kind:'batch',label:'20'}]);
 assert.equal(routePorts({classes:['cat','dog']})[1].label,'dog');
 assert.deepEqual(routePorts({}),[]);
});
test('semantic signatures detect binding, class and mode changes but not card movement',()=>{
 const old=graph(),moved=structuredClone(old);moved.nodes[0].position={x:500,y:400};moved.nodes[0].name='新名称';
 assert.equal(classificationSignature(old,'train'),classificationSignature(moved,'train'));
 moved.nodes[0].parameters.classes=['dog','cat'];
 assert.notEqual(classificationSignature(old,'train'),classificationSignature(moved,'train'));
 assert.notEqual(classificationSignature(old,'train'),classificationSignature(old,'run'));
 const disconnected=structuredClone(old);disconnected.edges=[];
 assert.notEqual(classificationSignature(old,'train'),classificationSignature(disconnected,'train'));
});
test('prepared graph keeps latest presentation and adds only server-generated structure',()=>{
 const requested=graph(),current=structuredClone(requested),prepared=structuredClone(current);current.nodes[0].position={x:500,y:600};current.nodes[0].name='用户名称';
 prepared.nodes[0].parameters.classes=['dog','cat'];prepared.edges[0].source_port='class_1';prepared.edges[1].source_port='class_0';
 prepared.nodes.push({id:'new',type:'output',position:{x:800,y:800},parameters:{task:'classification'}});
 const merged=preserveGraphPresentation(prepared,current,requested);
 assert.deepEqual(merged.nodes[0].position,{x:500,y:600});assert.equal(merged.nodes[0].name,'用户名称');
 assert.deepEqual(merged.nodes[0].parameters.classes,['dog','cat']);assert.equal(merged.edges[0].source_port,'class_1');assert.equal(merged.nodes.length,4);
 assert.deepEqual(current.nodes[0].parameters.classes,['cat','dog']);
});
test('new route inherits actual resolution source and output cards navigate to their route',()=>{
 const prepared=graph();prepared.nodes[0].parameters.expanded_from_output='total';
 const result={graph:prepared,changed:true,preserved_output:true,resolutions:[{node_id:'total',status:'resolved',source:'model',classes:['cat','dog']}],warnings:[]};
 assert.equal(resolutionsForGraph(result).find(item=>item.node_id==='route').source,'model');
 assert.equal(outputRoute(prepared,'cat').id,'route');assert.equal(outputRoute(prepared,'total').id,'route');
 assert.equal(needsClassification(prepared),true);assert.equal(needsClassification({format_version:'0.2',nodes:[],edges:[]}),false);
});
test('workspace keeps preflight, frozen-history and stale-response guards without global expansion entry',()=>{
 const source=fs.readFileSync(new URL('./Workspace.tsx',import.meta.url),'utf8');
 assert.doesNotMatch(source,/expandClassificationOutputs|添加 0–9 分类输出/);
 assert.match(source,/if\(!classificationReady\|\|locked\|\|!needsClassification/);
 assert.match(source,/cancelled\|\|current\.blocked\|\|classificationSignature\(current\.graph,current\.mode\)!==key/);
 assert.match(source,/await save\(snapshot\)/);
 assert.match(source,/route_updates:routeUpdates/);
 assert.match(source,/historical\?undefined:classResolutions/);
 const inspector=fs.readFileSync(new URL('./Inspector.tsx',import.meta.url),'utf8');
 assert.doesNotMatch(inspector,/使用数字 0–9 十个出口/);
 assert.match(inspector,/OutputClassConfiguration/);
});

test('first preparation accepts a summary rename but keeps a concurrent user rename',()=>{
 const current=graph(),prepared=structuredClone(current);prepared.nodes[1].name='猫（汇总）';
 assert.equal(preserveGraphPresentation(prepared,current).nodes[1].name,'猫（汇总）');
 const requested=structuredClone(current);current.nodes[1].name='用户重命名';
 assert.equal(preserveGraphPresentation(prepared,current,requested).nodes[1].name,'用户重命名');
});

test('initial compatibility fits newly added nodes once without refitting subsequent edits',()=>{
 const source=fs.readFileSync(new URL('./Workspace.tsx',import.meta.url),'utf8');
 assert.match(source,/const initialClassification=useRef\(true\)/);
 assert.match(source,/const fitInitial=initialClassification\.current&&result\.graph\.nodes\.some/);
 assert.match(source,/initialClassification\.current=false;\n   applyClassification/);
 assert.match(source,/if\(fitInitial\)setTimeout/);
});

test('saved-model projects initially show run mode, and active recovery aligns classification mode',()=>{
 const source=fs.readFileSync(new URL('./Workspace.tsx',import.meta.url),'utf8');
 assert.match(source,/\[mode,setMode\]=useState<Mode>\(project\.active_model_run_id\?'run':'train'\)/);
 assert.match(source,/\[classificationMode,setClassificationMode\]=useState<Mode>\(project\.active_model_run_id\?'run':'train'\)/);
 assert.match(source,/setMode\(info\.mode\);setClassificationMode\(info\.mode\)/);
});
