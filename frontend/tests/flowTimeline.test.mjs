import {test} from 'node:test';
import assert from 'node:assert/strict';
import {FlowTimeline,visibleTransits} from '../src/flowTimeline.ts';
const edges=[{id:'ab',source:'a',target:'b',sourceHandle:'out',targetHandle:'in'},{id:'bc',source:'b',target:'c',sourceHandle:'match',targetHandle:'in'}];
const event=(seq,type,node,packet,extra={})=>({seq,type,node_id:node,packet_id:packet,sample_id:'dataset:s1',run_id:'run1',...extra});
test('requires real emission AND arrival and never guesses a missing route',()=>{
 const t=new FlowTimeline();
 assert.equal(t.append([event(1,'sample_emitted','a','p1',{output_port:'out'})],edges).length,0);
 assert.equal(t.append([event(2,'sample_entered','x','p1',{input_port:'in'})],edges).length,0);
 const tracks=t.append([event(3,'sample_entered','b','p1',{input_port:'in'})],edges);
 assert.equal(tracks.length,1);assert.equal(tracks[0].edgeId,'ab');assert.equal(tracks[0].sampleId,'dataset:s1');
 assert.equal(t.append([event(3,'sample_entered','b','p1',{input_port:'in'})],edges).length,0);
});
test('same sample follows actual routed port only, causally after first arrival',()=>{
 const t=new FlowTimeline();const tracks=t.append([
 event(1,'sample_emitted','a','p1',{output_port:'out'}),event(2,'sample_entered','b','p1',{input_port:'in'}),
 event(3,'sample_emitted','b','p2',{output_port:'match',parent_packet_ids:['p1'],details:{prediction:4}}),
 event(4,'sample_entered','c','p2',{input_port:'in'})],edges);
 assert.equal(tracks.length,2);assert.ok(tracks[1].start>tracks[0].end);assert.equal(tracks[1].event.details.prediction,4);
 assert.deepEqual(visibleTransits(tracks,500).map(x=>x.edgeId),['ab']);assert.deepEqual(visibleTransits(tracks,2000).map(x=>x.edgeId),['bc']);
});
test('every independent individual is retained with overlapping visible movement',()=>{
 const t=new FlowTimeline();const emits=Array.from({length:32},(_,i)=>event(i+1,'sample_emitted','a','p'+i,{sample_id:'s'+i,output_port:'out'}));
 const arrivals=emits.map((e,i)=>({...e,seq:33+i,type:'sample_entered',node_id:'b',input_port:'in'}));
 const tracks=t.append([...emits,...arrivals],edges);assert.equal(tracks.length,32);assert.equal(new Set(tracks.map(t=>t.sampleId)).size,32);assert.ok(visibleTransits(tracks,900).length>1);
});
test('distinct input ports and combined parent identities are preserved',()=>{
 const t=new FlowTimeline();const es=[{id:'left',source:'a',target:'m',sourceHandle:'left',targetHandle:'a'},{id:'right',source:'a',target:'m',sourceHandle:'right',targetHandle:'b'}];
 const tracks=t.append([event(1,'sample_emitted','a','p1',{output_port:'left'}),event(2,'sample_emitted','a','p2',{output_port:'right'}),event(3,'sample_entered','m','p1',{input_port:'a'}),event(4,'sample_entered','m','p2',{input_port:'b'})],es);
 assert.deepEqual(tracks.map(t=>t.edgeId),['left','right']);
});
test('a delayed packet arrival is still displayed instead of landing behind the playhead',()=>{
 const t=new FlowTimeline();t.append([event(1,'sample_emitted','a','p1',{output_port:'out'})],edges);
 const tracks=t.append([event(2,'sample_entered','b','p1',{input_port:'in'})],edges,10000);
 assert.equal(tracks[0].start,10000);assert.ok(visibleTransits(tracks,10500).length===1);
});
test('capsule public ports support real broadcast without duplicate entry drawings',()=>{
 const t=new FlowTimeline();const es=[{id:'one',source:'capsule',target:'sink',sourceHandle:'a',targetHandle:'in'},{id:'two',source:'capsule',target:'sink',sourceHandle:'b',targetHandle:'in'}];
 const from=event(1,'sample_emitted','capsule::network','p1',{display_node_id:'capsule',output_port:'out',display_output_ports:['a','b']});
 const enter=event(2,'sample_entered','sink','p1',{input_port:'in'});
 const tracks=t.append([from,enter,{...enter,seq:3}],es);
 assert.deepEqual(tracks.map(t=>t.edgeId),['one','two']);
});
