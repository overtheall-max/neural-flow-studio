import type {TraceEvent,FlowEdge} from './types';

export interface Transit {
 id:string;edgeId:string;sampleId:string;start:number;end:number;event:TraceEvent;arrival:TraceEvent;preview?:unknown;
}
interface Emission {event:TraceEvent;start:number;preview?:unknown}
const node=(e:TraceEvent)=>e.display_node_id||e.node_id;
/** Presentation time is deliberately separate from measured execution time. Each
 * transit requires an emitted packet and its real arrival at an existing edge. */
export class FlowTimeline {
 emissions=new Map<string,Emission>();
 arrivals=new Map<string,number>();
 seen=new Set<number>();
 seenTransfers=new Set<string>();
 rootClock=0;
 duration=0;
 append(events:TraceEvent[],edges:FlowEdge[],earliestTime=0):Transit[]{
  const added:Transit[]=[];
  for(const e of events){
   if(this.seen.has(e.seq))continue;
   this.seen.add(e.seq);
   if(!e.packet_id)continue;
   if(e.type==='sample_emitted'){
    const parents=e.parent_packet_ids||[];
    const known=parents.flatMap(p=>this.arrivals.has(p)?[this.arrivals.get(p)!]:[]);
    let start:number;
    if(known.length)start=Math.max(...known)+240;
    else if(parents.some(p=>this.emissions.has(p)))start=Math.max(...parents.map(p=>this.emissions.get(p)?.start||0))+240;
    else {start=this.rootClock;this.rootClock+=200;}
    start=Math.max(start,earliestTime);
    const inherited=parents.map(p=>this.emissions.get(p)?.preview).find(Boolean);
    this.emissions.set(e.packet_id,{event:e,start,preview:inherited||e.preview});
   }else if(e.type==='sample_entered'){
    // A combined sample can list multiple incoming packets, each kept visible.
    const packets=[...new Set([e.packet_id,...(e.parent_packet_ids||[])])];
    for(const packet of packets){
     const emitted=this.emissions.get(packet);if(!emitted)continue;
     const from=emitted.event;
     if(node(from)===node(e)){this.arrivals.set(packet,emitted.start);continue;}
     const inputPorts=e.display_input_ports||(e.display_input_port?[e.display_input_port]:e.input_port?[e.input_port]:[]);
     const outputPorts=from.display_output_ports||(from.display_output_port?[from.display_output_port]:from.output_port?[from.output_port]:[]);
     const actualEdges=edges.filter(edge=>edge.source===node(from)&&edge.target===node(e)
       &&(!inputPorts.length||inputPorts.includes(edge.targetHandle||'in'))
       &&(!outputPorts.length||outputPorts.includes(edge.sourceHandle||'out')));
     for(const edge of actualEdges){
      const transferKey=packet+':'+edge.id;
      if(this.seenTransfers.has(transferKey))continue;
      this.seenTransfers.add(transferKey);
      emitted.start=Math.max(emitted.start,earliestTime);
      const end=emitted.start+Math.min(5000,Math.max(180,edge.data?.travelMs||1300));
      this.arrivals.set(packet,Math.max(end,this.arrivals.get(packet)||0));
      this.arrivals.set(e.packet_id,Math.max(end,this.arrivals.get(e.packet_id)||0));
      added.push({id:transferKey,edgeId:edge.id,sampleId:from.sample_id||e.sample_id||packet,start:emitted.start,end,event:from,arrival:e,preview:emitted.preview});
      this.duration=Math.max(this.duration,end+350);
     }
    }
   }
  }
  return added;
 }
}
/** Sorted time index keeps rendering proportional to the visible interval. */
export function visibleTransits(sorted:Transit[],time:number):Transit[]{
 let lo=0,hi=sorted.length;
 while(lo<hi){const mid=(lo+hi)>>>1;if(sorted[mid].start<time-5000)lo=mid+1;else hi=mid;}
 const result:Transit[]=[];
 for(let i=lo;i<sorted.length&&sorted[i].start<=time;i++)if(sorted[i].end>=time)result.push(sorted[i]);
 return result;
}
