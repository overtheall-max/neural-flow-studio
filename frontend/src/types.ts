import type { Node, Edge } from '@xyflow/react';

export type Json = Record<string, unknown>;
export type Mode = 'train' | 'run';
export type Status = 'queued' | 'running' | 'paused' | 'completed' | 'failed' | 'cancelled' | 'interrupted';
export interface Port { name:string; kind:string }
export interface GraphNode { id:string; type:string; name?:string; parameters:Json; position:{x:number;y:number} }
export interface GraphEdge { id:string; source:string; source_port:string; target:string; target_port:string }
export interface Graph { format_version:string; nodes:GraphNode[]; edges:GraphEdge[] }
export interface Settings { epochs:number;batch_size:number;learning_rate:number;seed:number;device:string;record_trace:boolean;training_replay:boolean;save_model:boolean }
export interface Dataset { id:string;name:string;kind:string;path:string;options?:Json;count?:number;shape?:number[] }
export interface Project { id:string;name:string;created_at:string;updated_at:string;revision:number;graph:Graph;settings:Settings;datasets:Dataset[];active_model_run_id?:string|null }
export interface ProjectSummary { id:string;name:string;updated_at:string;created_at?:string;active_model_run_id?:string|null;node_count?:number }
export interface MiniGraph { nodes:Array<{id:string;type?:string;name?:string;position?:{x:number;y:number}}>;edges:Array<{source:string;target:string}> }
export interface Definition { type:string;name:string;description:string;inputs:Port[];outputs:Port[];defaults:Json;icon?:string;module_id?:string;id?:string;mini_graph?:MiniGraph;ready_for_run?:boolean;presets?:unknown[] }
export interface ValidationError { node_id?:string;field?:string;message:string }
export interface Validation { valid:boolean;errors:ValidationError[];warnings:unknown[];order?:string[] }
export interface OutputSummary {count:number;labelled_count:number;correct_count:number;incorrect_count:number;unlabelled_count:number;unscored_count?:number;accuracy:number|null;phase?:string;epoch?:number}
export interface NodeStats {output_summary?:OutputSummary; queue_depth:number;active_samples:number;peak_queue_depth?:number;peak_active_samples?:number;processed_samples:number;mean_service_ms:number;p95_service_ms:number;last_service_ms:number;timing_scope?:string;last_batch_size?:number;amortized_ms_per_sample?:number;internal_node_id?:string }
export interface TraceEvent { schema_version:string;run_id:string;seq:number;timestamp:string;type:string;mode?:string;phase?:string;epoch?:number;step?:number;node_id?:string;display_node_id?:string;sample_id?:string;packet_id?:string;parent_packet_ids?:string[];input_port?:string;output_port?:string;display_input_port?:string;display_output_port?:string;display_input_ports?:string[];display_output_ports?:string[];preview?:unknown;details?:Json;recorded?:boolean }
export interface EventBatch {events:TraceEvent[];first_seq:number;last_seq:number;gap:boolean;status:Status;recording:boolean;partial?:boolean;has_more?:boolean;next_after?:number}
export interface RunResult {output_availability?:'partial'|'unavailable';unavailable_outputs?:Array<{node_id?:string;phase?:string;epoch?:number;original_path?:string;reason?:string}>;metrics?:unknown;model_saved?:boolean;model_dir?:string|null;outputs?:Array<{node_id:string;path:string;count:number}>;sample_count?:number;node_stats?:Record<string,NodeStats>}
export interface RunInfo {run_id:string;status:Status;mode:Mode;recording:boolean;result?:RunResult|null;error?:unknown;metrics?:unknown;node_stats?:Record<string,NodeStats>;last_seq?:number;graph?:Graph;created_at?:string;partial?:boolean;warnings?:string[];settings?:Settings}
export interface Metric {epoch:number;phase:string;loss?:number;accuracy?:number;mae?:number;rmse?:number;samples?:number;node_id?:string}
export type FlowNode = Node<{spec:Definition;name:string;parameters:Json;active?:boolean;event?:TraceEvent;errors?:ValidationError[];stats?:NodeStats;onSettings?:()=>void;onResults?:()=>void},'module'>;
export interface MovingSample {id:string;sampleId:string;progress:number;event:TraceEvent;arrival:TraceEvent;preview?:unknown}
export type FlowEdge = Edge<{travelMs?:number;packets?:MovingSample[];onSample?:(event:TraceEvent)=>void},'trace'>;
export const DEFAULT_SETTINGS:Settings={epochs:8,batch_size:32,learning_rate:0.003,seed:42,device:'cpu',record_trace:false,training_replay:false,save_model:true};
export const ACTIVE_STATUSES:Status[]=['queued','running','paused'];
export const STATUS_NAMES:Record<string,string>={queued:'等待启动',running:'正在计算',paused:'已暂停计算',completed:'已完成',failed:'运行失败',cancelled:'已取消',interrupted:'已中断'};
export const PHASE_NAMES:Record<string,string>={train:'训练',validation:'验证',test:'测试',run:'运行'};
export const EVENT_NAMES:Record<string,string>={run_started:'开始运行',run_finished:'运行完成',run_failed:'运行失败',run_paused:'计算已暂停',run_resumed:'继续计算',run_cancelled:'运行已取消',node_started:'模块开始',node_finished:'模块完成',node_stats:'队列与耗时',sample_entered:'进入模块',sample_emitted:'离开模块',sample_decided:'预测 / 分流',epoch_metrics:'轮次指标',model_saved:'权重已保存'};
