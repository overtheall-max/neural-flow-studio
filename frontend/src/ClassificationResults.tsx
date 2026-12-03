import {useEffect,useState} from 'react';
import {api,brief,errorText,projectPath,runPath} from './api';
import {Modal} from './Modal';
import {PixelPreview} from './FlowComponents';
import {PHASE_NAMES,STATUS_NAMES,type RunInfo} from './types';
import './ClassificationResults.css';

export interface ClassificationSample {
 sample_id:string;prediction:unknown;truth?:unknown;correct?:boolean|null;correctness_reason?:string;preview?:unknown;phase?:string;epoch?:number;step?:number;
}
interface OutputSummary {
 phase?:string;epoch?:number|null;count?:number;labelled_count?:number;correct_count?:number;incorrect_count?:number;unlabelled_count?:number;unscored_count?:number;accuracy?:number|null;
}
interface ClassificationPage {
 unavailable_outputs?:unknown[];availability_message?:string|null;summary:OutputSummary;samples:ClassificationSample[];next_offset:number|null;matched_count?:number;available_phases?:string[];available_epochs?:number[];status?:string;
}
interface Query {runId:string;phase:string;epoch:string;incorrectOnly:boolean;offset:number}
export interface ClassificationResultsProps {
 projectId:string;nodeId:string;nodeName:string;runId?:string|null;runStatus?:string;onClose:()=>void;
 onInspectSample?:(sampleId:string,runId:string,phase?:string,epoch?:number)=>void;
}
const PAGE_SIZE=48;
const initialQuery=(runId=''):Query=>({runId,phase:'',epoch:'',incorrectOnly:false,offset:0});
const valueText=(value:unknown)=>value===null||value===undefined?'未知':brief(value,80);
const countText=(value?:number)=>typeof value==='number'?value.toLocaleString():'—';

export function ClassificationResults({projectId,nodeId,nodeName,runId,runStatus,onClose,onInspectSample}:ClassificationResultsProps){
 const [query,setQuery]=useState<Query>(()=>initialQuery(runId||''));
 const [runs,setRuns]=useState<RunInfo[]>([]);
 const [runsLoading,setRunsLoading]=useState(true);
 const [runsError,setRunsError]=useState('');
 const [data,setData]=useState<ClassificationPage|null>(null);
 const [loading,setLoading]=useState(false);
 const [error,setError]=useState('');
 const [revision,setRevision]=useState(0);
 useEffect(()=>{
  const controller=new AbortController();setRunsLoading(true);setRunsError('');setRuns([]);setQuery(initialQuery(runId||''));
  void api<{runs:RunInfo[]}>(projectPath(projectId)+'/runs',{signal:controller.signal}).then(result=>{
   if(controller.signal.aborted)return;setRuns(result.runs);setRunsLoading(false);
   setQuery(current=>current.runId?current:initialQuery(result.runs.find(run=>run.status==='completed')?.run_id||result.runs[0]?.run_id||''));
  }).catch(cause=>{if(!controller.signal.aborted){setRunsError(errorText(cause));setRunsLoading(false);}});
  return()=>controller.abort();
 },[projectId,runId]);
 useEffect(()=>{
  const controller=new AbortController();setData(null);setError('');
  if(!query.runId){setLoading(false);return()=>controller.abort();}
  setLoading(true);
  const parameters=new URLSearchParams({node_id:nodeId,offset:String(query.offset),limit:String(PAGE_SIZE)});
  if(query.phase)parameters.set('phase',query.phase);
  if(query.epoch)parameters.set('epoch',query.epoch);
  if(query.incorrectOnly)parameters.set('incorrect_only','true');
  void api<ClassificationPage>(runPath(projectId,query.runId)+'/classification?'+parameters,{signal:controller.signal}).then(result=>{
   if(controller.signal.aborted)return;setData(result);setLoading(false);
  }).catch(cause=>{if(!controller.signal.aborted){setError(errorText(cause));setLoading(false);}});
  return()=>controller.abort();
 },[projectId,nodeId,query,revision]);
 const unavailable=Boolean(data?.unavailable_outputs?.length);
 const unavailableOnly=unavailable&&!data?.summary.count;
 const summary=unavailableOnly?undefined:data?.summary;
 const status=query.runId===runId?runStatus||runs.find(run=>run.run_id===query.runId)?.status:runs.find(run=>run.run_id===query.runId)?.status;
 const activeStatus=data?.status||status;
 const active=activeStatus==='running'||activeStatus==='paused'||activeStatus==='queued';
 const phases=data?.available_phases?.length?data.available_phases:Object.keys(PHASE_NAMES);
 const epochs=data?.available_epochs||[];
 const selectedPhase=summary?.phase||query.phase;
 const actualScope=selectedPhase?`${PHASE_NAMES[selectedPhase]||selectedPhase}${summary?.epoch!==null&&summary?.epoch!==undefined&&selectedPhase!=='run'?` · 第 ${summary.epoch} 轮`:''}`:'尚无结果';
 const accuracy=typeof summary?.accuracy==='number'&&Number.isFinite(summary.accuracy)?`${(summary.accuracy*100).toFixed(1)}%`:'—';
 const matched=data?.matched_count;
 const hasNext=typeof data?.next_offset==='number';
 const start=data?.samples.length?query.offset+1:0;
 const end=query.offset+(data?.samples.length||0);
 const change=(patch:Partial<Query>)=>setQuery(previous=>({...previous,...patch,offset:0}));
 return <Modal title={`${nodeName} · 分类结果`} onClose={onClose} wide>
  <div className="modal-body classification-results">
   <div className="classification-controls">
    <label>运行记录<select aria-label="分类结果运行记录" value={query.runId} disabled={runsLoading&&!query.runId} onChange={event=>setQuery(initialQuery(event.target.value))}>
     {!query.runId&&<option value="">{runsLoading?'正在读取运行记录…':'尚无运行记录'}</option>}
     {query.runId&&!runs.some(run=>run.run_id===query.runId)&&<option value={query.runId}>当前运行 · {query.runId.slice(0,8)}</option>}
     {runs.map(run=><option value={run.run_id} key={run.run_id}>{run.mode==='train'?'训练':'运行'} · {STATUS_NAMES[run.status]||run.status} · {run.run_id.slice(0,8)}</option>)}
    </select></label>
    <label>查看阶段<select aria-label="分类结果阶段" value={query.phase} disabled={!query.runId} onChange={event=>change({phase:event.target.value,epoch:''})}><option value="">自动 · 最新有效阶段</option>{phases.map(phase=><option key={phase} value={phase}>{PHASE_NAMES[phase]||phase}</option>)}</select></label>
    <label>训练轮次<select aria-label="分类结果轮次" value={query.epoch} disabled={!query.runId||selectedPhase==='run'} onChange={event=>change({epoch:event.target.value})}><option value="">最新轮次</option>{query.epoch&&!epochs.includes(Number(query.epoch))&&<option value={query.epoch}>第 {query.epoch} 轮</option>}{epochs.map(epoch=><option key={epoch} value={String(epoch)}>第 {epoch} 轮</option>)}</select></label>
   </div>
   {unavailable&&<p className="form-error" role="alert">{data?.availability_message||'此备份未包含部分历史输出，当前结果可能不完整。请从原项目重新导出包含结果的新备份。'}</p>}
   {runsError&&<p className="form-error" role="alert">运行列表读取失败：{runsError}</p>}
   {!query.runId&&!runsLoading?<div className="classification-empty"><h3>这个项目还没有运行结果</h3><p>完成训练或运行后，点击出口上的“查看结果”，即可查看来到这里的样本和判断对错。</p></div>:<>
    <div className="classification-scope"><strong>{actualScope}</strong><span>只统计当前出口与所选阶段、轮次，不把多轮训练相加。</span></div>
    <div className="classification-summary" aria-label="此出口分类统计">
     <div><span>到达此出口</span><strong>{countText(summary?.count)}</strong></div>
     <div className="correct"><span>预测正确</span><strong>{countText(summary?.correct_count)}</strong></div>
     <div className="incorrect"><span>预测错误</span><strong>{countText(summary?.incorrect_count)}</strong></div>
     <div><span>无真实标签</span><strong>{countText(summary?.unlabelled_count)}</strong></div>
     <div><span>未判定</span><strong>{countText(summary?summary.unscored_count??0:undefined)}</strong></div>
     <div><span>本出口正确率</span><strong>{accuracy}</strong></div>
    </div>
    <div className="classification-options"><label className="checkbox-row"><input type="checkbox" checked={query.incorrectOnly} disabled={!query.runId} onChange={event=>change({incorrectOnly:event.target.checked})}/>只看错分样本</label><button disabled={loading||!query.runId} onClick={()=>setRevision(value=>value+1)}>刷新结果</button></div>
    <p className="classification-note">正确率只比较已判定对错的样本，无真实标签与未判定不计入。例如，进入“数字 0”出口表示模型预测为 0，真实标签可能是其他数字；错分样本保留原图和真实标签。{active?'任务仍在进行，出口卡片会更新计数；逐样本列表在任务结束后可读取，请届时刷新。':''}</p>
    {loading?<p className="classification-loading" role="status">正在读取此出口的样本…</p>:error?<div className="form-error" role="alert"><p>{error}</p><button onClick={()=>setRevision(value=>value+1)}>重新读取</button></div>:data&&!data.samples.length?<div className="classification-empty"><h3>{unavailableOnly?'历史输出未包含在备份中':query.incorrectOnly?'当前筛选没有错分样本':'当前出口没有样本记录'}</h3><p>{unavailableOnly?'缺失输出无法核对样本和对错，不表示真实样本数为零。':query.incorrectOnly?'可以关闭错分筛选查看全部样本；无真实标签或未判定的样本不计作正确或错误。':'可切换阶段或轮次，也可在训练 / 运行产生结果后刷新。'}</p></div>:<div className="classification-samples">
     {data?.samples.map((sample,index)=>{
      const known=sample.correct===true||sample.correct===false;
      const hasTruth=sample.truth!==null&&sample.truth!==undefined;
      const verdict=sample.correct===true?'预测正确':sample.correct===false?'预测错误':hasTruth?'尚未评价对错':'真实标签未知';
      const preview=sample.preview as {pixels?:unknown;values?:unknown;shape?:unknown}|null|undefined;
      return <article className={'classification-sample '+(sample.correct===true?'correct':sample.correct===false?'incorrect':'unknown')} key={`${sample.sample_id}:${sample.phase}:${sample.epoch}:${sample.step}:${query.offset+index}`}>
       <header><strong title={sample.sample_id}>{sample.sample_id}</strong><span className="classification-verdict">{verdict}</span></header>
       <div className="classification-preview">{Array.isArray(preview?.pixels)?<PixelPreview preview={sample.preview}/>:sample.preview?<pre>{brief(preview?.values??sample.preview,160)}</pre>:<span>此条记录没有保存预览</span>}</div>
       <dl><div><dt>模型预测</dt><dd>{valueText(sample.prediction)}</dd></div><div><dt>真实标签</dt><dd>{valueText(sample.truth)}</dd></div></dl>
       {!known&&<small>{hasTruth?(sample.correctness_reason==='adapted_numeric_result_not_class_label'?'结果已转换为数值，不作为原始类别判定对错。':'本条记录没有保存对错判定。'):'没有真实标签，不评价对错。'}</small>}
       {onInspectSample&&<button onClick={()=>onInspectSample(sample.sample_id,query.runId,sample.phase,sample.epoch)}>查看这条样本的路径</button>}
      </article>;
     })}
    </div>}
    <div className="classification-pagination"><span>{loading?'读取中…':unavailableOnly?'无法读取缺失的历史输出':`显示 ${start}–${end}${typeof matched==='number'?` / ${matched} 条`:''}${query.incorrectOnly?'错分记录':'样本记录'}`}</span><button disabled={loading||query.offset===0} onClick={()=>setQuery(previous=>({...previous,offset:Math.max(0,previous.offset-PAGE_SIZE)}))}>上一页</button><button disabled={loading||!hasNext} onClick={()=>setQuery(previous=>({...previous,offset:data?.next_offset??previous.offset}))}>下一页</button></div>
   </>}
  </div><footer><button onClick={onClose}>关闭结果</button></footer>
 </Modal>;
}
