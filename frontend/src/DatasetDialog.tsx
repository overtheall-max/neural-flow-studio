import {useRef,useState} from 'react';
import {api,errorText,post,projectPath} from './api';
import {Modal} from './Modal';
import type {Dataset,Json} from './types';

export function DatasetDialog({projectId,onClose,onImported,initialRun=false,contextLabel}:{projectId:string;onClose:()=>void;onImported:(d:Dataset)=>Promise<void>|void;initialRun?:boolean;contextLabel?:string}){
 const [kind,setKind]=useState('csv');
 const [method,setMethod]=useState<'files'|'path'>('files');
 const [files,setFiles]=useState<File[]>([]);
 const [path,setPath]=useState('');
 const [label,setLabel]=useState(initialRun?'':'label');
 const [idColumn,setIdColumn]=useState('id');
 const [features,setFeatures]=useState('');
 const [height,setHeight]=useState(28);
 const [width,setWidth]=useState(28);
 const [channels,setChannels]=useState(1);
 const [labelsMode,setLabelsMode]=useState(initialRun?'none':'auto');
 const [busy,setBusy]=useState(false);
 const [error,setError]=useState('');
 const [imported,setImported]=useState<Dataset|null>(null);
 const disabled=busy||imported!==null;
 const input=useRef<HTMLInputElement>(null);
 const folder=useRef<HTMLInputElement>(null);
 async function submit(){
  setError('');setBusy(true);
  try{
   let result=imported;
   if(!result){
   const options:Json={};
   if(kind==='csv'){
    options.label_column=label.trim()||null;options.id_column=idColumn.trim()||null;
    const selectedFeatures=features.split(',').map(s=>s.trim()).filter(Boolean);
    if(selectedFeatures.length)options.feature_columns=selectedFeatures;
   }
   if(kind==='image_folder'){
    if(![height,width].every(value=>Number.isInteger(value)&&value>=4&&value<=512))throw new Error('图片高度和宽度都需要是 4 至 512 的整数。');
    options.size=[height,width];options.channels=channels;options.labels_mode=labelsMode;
   }
   
   if(method==='path'){if(!path.trim())throw new Error('请填写本机数据文件或文件夹地址。');result=await post<Dataset>(projectPath(projectId)+'/datasets/import-path',{path:path.trim(),kind,options});}
   else{
    if(!files.length)throw new Error('请先选择数据文件或图片文件夹。');
    const body=new FormData();body.append('kind',kind);body.append('options',JSON.stringify(options));
    for(const file of files)body.append('files',file,file.webkitRelativePath||file.name);
    result=await api<Dataset>(projectPath(projectId)+'/datasets/upload',{method:'POST',body});
   }
   setImported(result);
   }
   await onImported(result);onClose();
  }catch(e){setError(errorText(e));}finally{setBusy(false);}
 }
 return <Modal title="导入项目数据" onClose={onClose} busy={busy}>
  <div className="modal-body">{contextLabel&&<p className="help-block">导入后绑定到：<strong>{contextLabel}</strong></p>}<p className="help-block">数据会复制到当前项目的独立目录。一行是一个数值样本，一张图片是一个完整样本；多路来源在输入模块中分别选择，再明确如何对应同一个样本。</p>
   <div className="form-grid two"><label>数据类型<select aria-label="数据类型" value={kind} disabled={disabled} onChange={e=>{setKind(e.target.value);setFiles([]);}}><option value="csv">CSV 数值表格</option><option value="npz">NPZ 数组数据</option><option value="image_folder">图片文件夹</option></select></label><label>导入方式<select aria-label="导入方式" value={method} disabled={disabled} onChange={e=>setMethod(e.target.value as typeof method)}><option value="files">浏览并选择</option><option value="path">本机文件地址</option></select></label></div>
   {method==='path'?<label>文件 / 文件夹地址<input disabled={disabled} value={path} onChange={e=>setPath(e.target.value)} placeholder={kind==='image_folder'?'/Users/你的用户名/datasets/images':'/Users/你的用户名/datasets/train.csv'}/><small>选择源地址后，工作台会把数据导入本项目，不修改原文件。</small></label>:<div className="file-picker"><span className="large-symbol">↥</span><strong>{files.length?'已选择 '+files.length+' 个文件':'选择要导入的数据'}</strong><small>{kind==='image_folder'?'有标签图片按“类别 / 图片”子文件夹组织。':'NPZ 使用 X / y / ids；CSV 第一行为列名。'}</small><button onClick={()=>kind==='image_folder'?folder.current?.click():input.current?.click()} disabled={disabled}>{kind==='image_folder'?'选择图片文件夹':'选择数据文件'}</button><input hidden disabled={disabled} ref={input} type="file" accept={kind==='csv'?'.csv':'.npz'} onChange={e=>setFiles(Array.from(e.target.files||[]))}/><input hidden disabled={disabled} ref={el=>{folder.current=el;if(el){el.setAttribute('webkitdirectory','');el.setAttribute('directory','');}}} type="file" multiple onChange={e=>setFiles(Array.from(e.target.files||[]).filter(f=>/\.(png|jpe?g)$/i.test(f.name)))}/>{files.length>0&&<small>{files.slice(0,3).map(f=>f.webkitRelativePath||f.name).join(' · ')}{files.length>3?' …':''}</small>}</div>}
   {kind==='csv'&&<div className="form-grid two"><label>目标 / 标签列<input disabled={disabled} value={label} onChange={e=>setLabel(e.target.value)} placeholder="无标签数据留空"/><small>分类填写类别列，回归填写目标数值列；只做算法处理或预测时可留空。</small></label><label>样本编号列（可选）<input disabled={disabled} value={idColumn} onChange={e=>setIdColumn(e.target.value)} placeholder="id"/><small>多路按编号配对时，各来源应使用同一套样本编号。缺少编号时会按行自动编号。</small></label><label className="full">特征列（可选，逗号分隔）<input disabled={disabled} value={features} onChange={e=>setFeatures(e.target.value)} placeholder="留空时使用其余数值列"/><small>只选一列可形成单数字输入；多列形成一个样本的特征向量，不会被误当成多个独立来源。</small></label></div>}
   {kind==='npz'&&<p className="help-block">X 的第一维是样本数，其余维度属于同一个样本；例如一张图片应是 X 中的一个元素。y 为可选目标，ids 为可选样本编号。</p>}
   {kind==='image_folder'&&<div className="form-grid two"><label>图片高度<input disabled={disabled} type="number" min="4" max="512" value={height} onChange={e=>setHeight(Number(e.target.value))}/></label><label>图片宽度<input disabled={disabled} type="number" min="4" max="512" value={width} onChange={e=>setWidth(Number(e.target.value))}/></label><label>通道<select aria-label="图片通道" disabled={disabled} value={channels} onChange={e=>setChannels(Number(e.target.value))}><option value={1}>灰度 · 1 通道</option><option value={3}>RGB · 3 通道</option></select></label><label>图片标签来源<select aria-label="图片标签来源" disabled={disabled} value={labelsMode} onChange={e=>setLabelsMode(e.target.value)}><option value="auto">自动按目录结构识别</option><option value="folders">使用子文件夹名作为标签</option><option value="none">不读取标签（用于预测）</option></select></label></div>}
   <small className="muted">未知真实标签时，界面只展示预测结果，不将其标为“正确”。导入后的数据和绑定随项目保存。</small>
   {imported&&<p className="help-block">数据已成功导入本项目。绑定尚未完成时，重试只会刷新并绑定这份数据，不会重复复制。</p>}
   {error&&<div className="form-error" role="alert">{error}</div>}
  </div><footer><button disabled={busy} onClick={onClose}>{imported?'关闭':'取消'}</button><button className="primary" disabled={busy} onClick={()=>void submit()}>{busy?(imported?'正在重新绑定…':'正在复制并检查…'):imported?'重试绑定已导入数据':'导入并选择'}</button></footer>
 </Modal>;
}
