import {useEffect,useState} from 'react';
import {api,brief,errorText,formatMs,projectPath} from './api';
import {ModuleIcon,PixelPreview,portsFor} from './FlowComponents';
import {parseModuleConfig} from './CustomModuleDialog';
import {ThemeSettings} from './ThemeProvider';
import {classSource,parseClasses,type ClassResolution,type ClassificationLabel} from './classification';
import type {Dataset,FlowNode,Json,Mode,Settings} from './types';

const layerTypes=[['flatten','展平'],['linear','全连接'],['relu','ReLU'],['tanh','Tanh'],['sigmoid','Sigmoid'],['dropout','Dropout'],['conv2d','二维卷积'],['maxpool2d','最大池化'],['adaptive_avg_pool2d','自适应平均池化']];
export const MLP:Json[]=[{type:'flatten'},{type:'linear',out_features:64},{type:'relu'},{type:'linear',out_features:'auto'}];
export const CNN:Json[]=[{type:'conv2d',out_channels:8,kernel_size:3,padding:1},{type:'relu'},{type:'maxpool2d',kernel_size:2},{type:'flatten'},{type:'linear',out_features:32},{type:'relu'},{type:'linear',out_features:'auto'}];
function layerDefaults(type:string):Json{return type==='linear'?{type,out_features:32}:type==='conv2d'?{type,out_channels:8,kernel_size:3,padding:1}:type==='dropout'?{type,p:0.2}:type==='maxpool2d'?{type,kernel_size:2}:type==='adaptive_avg_pool2d'?{type,output_size:1}:{type};}

const stageFields=['train_dataset','validation_dataset','test_dataset','run_dataset'];
const sampleModes=[['auto','保留样本原始形状'],['scalar','单个数字'],['vector','特征向量'],['image','整张图片像素数组']];
const portPattern=/^[A-Za-z][A-Za-z0-9_]{0,47}$/;
const objectList=(value:unknown):Json[]=>Array.isArray(value)?value.filter(item=>item&&typeof item==='object'&&!Array.isArray(item)) as Json[]:[];

function InstanceConfigEditor({value,defaultValue,locked,model,onApply}:{value:unknown;defaultValue:unknown;locked:boolean;model:boolean;onApply:(configuration:Json)=>void}){
 const serialized=JSON.stringify(value??{},null,2);
 const [draft,setDraft]=useState(serialized);
 const [error,setError]=useState('');
 useEffect(()=>{setDraft(serialized);setError('');},[serialized]);
 return <section className="instance-config"><div className="section-title"><h4>本项目实例参数</h4></div><label>配置参数 JSON<textarea className="code-editor" aria-label="本项目实例配置" spellCheck={false} rows={6} disabled={locked} value={draft} onChange={event=>setDraft(event.target.value)}/></label><div className="inline-actions"><button disabled={locked} onClick={()=>{try{onApply(parseModuleConfig(draft));setError('');}catch(cause){setError(errorText(cause));}}}>应用实例配置</button><button disabled={locked} onClick={()=>{setDraft(JSON.stringify(defaultValue??{},null,2));setError('');}}>载入资源默认配置</button></div>{error&&<p className="form-error" role="alert">{error}</p>}<small className="muted">参数只作用于当前画布中的这个模块，随本项目保存，不修改模块库资源。{model?'修改模型形状后，旧权重可能不兼容，需要重新训练。':''}</small></section>;
}

function InputConfiguration({parameters:p,datasets,mode,locked,onChange,onImport,onPreview}:{parameters:Json;datasets:Dataset[];mode:Mode;locked:boolean;onChange:(value:Json)=>void;onImport:(binding:string,sourceIndex?:number)=>void;onPreview:(datasetId:string)=>void}){
 const inputMode=String(p.input_mode||'single');
 const sources=objectList(p.sources);
 const stages=mode==='train'?[['train_dataset','训练数据',true],['validation_dataset','验证数据',false],['test_dataset','最终测试数据',false]] as const:[['run_dataset','运行数据',true]] as const;
 const patchSource=(index:number,key:string,value:unknown)=>onChange({...p,sources:sources.map((source,i)=>i===index?{...source,[key]:value}:source)});
 const changeMode=(next:string)=>{
  const updated:Json={...p,input_mode:next};
  if(next!=='single'&&sources.length<2){
   const first:Json={port:'left',sample_mode:p.sample_mode||'auto'};
   for(const key of stageFields)first[key]=p[key]||null;
   updated.sources=[sources[0]||first,{port:'right',sample_mode:'auto'}];
  }
  onChange(updated);
 };
 const sampleSelect=(value:Json,index?:number)=><label>每个样本的形式<select aria-label={index===undefined?'单个样本输入模式':`第 ${index+1} 路样本形式`} disabled={locked} value={String(value.sample_mode||'auto')} onChange={e=>index===undefined?onChange({...p,sample_mode:e.target.value}):patchSource(index,'sample_mode',e.target.value)}>{sampleModes.map(([key,label])=><option key={key} value={key}>{label}</option>)}</select></label>;
 const bindings=(value:Json,index?:number)=><div className="input-bindings">{stages.map(([key,label,required])=>{
  const chosen=datasets.find(dataset=>dataset.id===value[key]);
  const sourceLabel=index===undefined?'':`第 ${index+1} 路 `;
  return <div className={'dataset-binding '+(!value[key]&&required?'missing':'')} key={key}>
   <label>{label}<span>{required?'本模式必选':'可选'}</span><select aria-label={sourceLabel+label} disabled={locked} value={String(value[key]||'')} onChange={e=>index===undefined?onChange({...p,[key]:e.target.value||null}):patchSource(index,key,e.target.value||null)}><option value="">尚未选择数据地址</option>{datasets.map(dataset=><option value={dataset.id} key={dataset.id}>{dataset.name}{dataset.count!==undefined?` · ${dataset.count} 个样本`:''}</option>)}</select></label>
   {chosen&&<div className="dataset-path" title={chosen.path}>{chosen.path}{chosen.shape&&<small>单样本形状：{chosen.shape.join(' × ')||'单值'}</small>}</div>}
   <div className="inline-actions"><button disabled={locked} onClick={()=>onImport(key,index)}>导入数据</button><button disabled={!chosen} onClick={()=>chosen&&onPreview(chosen.id)}>查看样本</button></div>
  </div>;
 })}</div>;
 const invalidPorts=sources.some(source=>!portPattern.test(String(source.port||'')))||new Set(sources.map(source=>source.port)).size!==sources.length;
 return <>
  <label>输入组织方式<select aria-label="输入组织方式" disabled={locked} value={inputMode} onChange={e=>changeMode(e.target.value)}><option value="single">单输入 · 一个来源</option><option value="multiple">多输入 · 独立来源分别输出</option><option value="combined">组合输入 · 对应样本合成一条记录</option></select></label>
  {inputMode==='single'?<>{sampleSelect(p)}{bindings(p)}</>:<>
   <label>多路样本对应规则<select aria-label="多路样本对应规则" disabled={locked} value={String(p.alignment||'sample_id')} onChange={e=>onChange({...p,alignment:e.target.value})}><option value="sample_id">按样本编号对应 · 编号集合必须一致</option><option value="position">按行顺序对应 · 各路样本数必须一致</option></select></label>
   <p className="help-block">{p.alignment==='position'?'第 1 行与第 1 行配对，后续依次对应；请先确认各来源的行顺序一致。':'使用相同编号匹配同一个样本，允许来源顺序不同；缺少或重复编号会明确报错。'}{inputMode==='multiple'?'每一路保留独立端口，可连接自定义算法或组合模块。':'各路数值按下方端口顺序拼接到 out，来源名称和样本身份继续保留。'}</p>
   {sources.map((source,index)=><section className="source-card layer-card" key={index}><div className="section-title"><h4>来源 {index+1}</h4><button disabled={locked||sources.length<=2} onClick={()=>onChange({...p,sources:sources.filter((_,i)=>i!==index)})}>移除此路</button></div>
    <label>{inputMode==='multiple'?'输出端口名称':'组合字段名称'}<input aria-label={`第 ${index+1} 路端口名称`} disabled={locked} value={String(source.port||'')} onChange={e=>patchSource(index,'port',e.target.value)} placeholder={index?'right':'left'}/></label>
    {sampleSelect(source,index)}{bindings(source,index)}
   </section>)}
   {invalidPorts&&<p className="form-error" role="alert">来源名称必须互不重复，以英文字母开头，最多 48 个字母、数字或下划线。</p>}
   <button className="full-button" disabled={locked||sources.length>=16} onClick={()=>{let number=sources.length+1;while(sources.some(source=>source.port===`input_${number}`))number++;onChange({...p,sources:[...sources,{port:`input_${number}`,sample_mode:'auto'}]});}}>＋ 增加独立来源</button>
   <small className="muted">修改端口名称后，请检查画布上的对应连线。批次大小只决定每次计算多少个完整样本，不会增加输入来源。</small>
  </>}
  <p className="help-block">一张图片始终是一个样本，不会按像素行拆开。验证和测试数据可选；训练和运行使用各自的数据绑定。</p>
 </>;
}

function RouteConfiguration({parameters:p,locked,resolution,onChange}:{parameters:Json;locked:boolean;resolution?:ClassResolution;onChange:(parameters:Json)=>void}){
 const serialized=JSON.stringify(p.classes||[]);
 const source=classSource(p);
 const [draft,setDraft]=useState(serialized);
 const [draftSource,setDraftSource]=useState(source);
 const [error,setError]=useState('');
 useEffect(()=>{setDraft(serialized);setDraftSource(source);setError('');},[serialized,source]);
 const classes=Array.isArray(p.classes)?p.classes:[];
 const inferredDigits=Boolean(p.expanded_from_output)&&classes.length===10&&classes.every((value,index)=>value===index);
 const matching=String(p.label_matching||(inferredDigits?'digit_string':'exact'));
 function apply(){try{onChange({...p,class_source:draftSource,...(draftSource==='manual'?{classes:parseClasses(draft)}:{})});setError('');}catch(cause){setError(errorText(cause));}}
 const origin=resolution?.source==='model'?'当前保存模型':resolution?.source==='training_data'?'已绑定训练数据':resolution?.source==='manual'?'手动配置':source==='auto'?(classes.length?'自动解析（已保存类别）':'等待解析'):'手动配置';
 return <>
  <label>分类分发方式<select aria-label="分类分发方式" disabled={locked} value={String(p.mode||'binary')} onChange={event=>onChange({...p,mode:event.target.value})}><option value="binary">两路分流 · 匹配 / 其他</option><option value="per_class">每个预测类别独立出口</option></select></label>
  <label>类别来源<select aria-label="类别来源" disabled={locked} value={draftSource} onChange={event=>{setDraftSource(event.target.value as 'auto'|'manual');setError('');}}><option value="auto">自动 · 使用数据或模型类别</option><option value="manual">手动指定类别</option></select></label>
  {draftSource==='manual'?<label>{p.mode==='per_class'?'分发类别（按出口顺序）':'匹配的预测类别'}<input aria-label="分发类别" disabled={locked} value={draft} onChange={event=>setDraft(event.target.value)} onKeyDown={event=>{if(event.key==='Enter'&&!event.nativeEvent.isComposing){event.preventDefault();apply();}}}/><small>JSON 数组，如 [10, 20]、["cat", "dog"]。文字类别加双引号；"01" 与 "1" 会完整保留。点击应用或按 Enter 后才修改。</small></label>:<p className="help-block">训练使用绑定训练数据的类别；运行使用当前模型的类别。无法确定时会提示配置，不会猜测类别。</p>}
  <button disabled={locked} onClick={apply}>{draftSource==='auto'?'解析自动类别':'应用分发类别'}</button>{error&&<p className="form-error" role="alert">{error}</p>}
  <p className="help-block">当前类别来源：{origin}{resolution?.status==='unresolved'?' · '+(resolution.reason||'尚无法确定类别，请绑定数据或手动填写。'):''}</p>
  <label>标签匹配<select aria-label="标签匹配" disabled={locked} value={matching} onChange={event=>onChange({...p,label_matching:event.target.value})}><option value="exact">严格匹配类型与值</option><option value="digit_string">兼容数字 0–9 的文字标签</option></select></label><small>数字兼容仅把单字符“0”至“9”与对应整数视为同类；不转换“01”“1.0”或其他类名，原标签仍会保留。</small>
  {p.mode==='per_class'?<><div className="preview-metadata" aria-label="类别出口对应关系">{classes.map((value,index)=><span key={index}>出口 {index+1}：<b>{JSON.stringify(value)}</b></span>)}</div><p className="help-block">每个类别走自己的出口，未列出的预测会明确报错。调整顺序会保留同类别的连线；删除类别只移除该类别的线，新类别不会沿用旧线。</p></>:<p className="help-block">所列预测类别走“匹配”，其余预测走“其他”。</p>}
 </>;
}

function OutputClassConfiguration({locked,resolution,onPrepare}:{locked:boolean;resolution?:ClassResolution;onPrepare:(classes?:ClassificationLabel[])=>void}){
 const [source,setSource]=useState<'auto'|'manual'>('auto');
 const [draft,setDraft]=useState('[]');
 const [error,setError]=useState('');
 function apply(){try{onPrepare(source==='manual'?parseClasses(draft):undefined);setError('');}catch(cause){setError(errorText(cause));}}
 return <fieldset><legend>分类出口</legend><label>类别来源<select aria-label="输出类别来源" disabled={locked} value={source} onChange={event=>{setSource(event.target.value as 'auto'|'manual');setError('');}}><option value="auto">自动 · 使用数据或模型类别</option><option value="manual">手动指定类别</option></select></label>{source==='manual'&&<label>类别列表<input aria-label="输出类别列表" value={draft} disabled={locked} onChange={event=>setDraft(event.target.value)} onKeyDown={event=>{if(event.key==='Enter'&&!event.nativeEvent.isComposing){event.preventDefault();apply();}}}/><small>JSON 数组，如 [10, 20] 或 ["cat", "dog"]。文字类别加双引号。</small></label>}<p className="help-block">类别确定后会在画布连接分类分流与各类结果，当前总结果保留。{resolution?.status==='unresolved'?' '+resolution.reason:''}</p><button disabled={locked} onClick={apply}>{source==='auto'?'解析自动类别':'应用分类出口'}</button>{error&&<p className="form-error" role="alert">{error}</p>}</fieldset>;
}

export interface InspectorProps {node?:FlowNode;datasets:Dataset[];projectId:string;mode:Mode;locked:boolean;onParams:(id:string,params:Json)=>void;onName:(id:string,name:string)=>void;onRemove:(id:string)=>void;onImport:(binding:string,sourceIndex?:number)=>void;onReviewCode?:(moduleId:string)=>void;classResolution?:ClassResolution;classificationRoute?:{id:string;name?:string};onOpenClassification?:(id:string)=>void;onPrepareOutput?:(classes?:ClassificationLabel[])=>void}
export function Inspector({node,datasets,projectId,mode,locked,onParams,onName,onRemove,onImport,onReviewCode,classResolution,classificationRoute,onOpenClassification,onPrepareOutput}:InspectorProps){
 const [raw,setRaw]=useState('');const [rawError,setRawError]=useState('');
 const [preview,setPreview]=useState<Json|null>(null);const [previewError,setPreviewError]=useState('');
 useEffect(()=>{setRaw(JSON.stringify(node?.data.parameters||{},null,2));setRawError('');},[node?.id,node?.data.parameters]);
 if(!node)return <div className="inspector-empty"><span>◎</span><h3>选择一个模块</h3><p>点击画布模块，配置数据、网络结构、输出和项目内文件夹。</p></div>;
 const {spec,parameters:p,stats}=node.data;
 const codeSpec=spec as typeof spec&{code_kind?:string;requires_code_trust?:boolean;trusted?:boolean};
 const patch=(key:string,value:unknown)=>onParams(node.id,{...p,[key]:value});
 const layers=Array.isArray(p.architecture)?p.architecture.filter(l=>l&&typeof l==='object'&&!Array.isArray(l)) as Json[]:MLP;
 const layerPatch=(index:number,key:string,value:unknown)=>patch('architecture',layers.map((l,i)=>i===index?{...l,[key]:value}:l));
 const field=(label:string,key:string,type='text',fallback:unknown='')=><label>{label}<input disabled={locked} type={type} value={String(p[key]??fallback)} onChange={e=>patch(key,type==='number'?Number(e.target.value):e.target.value)}/></label>;
 async function viewDataset(id:string){setPreviewError('');try{setPreview(await api<Json>(projectPath(projectId)+'/datasets/'+encodeURIComponent(id)+'/preview'));}catch(e){setPreviewError(errorText(e));}}
 return <div className="inspector-content">
  <div className="inspector-module-title"><span><ModuleIcon type={spec.type} icon={spec.icon} mini={spec.mini_graph}/></span><div><strong>{node.data.name}</strong><small>{portsFor(spec,p,'inputs').length} 个输入口 · {portsFor(spec,p,'outputs').length} 个输出口</small></div></div>
  <p className="module-description">{spec.description}</p>
  {!!node.data.errors?.length&&<div className="form-error">{node.data.errors.map((e,i)=><p key={i}>{e.message}</p>)}</div>}
  <label>模块名称<input value={node.data.name} disabled={locked} onChange={e=>onName(node.id,e.target.value)}/></label>
  {spec.type==='input'&&<InputConfiguration parameters={p} datasets={datasets} mode={mode} locked={locked} onChange={params=>onParams(node.id,params)} onImport={onImport} onPreview={id=>void viewDataset(id)}/>}
  {previewError&&<p className="form-error" role="alert">{previewError}</p>}
  {spec.type==='combine'&&<><label>组合操作<select aria-label="组合操作" disabled={locked} value={String(p.operation||'concat')} onChange={e=>patch('operation',e.target.value)}><option value="concat">拼接各路特征</option><option value="add">对应数值相加</option><option value="multiply">对应数值相乘</option></select></label><label>输入端口（按顺序，逗号分隔）<input aria-label="组合输入端口" disabled={locked} value={Array.isArray(p.ports)?p.ports.join(', '):'left, right'} onChange={e=>patch('ports',e.target.value.split(',').map(value=>value.trim()))}/></label><small className="muted">每个端口连接一路来源；只有同一编号的样本会组合。相加、相乘要求各路样本形状一致。</small></>}
  {spec.type==='normalize'&&<><label>处理方式<select disabled={locked} value={String(p.method||'divide')} onChange={e=>patch('method',e.target.value)}><option value="divide">除以指定数值</option><option value="standard">训练集标准化</option></select></label>{p.method!=='standard'?field('除数','divisor','number',16):<p className="help-block">均值与标准差仅由训练数据拟合，验证、测试和运行复用已保存状态。</p>}</>}
  {spec.type==='adapt'&&<><label>结果用途<select aria-label="适配结果用途" disabled={locked} value={String(p.task||'values')} onChange={event=>patch('task',event.target.value)}><option value="values">后续处理的数值 / 数组</option><option value="classification">分类与分流</option><option value="regression">数值预测</option></select></label><label>适配操作<select aria-label="适配操作" disabled={locked} value={String(p.adapter||'identity')} onChange={event=>patch('adapter',event.target.value)}><option value="identity">保留原值与上游判断</option><option value="argmax">最大值位置 · 类别索引</option><option value="softmax">Softmax 概率与最大值类别</option><option value="threshold">逐元素阈值判断 · 0 / 1</option></select></label>{p.adapter==='threshold'&&field('适配阈值','threshold','number',.5)}<p className="help-block">适配后仍保留同一个样本的身份和路径。此模块只改变结果的表达，不训练新模型；可继续连接分流、算法或结果出口。</p></>}
  {spec.type==='network'&&<><label>学习任务<select disabled={locked} value={String(p.task||'classification')} onChange={e=>patch('task',e.target.value)}><option value="classification">类别预测</option><option value="regression">数值预测</option></select></label><div className="section-title"><h4>网络结构</h4><span>顺序执行</span></div><div className="preset-buttons"><button disabled={locked} onClick={()=>patch('architecture',structuredClone(MLP))}>全连接预设</button><button disabled={locked} onClick={()=>patch('architecture',structuredClone(CNN))}>卷积预设</button></div>
   <div className="layer-list">{layers.map((l,i)=><div className="layer-card" key={i}><div className="layer-heading"><span>{String(i+1).padStart(2,'0')}</span><select aria-label={'第'+(i+1)+'层类型'} value={String(l.type||'linear')} disabled={locked} onChange={e=>patch('architecture',layers.map((old,j)=>i===j?layerDefaults(e.target.value):old))}>{layerTypes.map(([value,label])=><option key={value} value={value}>{label}</option>)}</select><button className="icon-button" title="上移层" disabled={locked||i===0} onClick={()=>{const n=[...layers];[n[i-1],n[i]]=[n[i],n[i-1]];patch('architecture',n);}}>↑</button><button className="icon-button" title="删除层" disabled={locked} onClick={()=>patch('architecture',layers.filter((_,j)=>i!==j))}>×</button></div>
    {l.type==='linear'&&<label>输出维度<input aria-label={'第'+(i+1)+'层输出维度'} disabled={locked} value={String(l.out_features??32)} onChange={e=>layerPatch(i,'out_features',e.target.value.trim()&&Number.isFinite(Number(e.target.value))?Number(e.target.value):e.target.value)}/><small>最后一层可填 auto，按类别数 / 目标维度确定。</small></label>}
    {l.type==='conv2d'&&<div className="form-grid two"><label>通道<input type="number" min="1" disabled={locked} value={Number(l.out_channels??8)} onChange={e=>layerPatch(i,'out_channels',Number(e.target.value))}/></label><label>卷积核<input type="number" min="1" disabled={locked} value={Number(l.kernel_size??3)} onChange={e=>layerPatch(i,'kernel_size',Number(e.target.value))}/></label><label>Padding<input type="number" min="0" disabled={locked} value={Number(l.padding??0)} onChange={e=>layerPatch(i,'padding',Number(e.target.value))}/></label></div>}
    {l.type==='dropout'&&<label>丢弃比例<input type="number" step=".05" min="0" max=".95" disabled={locked} value={Number(l.p??0.2)} onChange={e=>layerPatch(i,'p',Number(e.target.value))}/></label>}
    {l.type==='maxpool2d'&&<label>池化核<input type="number" min="1" disabled={locked} value={Number(l.kernel_size??2)} onChange={e=>layerPatch(i,'kernel_size',Number(e.target.value))}/></label>}
    {l.type==='adaptive_avg_pool2d'&&<label>输出边长<input type="number" min="1" disabled={locked} value={Number(l.output_size??1)} onChange={e=>layerPatch(i,'output_size',Number(e.target.value))}/></label>}
   </div>)}</div><button className="full-button" disabled={locked} onClick={()=>patch('architecture',[...layers,{type:'linear',out_features:32}])}>＋ 添加一层</button><label className="checkbox-row"><input disabled={locked} type="checkbox" checked={p.frozen===true} onChange={e=>patch('frozen',e.target.checked)}/>训练时冻结已有权重</label></>}
  {spec.type==='output'&&(p.task||'classification')==='classification'&&(classificationRoute?<p className="help-block">类别出口由“{classificationRoute.name||'分类分流'}”配置。<button onClick={()=>onOpenClassification?.(classificationRoute.id)}>编辑类别分流</button></p>:onPrepareOutput?<OutputClassConfiguration key={node.id} locked={locked} resolution={classResolution} onPrepare={onPrepareOutput}/>:null)}
  {spec.type==='route'&&<RouteConfiguration key={node.id} parameters={p} locked={locked} resolution={classResolution} onChange={parameters=>onParams(node.id,parameters)}/>}
  {spec.type==='output'&&<><label>输出内容<select aria-label="输出内容" disabled={locked} value={String(p.task||'classification')} onChange={e=>patch('task',e.target.value)}><option value="classification">类别、分数与计数</option><option value="regression">预测数值与误差</option><option value="values">处理后的数值</option></select></label><label>输出适配<select aria-label="输出适配" disabled={locked} value={String(p.adapter||'identity')} onChange={e=>patch('adapter',e.target.value)}><option value="identity">保留原始结果</option><option value="argmax">最大值位置 · 转为类别索引</option><option value="softmax">Softmax · 转为分数分布</option><option value="threshold">阈值判断 · 转为 0 / 1</option></select></label>{p.adapter==='threshold'&&field('判断阈值','threshold','number',.5)}{field('输出目录','output_dir','text','outputs')}<label>保存格式<select aria-label="保存格式" disabled={locked} value={String(p.format||'jsonl')} onChange={e=>patch('format',e.target.value)}><option value="jsonl">JSON Lines</option><option value="csv">CSV</option></select></label><p className="help-block">相对目录属于当前项目。绝对目录下会使用 neural-flow-{projectId} 子目录；每次运行再使用独立位置，避免写入其他项目。样本编号随适配后的结果一起保存。</p></>}
  {spec.type==='module'&&<><div className="reusable-summary"><ModuleIcon type="module" icon={spec.icon} mini={spec.mini_graph}/><div><strong>{spec.name}</strong><small>{codeSpec.code_kind==='algorithm'?'用户算法 · 按声明端口调用':spec.ready_for_run?'包含可运行的保存状态':'包含可训练的调用结构'}</small></div></div>{codeSpec.code_kind!=='algorithm'&&<label className="checkbox-row"><input disabled={locked} type="checkbox" checked={p.trainable===true} onChange={e=>patch('trainable',e.target.checked)}/>允许本项目训练其私有副本</label>}{codeSpec.requires_code_trust&&<div className={codeSpec.trusted?'help-block':'form-error'}><p>{codeSpec.trusted?'此模块代码已获本机执行授权。':'此模块包含尚未授权的用户代码，授权前不能执行。'}</p><button disabled={locked||!onReviewCode} onClick={()=>onReviewCode?.(spec.module_id||spec.id||String(p.module_id||''))}>{codeSpec.trusted?'查看模块代码':'检查代码并授权'}</button></div>}<small className="muted">参数和训练修改保存在当前项目，共享模块资源保持独立。</small></>}
  {spec.type==='module'&&(codeSpec.code_kind==='algorithm'||codeSpec.code_kind==='model')&&<InstanceConfigEditor key={node.id} value={p.config??spec.defaults.config} defaultValue={spec.defaults.config} locked={locked} model={codeSpec.code_kind==='model'} onApply={configuration=>patch('config',configuration)}/>}
  {spec.type!=='input'&&spec.type!=='output'&&<details className="advanced"><summary>中间过程文件夹</summary><label>模块使用目录<input aria-label="模块使用目录" disabled={locked} value={String(p.workdir||'')} placeholder="例如 intermediate/features，或明确指定绝对路径" onChange={e=>{const next={...p};if(e.target.value)next.workdir=e.target.value;else delete next.workdir;onParams(node.id,next);}}/></label><small>留空使用默认位置。相对路径属于当前项目；绝对目录下使用 neural-flow-{projectId} 私有子目录。封装模块时不携带本项目目录。</small></details>}
  {stats&&<div className="stat-detail"><h4>实测模块状态</h4><dl><dt>平均批次耗时</dt><dd>{formatMs(stats.mean_service_ms)} ms</dd><dt>P95 批次耗时</dt><dd>{formatMs(stats.p95_service_ms)} ms</dd><dt>上一批次大小</dt><dd>{stats.last_batch_size??'—'}</dd><dt>平均摊销 / 样本</dt><dd>{formatMs(stats.amortized_ms_per_sample)} ms</dd><dt>当前等待 / 处理中</dt><dd>{stats.queue_depth} / {stats.active_samples}</dd><dt>峰值等待 / 处理中</dt><dd>{stats.peak_queue_depth??stats.queue_depth} / {stats.peak_active_samples??stats.active_samples}</dd><dt>已处理样本</dt><dd>{stats.processed_samples}</dd></dl><small>{stats.timing_scope==='sum_internal_batch_service'?'封装模块统计每批内部服务时间之和，不含节点间等待；P95由每批合计值计算。 ':''}批次摊销不等于单个样本独立执行耗时。排队只统计已到达的数据。</small></div>}
  <details className="advanced"><summary>高级参数 JSON</summary><textarea className="code-editor" disabled={locked} value={raw} onChange={e=>setRaw(e.target.value)}/>{rawError&&<p className="form-error">{rawError}</p>}<button disabled={locked} onClick={()=>{try{const parsed=JSON.parse(raw);if(!parsed||typeof parsed!=='object'||Array.isArray(parsed))throw new Error('参数必须是对象。');if(parsed.architecture!==undefined&&(!Array.isArray(parsed.architecture)||parsed.architecture.some((l:unknown)=>!l||typeof l!=='object'||Array.isArray(l)||typeof (l as Json).type!=='string')))throw new Error('architecture 必须是包含 type 的层对象数组。');onParams(node.id,parsed);setRawError('');}catch(e){setRawError(errorText(e));}}}>应用高级参数</button></details>
  <button className="danger-outline full-button" disabled={locked} onClick={()=>onRemove(node.id)}>删除这个模块</button>
  {preview&&<section className="dataset-preview" aria-label="数据样本预览"><div className="section-title"><h4>数据样本预览</h4><button onClick={()=>setPreview(null)}>收起预览</button></div><div className="preview-metadata"><span>样本数 <b>{String(preview.count??preview.sample_count??'—')}</b></span><span>形状 <b>{brief(preview.shape)}</b></span><span>标签 <b>{brief(preview.labels,160)}</b></span></div><div className="preview-samples">{Array.isArray(preview.samples)&&preview.samples.map((s,index)=>{const sample=s as Json;return <div key={index}><PixelPreview preview={sample.preview}/><strong>{brief(sample.sample_id,35)}</strong><small>标签：{brief(sample.label)}</small><pre>{JSON.stringify(sample.preview??sample,null,2)}</pre></div>;})}</div></section>}
 </div>;
}

export function SettingsInspector({settings,onChange,locked,activeModel}:{settings:Settings;onChange:(s:Settings)=>void;locked:boolean;activeModel?:string|null}){
 const patch=(key:keyof Settings,value:unknown)=>onChange({...settings,[key]:value});
 return <div className="inspector-content"><h3>项目训练设置</h3><p className="module-description">设置与本项目一起保存。每次运行会冻结自己的配置快照。</p><div className="form-grid two"><label>训练轮数<input aria-label="训练轮数" type="number" min="1" max="500" disabled={locked} value={settings.epochs} onChange={e=>patch('epochs',Number(e.target.value))}/></label><label>批次大小<input type="number" min="1" disabled={locked} value={settings.batch_size} onChange={e=>patch('batch_size',Number(e.target.value))}/></label><label>学习率<input type="number" step=".001" min=".000001" disabled={locked} value={settings.learning_rate} onChange={e=>patch('learning_rate',Number(e.target.value))}/></label><label>随机种子<input type="number" disabled={locked} value={settings.seed} onChange={e=>patch('seed',Number(e.target.value))}/></label></div><label>执行设备<select disabled={locked} value={settings.device} onChange={e=>patch('device',e.target.value)}><option value="cpu">CPU</option><option value="auto">自动选择</option><option value="mps">Apple MPS</option><option value="cuda">CUDA</option></select></label><label className="checkbox-row"><input aria-label="生成训练逐样本回放" disabled={locked} type="checkbox" checked={settings.training_replay===true} onChange={event=>patch('training_replay',event.target.checked)}/>生成训练逐样本回放</label><p className="help-block">开始训练前选择。关闭时跳过训练阶段的逐样本轨迹以保持训练速度，验证、测试与运行阶段的逐样本轨迹、训练指标和分类结果照常保留；它独立于“保存记录”开关。</p><label className="checkbox-row"><input disabled={locked} type="checkbox" checked={settings.save_model} onChange={e=>patch('save_model',e.target.checked)}/>保存本次训练权重到项目</label><p className="help-block">选择保存后，运行模式可复用本次权重。保存到其他项目可用的模块库，需要另外执行“封装为模块”。</p><div className="model-reference"><span>当前保存模型</span><strong>{activeModel?activeModel.slice(0,16):'尚无保存模型'}</strong><small>{activeModel?'运行时还会校验当前结构与保存状态是否一致。':'完成训练并保存，或使用已导入的可运行模块。'}</small></div><ThemeSettings/></div>;
}
