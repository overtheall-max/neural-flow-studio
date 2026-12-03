import {useEffect,useRef,useState} from 'react';
import {api,errorText,post} from './api';
import {Modal} from './Modal';
import type {Definition,Json} from './types';

type CodeKind='algorithm'|'model';
type Draft={source:string;inputs:string[];outputs:string[];config:string;task:'classification'|'regression'};
const MAX_SOURCE_BYTES=256*1024;
const PORT_NAME=/^[A-Za-z][A-Za-z0-9_]{0,47}$/;

const SCALE_SOURCE=`import numpy as np

def transform(inputs, config):
    # 第一维是样本；每个输出必须保留相同的样本数和顺序。
    values = np.asarray(inputs["in"])
    return {"out": values * float(config.get("factor", 2.0))}
`;
const TWO_INPUT_SOURCE=`import numpy as np

def transform(inputs, config):
    # 工作台先按样本身份对齐 left 和 right，再调用此函数。
    left = np.asarray(inputs["left"])
    right = np.asarray(inputs["right"])
    if left.shape != right.shape:
        raise ValueError("两路输入需要相同的样本形状")
    return {"out": left + right}
`;
const MODEL_SOURCE=`import math
import torch
from torch import nn

class ResidualModel(nn.Module):
    def __init__(self, input_shape, output_size, width):
        super().__init__()
        self.input_layer = nn.Linear(math.prod(input_shape), width)
        self.hidden_layer = nn.Linear(width, width)
        self.output_layer = nn.Linear(width, output_size)

    def forward(self, values):
        hidden = torch.relu(self.input_layer(values.flatten(1)))
        hidden = hidden + torch.relu(self.hidden_layer(hidden))
        return self.output_layer(hidden)

def build_model(input_shape, output_size, config):
    return ResidualModel(input_shape, output_size, int(config.get("width", 32)))
`;

function validatePorts(names:string[],label:string){
 if(names.length<1||names.length>64)throw new Error(`${label}需要 1 至 64 个端口。`);
 if(names.some(name=>!PORT_NAME.test(name))||new Set(names).size!==names.length)throw new Error(`${label}名称必须唯一，以英文字母开头，最多 48 个字母、数字或下划线。`);
}
export function parseModuleConfig(raw:string):Json{
 let value:unknown;
 try{value=JSON.parse(raw);}catch{throw new Error('配置参数需要有效的 JSON，例如 {"factor": 2}。');}
 if(!value||typeof value!=='object'||Array.isArray(value))throw new Error('配置参数必须是 JSON 对象。');
 const finite=(item:unknown):boolean=>typeof item==='number'?Number.isFinite(item):Array.isArray(item)?item.every(finite):item&&typeof item==='object'?Object.values(item).every(finite):true;
 if(!finite(value))throw new Error('配置参数不能包含无限大数值。');
 if(new TextEncoder().encode(raw).length>64*1024)throw new Error('配置参数不能超过 64 KiB。');
 return value as Json;
}

function PortEditor({label,names,disabled,onChange}:{label:string;names:string[];disabled:boolean;onChange:(names:string[])=>void}){
 return <section className="port-editor"><div className="section-title"><h4>{label}</h4><span>{names.length} 个</span></div>
  {names.map((name,index)=><div className="inline-actions" key={index}><label>{label} {index+1}<input aria-label={`${label} ${index+1} 名称`} disabled={disabled} value={name} onChange={event=>onChange(names.map((old,i)=>i===index?event.target.value:old))}/></label><button disabled={disabled||names.length===1} aria-label={`删除${label} ${index+1}`} onClick={()=>onChange(names.filter((_,i)=>i!==index))}>移除</button></div>)}
  <button disabled={disabled||names.length>=64} onClick={()=>{let next=names.length+1;while(names.includes(`port_${next}`))next++;onChange([...names,`port_${next}`]);}}>＋ 添加{label}</button>
 </section>;
}

export function CustomModuleDialog({onClose,onCreated,initialKind='algorithm'}:{onClose:()=>void;onCreated:(definition:Definition)=>Promise<void>|void;initialKind?:CodeKind}){
 const [kind,setKind]=useState<CodeKind>(initialKind);
 const [name,setName]=useState('');
 const [description,setDescription]=useState('');
 const [drafts,setDrafts]=useState<Record<CodeKind,Draft>>({algorithm:{source:SCALE_SOURCE,inputs:['in'],outputs:['out'],config:'{\n  "factor": 2\n}',task:'classification'},model:{source:MODEL_SOURCE,inputs:['in'],outputs:['out'],config:'{\n  "width": 32\n}',task:'classification'}});
 const [trusted,setTrusted]=useState(false);
 const [busy,setBusy]=useState(false);
 const [error,setError]=useState('');
 const [created,setCreated]=useState<Definition|null>(null);
 const fileInput=useRef<HTMLInputElement>(null);
 const draft=drafts[kind];
 const disabled=busy||Boolean(created);
 const patch=(value:Partial<Draft>)=>{setDrafts(old=>({...old,[kind]:{...old[kind],...value}}));if(value.source!==undefined)setTrusted(false);};
 async function readSource(file?:File){
  if(!file)return;
  setError('');
  try{if(file.size>MAX_SOURCE_BYTES)throw new Error('Python 源代码不能超过 256 KiB。');patch({source:await file.text()});}
  catch(cause){setError(errorText(cause));}
  finally{if(fileInput.current)fileInput.current.value='';}
 }
 async function submit(){
  if(busy)return;
  setError('');setBusy(true);
  try{
   let definition=created;
   if(!definition){
    if(!name.trim())throw new Error('请给模块填写名称，让使用者能辨认它的作用。');
    if(!draft.source.trim()||new TextEncoder().encode(draft.source).length>MAX_SOURCE_BYTES)throw new Error('代码不能为空，且不能超过 256 KiB。');
    validatePorts(draft.inputs,'输入端口');validatePorts(draft.outputs,'输出端口');
    const config=parseModuleConfig(draft.config);
    if(!trusted)throw new Error('请阅读代码并勾选执行授权，再保存到模块库。');
    definition=await post<Definition>('/api/modules/code',{name:name.trim(),description:description.trim(),kind,source:draft.source,inputs:draft.inputs.map(port=>({name:port,kind:'batch'})),outputs:draft.outputs.map(port=>({name:port,kind:'batch'})),config,task:draft.task,trusted:true});
    setCreated(definition);
   }
   await onCreated(definition);onClose();
  }catch(cause){setError(errorText(cause));}finally{setBusy(false);}
 }
 return <Modal title="创建自定义模块" onClose={onClose} busy={busy} wide>
  <div className="modal-body">
   <div className="form-grid two"><label>模块名称<input autoFocus aria-label="自定义模块名称" value={name} disabled={disabled} onChange={event=>setName(event.target.value)} placeholder="例如：两路传感器融合"/></label><label>模块实现<select aria-label="自定义模块实现" value={kind} disabled={disabled} onChange={event=>{setKind(event.target.value as CodeKind);setTrusted(false);setError('');}}><option value="algorithm">算法 / 数据适配代码</option><option value="model">完整 PyTorch 模型</option></select></label></div>
   <label>作用说明<input aria-label="自定义模块作用说明" value={description} disabled={disabled} onChange={event=>setDescription(event.target.value)} placeholder="说明输入什么、输出什么；显示在模块库中"/></label>
   {kind==='algorithm'?<><p className="help-block">定义 transform(inputs, config)。inputs 按端口名提供 NumPy 数组；返回相同输出端口名的数组字典。每个数组的第一维是样本，输出应保留样本数和顺序。</p><div className="form-grid two"><PortEditor label="输入端口" names={draft.inputs} disabled={disabled} onChange={inputs=>patch({inputs})}/><PortEditor label="输出端口" names={draft.outputs} disabled={disabled} onChange={outputs=>patch({outputs})}/></div><small className="muted">端口名需与代码中的字典键一致。独立来源先按输入配置的样本对应规则对齐，再进入算法。</small></>:<><p className="help-block">定义 build_model(input_shape, output_size, config)，返回一个 torch.nn.Module。可以编写自定义类、分支与残差结构；工作台提供训练、权重保存和再次加载。</p><div className="form-grid two"><label>模型任务<select aria-label="自定义模型任务" disabled={disabled} value={draft.task} onChange={event=>patch({task:event.target.value as Draft['task']})}><option value="classification">类别预测</option><option value="regression">数值预测</option></select></label><div className="help-block">接口：in → out。需要多路数据时，先通过组合输入或组合模块形成模型的输入。</div></div></>}
   <div className="section-title"><h4>Python 源代码</h4><button disabled={disabled} onClick={()=>fileInput.current?.click()}>读取 .py 文件</button></div>
   <input hidden type="file" accept=".py" ref={fileInput} disabled={disabled} onChange={event=>void readSource(event.target.files?.[0])}/>
   <textarea className="code-editor" aria-label="自定义模块 Python 代码" spellCheck={false} rows={18} disabled={disabled} value={draft.source} onChange={event=>patch({source:event.target.value})}/>
   <div className="inline-actions">{kind==='algorithm'?<><button disabled={disabled} onClick={()=>patch({source:SCALE_SOURCE,inputs:['in'],outputs:['out'],config:'{\n  "factor": 2\n}'})}>载入数值缩放示例</button><button disabled={disabled} onClick={()=>patch({source:TWO_INPUT_SOURCE,inputs:['left','right'],outputs:['out'],config:'{}'})}>载入双路相加示例</button></>:<button disabled={disabled} onClick={()=>patch({source:MODEL_SOURCE,inputs:['in'],outputs:['out'],config:'{\n  "width": 32\n}'})}>载入残差模型示例</button>}</div>
   <small className="muted">示例按钮会替换当前代码。当前可直接导入 numpy、torch、math；其他依赖需要先改写为本应用支持的实现。</small>
   <label>配置参数 JSON<textarea className="code-editor" aria-label="自定义模块配置参数" spellCheck={false} rows={5} disabled={disabled} value={draft.config} onChange={event=>patch({config:event.target.value})}/></label>
   <label className="checkbox-row"><input type="checkbox" checked={trusted} disabled={disabled} onChange={event=>setTrusted(event.target.checked)}/>我已检查并信任此代码，允许它以当前用户权限运行</label>
   <p className="help-block">保存时只检查语法、接口和配置，不会执行代码。真实训练或运行仍可能报告形状、返回值或模型错误；代码并非在安全沙盒内运行。</p>
   {created&&<p className="help-block">模块已经保存；再次点击只会刷新模块库，不会重复创建。</p>}
   {error&&<p className="form-error" role="alert">{error}</p>}
  </div><footer><button disabled={busy} onClick={onClose}>取消</button><button className="primary" disabled={busy} onClick={()=>void submit()}>{busy?'正在检查并保存…':created?'刷新模块库':'保存到模块库'}</button></footer>
 </Modal>;
}

type CodeImplementation={node_id?:string;kind?:string;source?:string;inputs?:unknown;outputs?:unknown;config?:unknown;task?:string};
type CodeDetails={name?:string;kind?:string;trusted?:boolean;implementations?:CodeImplementation[]}&CodeImplementation;
function portText(value:unknown){return Array.isArray(value)?value.map(port=>typeof port==='string'?port:port&&typeof port==='object'?String((port as Json).name||''):String(port)).join(', '):'—';}

export function CodeTrustDialog({moduleId,onClose,onTrusted}:{moduleId:string;onClose:()=>void;onTrusted:(definition:Definition)=>Promise<void>|void}){
 const [details,setDetails]=useState<CodeDetails|null>(null);
 const [loading,setLoading]=useState(true);
 const [busy,setBusy]=useState(false);
 const [checked,setChecked]=useState(false);
 const [error,setError]=useState('');
 const [authorized,setAuthorized]=useState<Definition|null>(null);
 useEffect(()=>{const controller=new AbortController();setLoading(true);setDetails(null);setChecked(false);setAuthorized(null);setError('');void api<CodeDetails>('/api/modules/'+encodeURIComponent(moduleId)+'/code',{signal:controller.signal}).then(value=>{setDetails(value);setLoading(false);}).catch(cause=>{if(!controller.signal.aborted){setError(errorText(cause));setLoading(false);}});return()=>controller.abort();},[moduleId]);
 const implementations=details?.implementations?.length?details.implementations:details?.source?[details]:[];
 async function authorize(){
  if(!checked||busy||!implementations.length)return;
  setBusy(true);setError('');
  try{const definition=authorized||await post<Definition>('/api/modules/'+encodeURIComponent(moduleId)+'/trust',{trusted:true});setAuthorized(definition);await onTrusted(definition);onClose();}
  catch(cause){setError(errorText(cause));}finally{setBusy(false);}
 }
 return <Modal title="检查模块代码" onClose={onClose} busy={busy} wide><div className="modal-body">
  {loading?<p role="status">正在读取模块代码…</p>:<><h3>{details?.name||'模块代码'}</h3><p className="help-block">下面列出此模块包含的全部用户代码。授权后，这些代码可在训练或运行中以当前用户权限执行；它们并非在安全沙盒内运行。</p>
   {implementations.map((implementation,index)=><section className="code-implementation" key={implementation.node_id||index}><div className="section-title"><h4>{implementation.node_id||`代码 ${index+1}`} · {implementation.kind==='model'?'自定义模型':'算法'}</h4></div><p>输入：{portText(implementation.inputs)}　输出：{portText(implementation.outputs)}</p><textarea className="code-editor" aria-label={`模块代码 ${index+1}`} readOnly spellCheck={false} rows={14} value={implementation.source||''}/><details className="advanced"><summary>配置与任务</summary><pre>{JSON.stringify({config:implementation.config||{},task:implementation.task},null,2)}</pre></details></section>)}
   {!implementations.length&&!error&&<p className="form-error">此模块没有可供审核的代码，不能进行执行授权。</p>}
   {details?.trusted?<p className="help-block">此模块已经获得本机执行授权。</p>:<label className="checkbox-row"><input type="checkbox" disabled={busy||!implementations.length} checked={checked} onChange={event=>setChecked(event.target.checked)}/>我已检查并信任上述全部代码，允许以当前用户权限运行</label>}
  </>}
  {error&&<p className="form-error" role="alert">{error}</p>}
 </div><footer><button disabled={busy} onClick={onClose}>{details?.trusted?'关闭':'暂不授权'}</button>{!details?.trusted&&<button className="primary" disabled={loading||busy||!checked||!implementations.length} onClick={()=>void authorize()}>{busy?'正在授权…':authorized?'刷新模块库':'允许此模块执行'}</button>}</footer></Modal>;
}
