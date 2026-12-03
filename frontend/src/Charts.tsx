import {useMemo,useState} from 'react';
import {PHASE_NAMES,type Metric} from './types';
const colors:Record<string,string>={train:'#83e3b4',validation:'#8aaefe',test:'#e7ba83',run:'#c0a0e4'};
export function MetricsChart({metrics}:{metrics:Metric[]}){
 const [field,setField]=useState<'loss'|'accuracy'|'mae'|'rmse'>('loss');
 const available=metrics.filter(m=>typeof m[field]==='number'&&Number.isFinite(m[field]));
 const groups=useMemo(()=>{const map=new Map<string,Map<number,Metric>>();for(const m of available){const key=m.phase+(m.node_id?'/'+m.node_id:'');if(!map.has(key))map.set(key,new Map());map.get(key)!.set(m.epoch,m);}return [...map].map(([key,values])=>({key,rows:[...values.values()].sort((a,b)=>a.epoch-b.epoch)}));},[available]);
 const maximum=Math.max(0.001,...available.map(m=>m[field] as number));
 const maxEpoch=Math.max(1,...available.map(m=>m.epoch));
 const minimum=field==='loss'?Math.min(0,...available.map(m=>m[field] as number)):0;
 const x=(e:number)=>44+(e-1)/Math.max(1,maxEpoch-1)*660;
 const y=(v:number)=>178-(v-minimum)/(maximum-minimum||1)*150;
 return <div className="metrics-chart"><div className="chart-toolbar"><h3>实际轮次指标</h3><select aria-label="指标类型" value={field} onChange={e=>setField(e.target.value as typeof field)}><option value="loss">Loss</option><option value="accuracy">准确率</option><option value="mae">MAE</option><option value="rmse">RMSE</option></select><span>横轴：轮次</span></div>
 {available.length?<><svg viewBox="0 0 740 210" role="img" aria-label={field+'随训练轮次变化'}>{[0,.25,.5,.75,1].map(t=><g key={t}><line x1="44" y1={28+t*150} x2="710" y2={28+t*150} stroke="#2d3d52" strokeDasharray="3 4"/><text x="36" y={32+t*150} textAnchor="end" fill="#8095ad" fontSize="10">{(maximum-t*(maximum-minimum)).toFixed(field==='accuracy'?2:3)}</text></g>)}{[1,maxEpoch].map((e,i)=><text key={i} x={x(e)} y="200" textAnchor="middle" fill="#8095ad" fontSize="10">{e}</text>)}{groups.map((g,index)=><g key={g.key}><polyline fill="none" stroke={colors[g.rows[0].phase]||'#cf98ef'} strokeWidth="2" opacity={Math.max(.4,1-index*.06)} points={g.rows.map(m=>x(m.epoch)+','+y(m[field] as number)).join(' ')}/>{g.rows.map(m=><circle key={m.epoch} cx={x(m.epoch)} cy={y(m[field] as number)} r="3" fill={colors[m.phase]||'#cf98ef'}><title>{(PHASE_NAMES[m.phase]||m.phase)+' · 第'+m.epoch+'轮 · '+field+' '+m[field]}</title></circle>)}</g>)}</svg><div className="chart-legend">{groups.map(g=><span key={g.key}><i style={{background:colors[g.rows[0].phase]||'#cf98ef'}}/>{PHASE_NAMES[g.rows[0].phase]||g.rows[0].phase}{g.rows[0].node_id?' · '+g.rows[0].node_id:''}</span>)}</div></>:<div className="empty-message">训练开始后，这里会显示实际指标。<small>预测分数、准确率和损失分别记录，不预设结果。</small></div>}
 </div>;
}
