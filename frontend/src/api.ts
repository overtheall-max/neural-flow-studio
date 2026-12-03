import type { Json, ValidationError } from './types';
let backendOrigin=window.location.origin;
window.neuralDesktop?.onBackendReady(({origin})=>{backendOrigin=origin;window.dispatchEvent(new Event('studio-backend-reconnected'));});
function apiURL(path:string){return path.startsWith('/api/')?new URL(path,backendOrigin).href:path;}
export class ApiError extends Error { status:number; detail:unknown;constructor(message:string,status:number,detail:unknown){super(message);this.status=status;this.detail=detail;} }
export function describe(value:unknown):string {
 if(typeof value==='string')return value;
 if(value && typeof value==='object'){
  const d=value as Json;
  if(Array.isArray(d.errors))return d.errors.map(e=>typeof e==='object'&&e ? String((e as Json).message ?? JSON.stringify(e)):String(e)).join('；');
  if(typeof d.message==='string')return d.message;
 }
 return JSON.stringify(value) || '未知错误';
}
export async function api<T>(path:string, options:RequestInit={}):Promise<T>{
 const headers=new Headers(options.headers);
 if(options.body && !(options.body instanceof FormData))headers.set('Content-Type','application/json');
 const response=await fetch(apiURL(path),{...options,headers});
 const text=await response.text();let data:unknown;
 try{data=text ? JSON.parse(text):null;}catch{data=text;}
 if(!response.ok){const detail=data&&typeof data==='object'&&'detail'in data?(data as Json).detail:data;throw new ApiError(describe(detail)||('请求失败 '+response.status),response.status,detail);}
 return data as T;
}
export const post=<T>(path:string,body:unknown)=>api<T>(path,{method:'POST',body:JSON.stringify(body)});
export function errorText(e:unknown){return e instanceof Error ? e.message:describe(e);}
export function errorsFrom(e:unknown):ValidationError[]{if(e instanceof ApiError&&e.detail&&typeof e.detail==='object'&&Array.isArray((e.detail as Json).errors))return (e.detail as Json).errors as ValidationError[];return [];}
export function download(name:string,body:string,mime='application/json'){const url=URL.createObjectURL(new Blob([body],{type:mime}));const a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
export function downloadUrl(path:string){const a=document.createElement('a');a.href=apiURL(path);a.click();}
export const brief=(value:unknown,limit=100)=>{const s=typeof value==='string'?value:JSON.stringify(value);return (s??'—').length>limit?(s??'').slice(0,limit)+'…':s??'—';};
export const formatMs=(value?:number)=>typeof value==='number'&&Number.isFinite(value)?value<1?value.toFixed(3):value.toFixed(1):'—';
export const projectPath=(id:string)=>'/api/projects/'+encodeURIComponent(id);
export const runPath=(pid:string,rid:string)=>projectPath(pid)+'/runs/'+encodeURIComponent(rid);
