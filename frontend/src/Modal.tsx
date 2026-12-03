import {useLayoutEffect,useRef,type ReactNode} from 'react';
export function Modal({title,onClose,children,busy=false,wide=false}:{title:string;onClose:()=>void;children:ReactNode;busy?:boolean;wide?:boolean}){
 const dialog=useRef<HTMLDialogElement>(null);
 useLayoutEffect(()=>{const element=dialog.current;if(!element)return;element.showModal();return()=>{element.close();};},[]);
 // Native modal dialogs make the background inert and manage focus, including
 // stacked dialogs. Stop bubbling shortcuts before they reach the canvas.
 return <dialog ref={dialog} className="modal-overlay" aria-modal="true" aria-label={title} style={{margin:0,width:'100%',height:'100%',maxWidth:'none',maxHeight:'none',border:0,color:'inherit'}} onCancel={e=>{e.preventDefault();if(!busy)onClose();}} onKeyDown={e=>e.stopPropagation()} onKeyUp={e=>e.stopPropagation()} onMouseDown={e=>{if(e.target===e.currentTarget&&!busy)onClose();}}><section className={'modal '+(wide?'wide':'')}><header><h2>{title}</h2><button className="icon-button" disabled={busy} onClick={onClose} aria-label="关闭对话框">×</button></header>{children}</section></dialog>;
}
