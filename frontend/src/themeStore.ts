export const THEMES = {
 original:{name:'神经网络工作台',icon:'/themes/original.png'},
 nightlords:{name:'午夜矩阵',icon:'/themes/nightlords.png'},
 thousandsons:{name:'普洛斯佩罗秘仪',icon:'/themes/thousandsons.png'},
} as const;
export type ThemeId=keyof typeof THEMES;
export const THEME_STORAGE_KEY='nfs.appearance.theme.v1';
export const isTheme=(value:unknown):value is ThemeId=>typeof value==='string'&&Object.hasOwn(THEMES,value);
export interface ThemeBridge {
 currentTheme():Promise<ThemeId>;
 setTheme(theme:ThemeId):Promise<ThemeId>;
 onThemeChanged(callback:(theme:ThemeId)=>void):()=>void;
}
interface Storage {getItem(key:string):string|null;setItem(key:string,value:string):void}
export interface ThemeState {theme:ThemeId;ready:boolean;pending:boolean;error:string}
/** Appearance has no project or backend dependency. Native preferences are the
 * authority; local storage is only the browser preference and a read fallback. */
export function createThemeStore(storage?:Storage,native?:ThemeBridge){
 const readLocal=():ThemeId=>{try{const saved=storage?.getItem(THEME_STORAGE_KEY);return isTheme(saved)?saved:'original';}catch{return 'original';}};
 let state:ThemeState={theme:native?'original':readLocal(),ready:!native,pending:false,error:''};
 const listeners=new Set<()=>void>();let eventVersion=0;let generation=0;let unsubscribe:(()=>void)|undefined;
 const publish=(patch:Partial<ThemeState>)=>{state={...state,...patch};for(const listener of listeners)listener();};
 const remember=(theme:ThemeId)=>{try{storage?.setItem(THEME_STORAGE_KEY,theme);}catch{/* Appearance still works when browser storage is disabled. */}};
 const accept=(theme:unknown)=>{if(!isTheme(theme))return;remember(theme);publish({theme,ready:true,error:''});};
 return {
  getSnapshot:()=>state,
  subscribe:(listener:()=>void)=>{listeners.add(listener);return()=>{listeners.delete(listener);};},
  connect:()=>{
   const current=++generation;
   if(!native)return()=>{generation++;};
   const version=eventVersion;
   unsubscribe=native.onThemeChanged(theme=>{if(current!==generation||!isTheme(theme))return;eventVersion++;accept(theme);});
   void native.currentTheme().then(theme=>{if(current===generation&&eventVersion===version)accept(theme);}).catch(()=>{if(current===generation&&eventVersion===version)publish({theme:readLocal(),ready:true,error:'暂时无法读取桌面外观设置，当前使用本地备援。'});});
   return()=>{if(current===generation){generation++;unsubscribe?.();unsubscribe=undefined;}};
  },
  setTheme:async(theme:ThemeId)=>{
   if(!isTheme(theme)||state.pending)return;
   if(!native){remember(theme);publish({theme,ready:true,error:''});return;}
   const current=generation,version=eventVersion;publish({pending:true,error:''});
   try{const saved=await native.setTheme(theme);if(current===generation&&version===eventVersion){if(!isTheme(saved))throw new Error('无效主题');accept(saved);}}
   catch{if(current===generation)publish({error:'外观设置未保存，请重试；当前主题保持不变。'});}
   finally{if(current===generation)publish({pending:false});}
  },
  receiveBrowserTheme:(value:unknown)=>{if(!native&&isTheme(value))publish({theme:value,ready:true,error:''});},
 };
}
