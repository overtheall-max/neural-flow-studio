import {createContext,useContext,useEffect,useLayoutEffect,useState,useSyncExternalStore,type ReactNode} from 'react';
import {createThemeStore,THEMES,THEME_STORAGE_KEY,type ThemeBridge,type ThemeId,type ThemeState} from './themeStore';
import './theme.css';

interface ThemeContextValue extends ThemeState {iconUrl:string;setTheme:(theme:ThemeId)=>Promise<void>}
const ThemeContext=createContext<ThemeContextValue>({theme:'original',ready:true,pending:false,error:'',iconUrl:THEMES.original.icon,setTheme:async()=>{}});
export function ThemeProvider({children}:{children:ReactNode}){
 const [store]=useState(()=>{
  let storage:Storage|undefined;try{storage=window.localStorage;}catch{/* Private storage may be unavailable. */}
  const desktop=window.neuralDesktop;
  const bridge=desktop?.currentTheme&&desktop?.setTheme&&desktop?.onThemeChanged?desktop as ThemeBridge:undefined;
  return createThemeStore(storage,bridge);
 });
 const [assetOrigin,setAssetOrigin]=useState(window.location.origin);
 const state=useSyncExternalStore(store.subscribe,store.getSnapshot,store.getSnapshot);
 useEffect(()=>store.connect(),[store]);
 useEffect(()=>{const desktop=window.neuralDesktop;if(!desktop)return;let cancelled=false,announced=false;const remove=desktop.onBackendReady(({origin})=>{announced=true;setAssetOrigin(origin);});void desktop.currentBackend().then(({origin})=>{if(!cancelled&&!announced&&origin)setAssetOrigin(origin);}).catch(()=>{});return()=>{cancelled=true;remove();};},[]);
 useEffect(()=>{const handler=(event:StorageEvent)=>{if(event.key===THEME_STORAGE_KEY)store.receiveBrowserTheme(event.newValue);};window.addEventListener('storage',handler);return()=>window.removeEventListener('storage',handler);},[store]);
 useLayoutEffect(()=>{document.documentElement.dataset.theme=state.theme;document.title=THEMES[state.theme].name+' · Neural Flow Studio';},[state.theme]);
 return <ThemeContext.Provider value={{...state,iconUrl:new URL(THEMES[state.theme].icon,assetOrigin).href,setTheme:store.setTheme}}>{children}</ThemeContext.Provider>;
}
export const useTheme=()=>useContext(ThemeContext);
export function ThemeSettings(){
 const {theme,ready,pending,error,setTheme}=useTheme();
 return <section className="appearance-settings"><h4>外观</h4><label>应用主题<select aria-label="应用主题" value={theme} disabled={!ready||pending} onChange={event=>void setTheme(event.target.value as ThemeId)}>{Object.entries(THEMES).map(([id,value])=><option key={id} value={id}>{value.name}</option>)}</select></label><small className="muted">主题作用于整个应用。只改变画风与图标，不修改项目设置或正在进行的计算。</small>{error&&<p className="form-error" role="alert">{error}</p>}</section>;
}
