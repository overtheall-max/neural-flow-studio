'use strict';
// Independent read-only production review; writes only this directory's evidence.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const root = path.resolve(__dirname, '../..');
const postcss = require(require.resolve('postcss', { paths: [path.join(root, 'frontend')] }));
const baseline = JSON.parse(fs.readFileSync(path.join(__dirname, 'review-baseline.json'), 'utf8'));
const read = name => fs.readFileSync(path.join(root, name), 'utf8');
const original = name => baseline.files[name].source;
const digest = source => crypto.createHash('sha256').update(source).digest('hex');
const results = [];
function check(name, callback) {
  try { const evidence = callback(); results.push({name, pass:true, evidence}); console.log('PASS', name); }
  catch (error) { results.push({name, pass:false, error:error.message}); console.error('FAIL', name, error.message); }
}
function same(name) { assert.equal(read(name), original(name), name + ' changed outside appearance scope'); }
const css = postcss.parse(read('frontend/src/theme.css'));
check('Existing styles and responsive geometry remain byte-identical', () => {
  const names = ['frontend/src/style.css', 'frontend/src/game-workspace.css', 'frontend/src/ClassificationResults.css'];
  names.forEach(same); return names;
});
check('Theme rules cannot match original and only paint existing elements', () => {
  const paint = new Set(['color','background','background-color','background-image','border-color','outline-color','box-shadow','text-shadow','fill','stroke','accent-color','caret-color','color-scheme','stop-color','text-decoration-color','scrollbar-color']);
  const variable = /^(--theme-[a-z-]+|--bg|--panel|--panel-raised|--line|--muted|--text|--accent|--accent-bg|--title)$/;
  let rules=0, declarations=0;
  css.walkRules(rule => {
    rules++;
    for (const selector of rule.selectors) assert.ok(selector.startsWith(':root[data-theme="nightlords"]') || selector.startsWith(':root[data-theme="thousandsons"]') || selector.startsWith('html[data-theme]:not([data-theme="original"])'), selector);
    rule.walkDecls(declaration => {
      declarations++;
      const prop = declaration.prop;
      if (prop.startsWith('--')) { assert.match(prop, variable); return; }
      if (rule.selector.endsWith('.brand-mark>img')) {
        assert.ok(paint.has(prop) || ['width','height','object-fit','border-radius'].includes(prop));
        if (['width','height'].includes(prop)) assert.equal(declaration.value,'100%');
        if (prop==='object-fit') assert.equal(declaration.value,'contain');
        if (prop==='border-radius') assert.equal(declaration.value,'inherit');
        return;
      }
      assert.ok(paint.has(prop), `${rule.selector}: ${prop} changes existing geometry or data effects`);
    });
  });
  assert.ok(rules>50); return {rules,declarations,exception:'Only new image fills existing brand box; no geometry changes to existing elements'};
});
check('Canvas grid sizing is inherited; data pixels have no theme effects', () => {
  let canvas=0;
  css.walkRules(rule => {
    if (rule.selector.endsWith('.game-body>.canvas')) {
      canvas++; assert.deepEqual(rule.nodes.filter(n=>n.type==='decl').map(n=>n.prop).sort(),['background-color','background-image']);
    }
    assert.ok(!/\.pixel-grid|\.flow-individual/.test(rule.selector), 'Actual pixel/glyph elements must not be theme targets');
    if (/\ssvg\s/.test(rule.selector)) assert.ok(/\.(hero-diagram|tile-gauge)\ssvg\s/.test(rule.selector), 'SVG paint override needs an explicit decorative component scope');
  });
  assert.equal(canvas,1); return {canvasRules:canvas,originalGridSize:'160px 160px',pixelEffects:'none added'};
});
check('Flow geometry, pixel expressions, chart phase palette and timeline unchanged', () => {
  const names=['frontend/src/FlowComponents.tsx','frontend/src/Charts.tsx','frontend/src/flowTimeline.ts']; names.forEach(same); return names;
});
check('Workspace graph, dirty, save, training, recovery and API code unchanged', () => {
  const names=['frontend/src/Workspace.tsx','frontend/src/api.ts','frontend/src/types.ts','frontend/src/ClassificationResults.tsx','frontend/src/TracePanel.tsx','frontend/src/DatasetDialog.tsx','frontend/src/CustomModuleDialog.tsx','frontend/src/Modal.tsx']; names.forEach(same); return names;
});
check('All baseline backend modules and sidecar launcher unchanged', () => {
  const names=Object.keys(baseline.files).filter(name=>name.startsWith('backend/') && name!=='backend/neural_studio/__init__.py').concat(['desktop/backend-process.cjs']); names.forEach(same);
  const versionName='backend/neural_studio/__init__.py';
  assert.equal(read(versionName).replace('__version__ = "0.3.3"','__version__ = "0.3.2"'), original(versionName));
  return {unchanged:names,exception:'Release metadata only: __version__ 0.3.2 → 0.3.3'};
});
check('App business logic preserved with stable project-only Workspace key', () => {
  const name='frontend/src/App.tsx'; let source=read(name);
  assert.match(source, /<Workspace key=\{project\.id\}/);
  const before=original(name).split('\n').find(line=>line.startsWith(' return <div className="home-shell">'));
  const after=source.split('\n').find(line=>line.startsWith(' return <div className="home-shell">'));
  assert.ok(after.includes("theme==='original'?<span className=\"brand-mark\"><i/><i/><i/></span>"));
  assert.ok(after.includes('width="36" height="38"'));
  source=source.replace("import {useTheme} from './ThemeProvider';\n",'').replace("import {THEMES} from './themeStore';\n",'').replace(' const {theme,iconUrl}=useTheme();\n','').replace(after,before);
  assert.equal(source,original(name)); return {workspaceKey:'project.id',allowedChanges:'Theme hook, header label/icon only'};
});
check('Existing training settings callbacks untouched; theme settings appended independently', () => {
  const name='frontend/src/Inspector.tsx'; const source=read(name).replace("import {ThemeSettings} from './ThemeProvider';\n",'').replace('<ThemeSettings/>','');
  assert.equal(source,original(name));
  const provider=read('frontend/src/ThemeProvider.tsx'),store=read('frontend/src/themeStore.ts');
  for (const text of [provider,store]) assert.doesNotMatch(text,/\b(fetch|api|post|projectPath|runPath|setDirty|resetTrace|onMetadata|onChange|restartBackend)\s*\(/);
  assert.match(provider,/value=\{theme\} disabled=\{!ready\|\|pending\}/); return {projectSettings:'No theme field or settings patch callback',activeTraining:'Appearance selection is independent from locked training fields'};
});
check('Root only adds persistent ThemeProvider without conditional remount', () => {
  const name='frontend/src/main.tsx'; const source=read(name).replace("import {ThemeProvider} from './ThemeProvider';\n",'').replace('<ThemeProvider><App/></ThemeProvider>','<App/>');
  assert.equal(source,original(name)); return {mount:'One stable ThemeProvider around App'};
});
check('Desktop identity, data home and lifecycle unchanged outside appearance hooks', () => {
  const name='desktop/main.cjs'; let source=read(name);
  source=source.replace("const { ThemeManager, THEMES, themeDetails, themeIconPath } = require('./theme-manager.cjs');\n",'');
  source=source.replace(/const themeManager = new ThemeManager\([\s\S]*?(?=function allowedURL\()/,'');
  const oldMenu=original(name).split('\n').find(line=>line.startsWith("    { label: '显示', submenu:"));
  source=source.replace(/    \{ label: '显示', submenu: \[[\s\S]*?\n    \] \},/,oldMenu);
  source=source.replace("    title: themeDetails(themeManager.current).name, backgroundColor: themeDetails(themeManager.current).background, icon: currentThemeIcon(),","    title: APP_NAME, backgroundColor: '#101824', icon: path.join(__dirname, 'assets', 'icon.png'),");
  source=source.replace("  window.on('page-title-updated', event => { event.preventDefault(); });\n",'').replace('  applyThemeAppearance();\n','');
  source=source.replace("installIPC('studio:current-theme', () => themeManager.current);\n",'').replace("installIPC('studio:set-theme', setTheme);\n",'');
  assert.equal(source,original(name));
  assert.match(read(name),/const APP_NAME = 'Neural Flow Studio'/);
  const manager=read('desktop/theme-manager.cjs'); assert.match(manager,/this\.file = path\.join\(userData, 'theme\.json'\)/); assert.doesNotMatch(manager,/BackendProcess|studio-home|setPath|app\.setName|child_process/);
  return {appIdentity:'Neural Flow Studio',themeFile:'Existing userData/theme.json',lifecycle:'Backend start/stop, shutdown/save and IPC origin checks unchanged'};
});
check('Packaged identity and runtime resources remain unchanged', () => {
  const before=JSON.parse(original('desktop/package.json')),after=JSON.parse(read('desktop/package.json'));
  const additions=after.build.files.filter(file=>!before.build.files.includes(file)).sort(); assert.deepEqual(additions,['assets/themes/*.png','theme-manager.cjs']);
  assert.equal(after.version,'0.3.3'); after.version=before.version;
  after.build.files=after.build.files.filter(file=>!additions.includes(file)); assert.deepEqual(after,before); return {appId:after.build.appId,extraResources:after.build.extraResources,addedFiles:additions,versionChange:'0.3.2 → 0.3.3'};
});
check('Preload existing operations unchanged; theme IPC uses fixed identifiers', () => {
  const name='desktop/preload.cjs'; let source=read(name);
  source=source.replace("const themeListeners = new Set();\nconst validTheme = value => ['original', 'nightlords', 'thousandsons'].includes(value);\n",'');
  source=source.replace("ipcRenderer.on('studio:theme-changed', (_event, value) => { if (validTheme(value)) for (const fn of themeListeners) fn(value); });\n",'');
  source=source.replace(/  currentTheme: \(\) => ipcRenderer\.invoke\('studio:current-theme'\),[\s\S]*?(?=\n\}\);)/,'');
  source=source.replace("  currentStatus: () => ipcRenderer.invoke('studio:current-status'),\n\n", "  currentStatus: () => ipcRenderer.invoke('studio:current-status'),\n");
  assert.equal(source,original(name));
  assert.match(read(name),/if \(!validTheme\(theme\)\) throw new TypeError/);
  return {channels:['studio:current-theme','studio:set-theme','studio:theme-changed'],existingOperations:'Byte-identical after removal of strictly added theme methods/listener'};
});
check('Default theme and enum agree between renderer/native, unknown IDs rejected', () => {
  const {ThemeManager,THEMES,DEFAULT_THEME,themeIconPath}=require(path.join(root,'desktop/theme-manager.cjs'));
  assert.equal(DEFAULT_THEME,'original'); assert.deepEqual(Object.keys(THEMES),['original','nightlords','thousandsons']);
  const fakeIO={statSync(){throw Object.assign(new Error('absent'),{code:'ENOENT'});}};
  const manager=new ThemeManager({userData:'/unused-review-only',io:fakeIO}); assert.equal(manager.current,'original');
  assert.throws(()=>manager.set('../studio'),TypeError); assert.throws(()=>themeIconPath('/unused-review-only','invalid'),TypeError);
  const renderer=read('frontend/src/themeStore.ts'); for(const id of Object.keys(THEMES))assert.ok(renderer.includes(id+':'));
  assert.match(renderer,/THEME_STORAGE_KEY='nfs\.appearance\.theme\.v1'/); assert.match(renderer,/theme:native\?'original':readLocal\(\)/);
  return {default:DEFAULT_THEME,ids:Object.keys(THEMES),writes:'No writes: absent-file fake IO plus invalid ID rejection'};
});
const reviewNames=Object.keys(baseline.files).concat(['frontend/src/theme.css','frontend/src/themeStore.ts','frontend/src/ThemeProvider.tsx','desktop/theme-manager.cjs']);
const hashes=Object.fromEntries(reviewNames.map(name=>[name,digest(read(name))]));
const result={checked_at:new Date().toISOString(),scope:'Independent static/Node review only; no browser, App process, network or user-data interaction',baseline_at:baseline.captured_at,passed:results.filter(r=>r.pass).length,total:results.length,results,hashes};
fs.writeFileSync(path.join(__dirname,'static-review-results.json'),JSON.stringify(result,null,2)+'\n');
console.log(`${result.passed}/${result.total} static review groups passed`);
if(result.passed!==result.total)process.exitCode=1;
