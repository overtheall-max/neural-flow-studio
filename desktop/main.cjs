'use strict';
const { app, BrowserWindow, Menu, dialog, ipcMain, shell, session } = require('electron');
const fs = require('node:fs');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { randomUUID } = require('node:crypto');
const { BackendProcess } = require('./backend-process.cjs');
const { ThemeManager, THEMES, themeDetails, themeIconPath } = require('./theme-manager.cjs');

const APP_NAME = 'Neural Flow Studio';
app.setName(APP_NAME);
app.setPath('userData', path.join(app.getPath('appData'), APP_NAME));
if (!app.isPackaged && process.env.NFS_USER_DATA_DIR) app.setPath('userData', path.resolve(process.env.NFS_USER_DATA_DIR));
app.setAppLogsPath();
const dataHome = path.join(app.getPath('userData'), 'studio');
const logsHome = app.getPath('logs');
fs.mkdirSync(dataHome, { recursive: true });
fs.mkdirSync(logsHome, { recursive: true });
const logFile = path.join(logsHome, 'desktop.log');
const statusPath = path.join(__dirname, 'status.html');
const statusURL = pathToFileURL(statusPath).href;
let window = null, backend = null, origin = null, documentOrigin = null;
let state = { title: '正在启动本机工作台', message: '正在准备计算环境与项目数据，请稍候…', retry: false };
let starting = null, quitting = false, quitRequested = false, frontendLoaded = false;
const closeRequests = new Map();
function log(text) { try { fs.appendFileSync(logFile, `${new Date().toISOString()} ${text}\n`); } catch {} }
const themeManager = new ThemeManager({ userData: app.getPath('userData'), log });
function currentThemeIcon() {
  const themed = themeIconPath(__dirname, themeManager.current);
  return fs.existsSync(themed) ? themed : path.join(__dirname, 'assets', 'icon.png');
}
function applyThemeAppearance() {
  const details = themeDetails(themeManager.current);
  if (window && !window.isDestroyed()) {
    window.setTitle(details.name);
    window.setBackgroundColor(details.background);
  }
  if (app.dock) {
    try { app.dock.setIcon(currentThemeIcon()); } catch (error) { log(`主题 Dock 图标未能应用：${error.message}`); }
  }
}
async function setTheme(value) { return themeManager.set(value); }
themeManager.on('changed', value => {
  applyThemeAppearance();
  buildMenu();
  if (window && !window.isDestroyed()) window.webContents.send('studio:theme-changed', value);
});
function allowedURL(url) {
  if (url === statusURL) return true;
  try { return !!origin && new URL(url).origin === origin; } catch { return false; }
}
function trusted(event) {
  if (!window || event.sender !== window.webContents || event.senderFrame !== window.webContents.mainFrame) return false;
  const url = event.senderFrame.url;
  if (url === statusURL) return true;
  try { return !!documentOrigin && new URL(url).origin === documentOrigin; } catch { return false; }
}
function installIPC(channel, action) {
  ipcMain.handle(channel, async (event, ...args) => {
    if (!trusted(event)) throw new Error('此操作仅供本机工作台使用。');
    return action(...args);
  });
}
function broadcastState(next) {
  state = next;
  if (window && !window.isDestroyed()) window.webContents.send('studio:status', state);
}
async function showStatus(next) {
  broadcastState(next);
  if (window && !window.isDestroyed()) {
    frontendLoaded = false; documentOrigin = null;
    await window.loadFile(statusPath);
  }
}
async function openLogs() { const error = await shell.openPath(logsHome); if (error) throw new Error(error); }
async function message(options) {
  return window && !window.isDestroyed() ? dialog.showMessageBox(window, options) : dialog.showMessageBox(options);
}
function paths() {
  if (app.isPackaged) return {
    executable: path.join(process.resourcesPath, 'backend-runtime', 'neural-studio-backend'),
    frontend: path.join(process.resourcesPath, 'frontend', 'dist'), prefixArgs: [],
  };
  return {
    executable: process.env.NFS_BACKEND_EXECUTABLE || path.join(__dirname, '..', 'build', 'backend', 'neural-studio-backend', 'neural-studio-backend'),
    frontend: process.env.NFS_FRONTEND_DIR || path.join(__dirname, '..', 'frontend', 'dist'),
    prefixArgs: process.env.NFS_BACKEND_ARGS ? JSON.parse(process.env.NFS_BACKEND_ARGS) : [],
  };
}
async function unexpectedExit(service, result) {
  if (service !== backend || quitting || quitRequested || result.expected) return;
  const detail = '本地计算服务已结束。已保存的数据仍在；未完成的运行会如实标记为中断。当前画布将保留，重启后可再次保存。';
  log(detail);
  if (!frontendLoaded) { await showStatus({ title: '本机服务启动失败', message: detail, retry: true }); return; }
  const choice = await message({ type: 'error', title: APP_NAME, message: '本地计算服务异常结束', detail,
    buttons: ['重新启动服务', '查看日志', '留在画布'], defaultId: 0, cancelId: 2 });
  if (choice.response === 0) await startBackend();
  else if (choice.response === 1) await openLogs();
}
async function startBackend() {
  if (starting || quitting) return starting;
  starting = (async () => {
    const preserveCanvas = frontendLoaded;
    try {
      if (backend) await backend.stop();
      if (!preserveCanvas) await showStatus({ title: '正在启动本机工作台', message: '正在载入本机计算环境与项目，请稍候…', retry: false });
      const config = paths();
      if (!fs.existsSync(config.executable)) throw new Error('应用缺少计算后端，请重新安装完整 App。');
      if (!fs.existsSync(path.join(config.frontend, 'index.html'))) throw new Error('应用缺少界面资源，请重新安装完整 App。');
      const service = backend = new BackendProcess({ ...config, home: dataHome, log });
      service.on('closed', result => { void unexpectedExit(service, result).catch(error => log(error.stack)); });
      const ready = await service.start();
      if (quitting || quitRequested) { await service.stop(); return; }
      origin = ready.origin;
      log(`就绪 ${origin}，后端版本 ${ready.version}`);
      if (preserveCanvas) {
        window.webContents.send('studio:backend-ready', { origin });
        await message({ type: 'info', message: '服务已重新启动', detail: '当前画布已保留，可以保存项目或重新提交运行。' });
      } else {
        documentOrigin = origin;
        await window.loadURL(origin);
        frontendLoaded = true;
      }
    } catch (error) {
      log(error.stack || String(error));
      if (backend) await backend.stop().catch(stopError => log(stopError.message));
      if (preserveCanvas) await message({ type: 'error', message: '服务重启失败', detail: `${error.message}\n当前画布仍保留，可从“文件”菜单再次重启服务。` });
      else await showStatus({ title: '无法启动本机工作台', message: error.message, retry: true });
    }
  })().finally(() => { starting = null; });
  return starting;
}
async function prepareClose() {
  if (!frontendLoaded || !window || window.isDestroyed()) return { ok: true };
  return new Promise(resolve => {
    const token = randomUUID();
    const timer = setTimeout(() => { closeRequests.delete(token); resolve({ ok: false, error: '界面没有及时确认保存，请稍后再退出。' }); }, 15000);
    closeRequests.set(token, result => { clearTimeout(timer); closeRequests.delete(token); resolve(result); });
    window.webContents.send('studio:prepare-close', token);
  });
}
async function requestQuit() {
  if (quitRequested || quitting) return;
  quitRequested = true;
  try {
    const saved = await prepareClose();
    if (!saved.ok) {
      await message({ type: 'warning', message: '退出已取消，项目尚未保存', detail: saved.error || '请先保存项目后再退出。', buttons: ['返回画布'] });
      return;
    }
    if (backend?.ready && !backend.exited) {
      let active;
      try {
        const response = await fetch(`${origin}/api/desktop/status`, { signal: AbortSignal.timeout(3000) });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        active = (await response.json()).active_runs;
      } catch (error) {
        log(`退出前运行检查：${error.message}`);
        const result = await message({ type: 'warning', message: '暂时无法确认运行状态', detail: '退出将关闭本应用的本地服务，正在计算的任务会停止。', buttons: ['返回工作台', '停止服务并退出'], defaultId: 0, cancelId: 0 });
        if (result.response !== 1) return;
      }
      if (active > 0) {
        const result = await message({ type: 'question', message: `还有 ${active} 个任务正在运行`, detail: '退出会取消这些任务。已保存的项目、结果和轨迹会保留。', buttons: ['继续计算', '取消任务并退出'], defaultId: 0, cancelId: 0 });
        if (result.response !== 1) return;
      }
    }
    quitting = true;
    await showStatus({ title: '正在退出工作台', message: '正在停止计算、保存运行状态并关闭本地服务，请稍候…', retry: false });
    if (backend) await backend.stop();
    log('桌面应用正常退出。');
    app.quit();
  } catch (error) {
    quitting = false;
    log(error.stack || String(error));
    await message({ type: 'error', message: '退出未完成', detail: error.message });
  } finally {
    quitRequested = false;
    if (!quitting && window && !window.isDestroyed()) window.webContents.send('studio:close-cancelled');
  }
}
function buildMenu() {
  Menu.setApplicationMenu(Menu.buildFromTemplate([
    { label: APP_NAME, submenu: [
      { label: `关于 ${APP_NAME}`, click: () => message({ type: 'info', message: APP_NAME, detail: `版本 ${app.getVersion()}\n本机神经网络工作台\n项目数据：${dataHome}` }) },
      { type: 'separator' }, { role: 'services' }, { type: 'separator' }, { role: 'hide' }, { role: 'hideOthers' }, { role: 'unhide' },
      { type: 'separator' }, { label: '退出 Neural Flow Studio', accelerator: 'CmdOrCtrl+Q', click: () => { void requestQuit(); } },
    ] },
    { label: '文件', submenu: [
      { label: '打开项目数据目录', click: () => shell.openPath(dataHome) },
      { label: '查看日志', click: () => openLogs() },
      { label: '重新启动本地服务', click: async () => {
        const choice = await message({ type: 'question', message: '重新启动本地服务？', detail: '当前画布会保留。正在计算的任务将被取消，已保存结果不受影响。', buttons: ['取消', '重启服务'], defaultId: 0, cancelId: 0 });
        if (choice.response === 1) await startBackend();
      } },
      { type: 'separator' }, { label: '关闭窗口', accelerator: 'CmdOrCtrl+W', click: () => { void requestQuit(); } },
    ] },
    { label: '编辑', submenu: [{ role: 'undo' }, { role: 'redo' }, { type: 'separator' }, { role: 'cut' }, { role: 'copy' }, { role: 'paste' }, { role: 'selectAll' }] },
    { label: '显示', submenu: [
      { label: '主题', submenu: Object.entries(THEMES).map(([id, theme]) => ({
        label: theme.menuLabel, type: 'radio', checked: themeManager.current === id,
        click: async () => {
          try { await setTheme(id); }
          catch (error) { buildMenu(); await message({ type: 'error', message: '主题切换未完成', detail: error.message }); }
        },
      })) },
      { type: 'separator' }, { role: 'resetZoom' }, { role: 'zoomIn' }, { role: 'zoomOut' }, { type: 'separator' }, { role: 'togglefullscreen' },
    ] },
    { label: '窗口', submenu: [{ role: 'minimize' }, { role: 'zoom' }, { role: 'front' }] },
  ]));
}
function createWindow() {
  window = new BrowserWindow({ width: 1440, height: 960, minWidth: 960, minHeight: 680, show: false,
    title: themeDetails(themeManager.current).name, backgroundColor: themeDetails(themeManager.current).background, icon: currentThemeIcon(),
    webPreferences: { preload: path.join(__dirname, 'preload.cjs'), contextIsolation: true, sandbox: true,
      nodeIntegration: false, webSecurity: true, spellcheck: false },
  });
  window.once('ready-to-show', () => window.show());
  window.on('page-title-updated', event => { event.preventDefault(); });
  window.on('close', event => { if (!quitting) { event.preventDefault(); void requestQuit(); } });
  window.webContents.setWindowOpenHandler(() => ({ action: 'deny' }));
  window.webContents.on('will-navigate', (event, url) => { if (!allowedURL(url)) event.preventDefault(); });
  window.webContents.on('will-redirect', (event, url) => { if (!allowedURL(url)) event.preventDefault(); });
  window.webContents.on('will-attach-webview', event => event.preventDefault());
  window.webContents.on('render-process-gone', (_event, details) => {
    log(`界面进程结束：${details.reason}`);
    frontendLoaded = false;
    void showStatus({ title: '界面异常结束', message: '已保存的项目仍然保留。请重新启动服务。', retry: true });
  });
  window.webContents.on('did-fail-load', (_event, code, description, url, isMainFrame) => {
    if (code !== -3 && isMainFrame && url !== statusURL) log(`界面加载失败 ${code} ${description}`);
  });
  session.defaultSession.setPermissionRequestHandler((_webContents, _permission, callback) => callback(false));
  session.defaultSession.setPermissionCheckHandler(() => false);
  session.defaultSession.on('will-download', (event, item, contents) => {
    const url = item.getURL();
    let allowed = false;
    try { allowed = new URL(url.startsWith('blob:') ? url.slice(5) : url).origin === origin || new URL(url.startsWith('blob:') ? url.slice(5) : url).origin === documentOrigin; } catch {}
    if (contents !== window?.webContents || !allowed) { event.preventDefault(); return; }
    item.setSaveDialogOptions({ title: '保存导出文件', defaultPath: path.join(app.getPath('downloads'), path.basename(item.getFilename())), buttonLabel: '保存', properties: ['createDirectory', 'showOverwriteConfirmation'] });
    item.once('done', (_event, status) => {
      log(`导出 ${path.basename(item.getFilename())}：${status}`);
      if (status === 'interrupted') void message({ type: 'error', message: '导出未完成', detail: '请检查目标目录的写入权限和磁盘空间，然后重试。' });
    });
  });
  applyThemeAppearance();
  void startBackend();
}
ipcMain.on('studio:close-result', (event, token, result) => {
  if (trusted(event) && typeof token === 'string' && result && typeof result.ok === 'boolean') closeRequests.get(token)?.({ ok: result.ok, error: String(result.error || '').slice(0,2000) });
});
installIPC('studio:retry', startBackend);
installIPC('studio:open-logs', openLogs);
installIPC('studio:open-data', () => shell.openPath(dataHome));
installIPC('studio:quit', requestQuit);
installIPC('studio:current-status', () => state);
installIPC('studio:current-backend', () => ({ origin }));
installIPC('studio:current-theme', () => themeManager.current);
installIPC('studio:set-theme', setTheme);
if (!app.requestSingleInstanceLock()) app.quit();
else {
  app.on('second-instance', () => { if (window) { if (window.isMinimized()) window.restore(); window.show(); window.focus(); } });
  app.on('before-quit', event => { if (!quitting) { event.preventDefault(); void requestQuit(); } });
  app.on('activate', () => { if (window && !window.isDestroyed()) { window.show(); window.focus(); } });
  app.whenReady().then(() => { buildMenu(); createWindow(); }).catch(error => { log(error.stack); quitting = true; app.quit(); });
}
