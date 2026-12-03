'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const vm = require('node:vm');
const { EventEmitter } = require('node:events');
const { pathToFileURL } = require('node:url');
const { ThemeManager, THEMES, themeIconPath } = require('../theme-manager.cjs');
const desktop = path.resolve(__dirname, '..');
function temporary(t) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'NFS theme 中文 '));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  return root;
}

test('theme preference persists independently of project data and backend origins', t => {
  const root = temporary(t), studio = path.join(root, 'studio');
  fs.mkdirSync(studio);fs.writeFileSync(path.join(studio, 'project.json'), '{"unchanged":true}\n');
  const manager = new ThemeManager({ userData: root });
  assert.equal(manager.current, 'original');assert.equal(fs.existsSync(path.join(root, 'theme.json')), false);
  const changes = [];manager.on('changed', theme => changes.push(theme));
  assert.equal(manager.set('nightlords'), 'nightlords');assert.equal(manager.set('nightlords'), 'nightlords');
  assert.deepEqual(changes, ['nightlords']);
  const saved = JSON.parse(fs.readFileSync(path.join(root, 'theme.json'), 'utf8'));
  assert.deepEqual(saved, { version: 1, theme: 'nightlords' });
  assert.equal(new ThemeManager({ userData: root }).current, 'nightlords');
  manager.set('thousandsons');manager.set('original');
  assert.equal(new ThemeManager({ userData: root }).current, 'original');
  assert.equal(fs.readFileSync(path.join(studio, 'project.json'), 'utf8'), '{"unchanged":true}\n');
  assert.deepEqual(fs.readdirSync(root).sort(), ['studio', 'theme.json']);
});

test('only the three identifiers are accepted; paths and objects cannot select icon files', t => {
  const root = temporary(t), manager = new ThemeManager({ userData: root });
  manager.set('nightlords');const before = fs.readFileSync(manager.file, 'utf8');
  for (const value of ['../original', '/tmp/icon.png', 'https://example.com/icon.png', '__proto__', 'toString', '', null, {}, 1]) {
    assert.throws(() => manager.set(value), /主题/);
    assert.throws(() => themeIconPath(desktop, value), /主题/);
  }
  assert.equal(manager.current, 'nightlords');assert.equal(fs.readFileSync(manager.file, 'utf8'), before);
  for (const id of Object.keys(THEMES)) assert.equal(themeIconPath(desktop, id), path.join(desktop, 'assets', 'themes', `${id}.png`));
});

test('invalid native configuration falls back without changing the original file', t => {
  const root = temporary(t), file = path.join(root, 'theme.json');
  for (const contents of ['{invalid', '{"version":1,"theme":"../escape"}', '{"version":9,"theme":"nightlords"}', 'x'.repeat(4097)]) {
    fs.writeFileSync(file, contents);const warnings = [];
    assert.equal(new ThemeManager({ userData: root, log: text => warnings.push(text) }).current, 'original');
    assert.equal(warnings.length, 1);assert.equal(fs.readFileSync(file, 'utf8'), contents);
  }
});

test('failed persistence keeps the active theme and previous file, with no stale temporary file', t => {
  const root = temporary(t), manager = new ThemeManager({ userData: root });manager.set('nightlords');
  const original = fs.readFileSync(manager.file, 'utf8');
  const io = Object.create(fs);io.renameSync = () => { throw new Error('simulated read-only destination'); };
  const failing = new ThemeManager({ userData: root, io });let changed = false;failing.on('changed', () => { changed = true; });
  assert.throws(() => failing.set('thousandsons'), /主题未能保存/);
  assert.equal(failing.current, 'nightlords');assert.equal(changed, false);
  assert.equal(fs.readFileSync(manager.file, 'utf8'), original);assert.deepEqual(fs.readdirSync(root), ['theme.json']);
});

test('preload exposes identifier-only theme messages and removes subscriptions', async () => {
  const ipc = new EventEmitter(), calls = [];let bridge;
  ipc.invoke = async (...args) => { calls.push(args);return args[0] === 'studio:current-theme' ? 'original' : args[1]; };
  ipc.send = () => {};
  vm.runInNewContext(fs.readFileSync(path.join(desktop, 'preload.cjs'), 'utf8'), {
    require(name) { assert.equal(name, 'electron');return { ipcRenderer: ipc, contextBridge: { exposeInMainWorld(name, value) { assert.equal(name, 'neuralDesktop');bridge = value; } } }; },
  });
  assert.equal(await bridge.currentTheme(), 'original');assert.equal(await bridge.setTheme('nightlords'), 'nightlords');
  const values = [];const off = bridge.onThemeChanged(value => values.push(value));
  ipc.emit('studio:theme-changed', { privateSender: true }, 'thousandsons');
  ipc.emit('studio:theme-changed', {}, '../outside');off();ipc.emit('studio:theme-changed', {}, 'original');
  assert.deepEqual(values, ['thousandsons']);
  await assert.rejects(bridge.setTheme('/tmp/icon.png'), /未知主题/);
  assert.equal(calls.length, 2);
});

test('status page follows the native theme without changing service state or action controls', async () => {
  const nodes = Object.fromEntries(['theme-name', 'theme-icon', 'title', 'message', 'retry', 'progress', 'logs', 'quit'].map(id => [id, {}]));
  const document = { documentElement: { dataset: {} }, querySelector: selector => nodes[selector.slice(1)] };
  let themeChanged, statusChanged;
  vm.runInNewContext(fs.readFileSync(path.join(desktop, 'status.js'), 'utf8'), { document, window: { neuralDesktop: {
    onStatus(callback) { statusChanged = callback; }, currentStatus: async () => ({ title: '启动中', message: '载入真实服务', retry: false }),
    onThemeChanged(callback) { themeChanged = callback; }, currentTheme: async () => 'nightlords', retry() {}, openLogs() {}, quit() {},
  } } });
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(document.documentElement.dataset.theme, 'nightlords');assert.equal(nodes['theme-icon'].src, 'assets/themes/nightlords.png');
  assert.equal(document.title, '午夜矩阵');assert.equal(nodes.title.textContent, '启动中');
  themeChanged('thousandsons');assert.equal(document.title, '普洛斯佩罗秘仪');assert.equal(nodes.message.textContent, '载入真实服务');
  themeChanged('../icon');assert.equal(nodes['theme-icon'].src, 'assets/themes/thousandsons.png');
  statusChanged({ title: '服务异常', message: '需要重试', retry: true });
  assert.equal(nodes.retry.hidden, false);assert.equal(nodes.progress.hidden, true);assert.equal(document.title, '普洛斯佩罗秘仪');
  assert.equal(typeof nodes.retry.onclick, 'function');assert.equal(typeof nodes.logs.onclick, 'function');
});

async function mainHarness(root, portStart = 40100) {
  const handlers = new Map(), state = { menu: null, window: null, dock: [] };let nextPort = portStart;
  const app = new EventEmitter();let userData = path.join(root, 'user-data');
  Object.assign(app, { isPackaged: false, setName(name) { state.appName = name; },
    getPath(name) { return ({ appData: root, userData, logs: path.join(root, 'logs'), downloads: root })[name]; },
    setPath(name, value) { if (name === 'userData') userData = value; },setAppLogsPath() {},
    requestSingleInstanceLock: () => true,whenReady: () => Promise.resolve(),getVersion: () => 'test',quit() {},
    dock: { setIcon(icon) { state.dock.push(icon); } },
  });
  class Window extends EventEmitter {
    constructor(options) { super();state.window = this;this.options = options;this.webContents = new EventEmitter();this.webContents.mainFrame = { url: 'about:blank' };this.webContents.sent = [];
      this.webContents.send = (...args) => this.webContents.sent.push(args);this.webContents.setWindowOpenHandler = () => {}; }
    setTitle(value) { this.title = value; }setBackgroundColor(value) { this.background = value; }isDestroyed() { return false; }show() {}focus() {}isMinimized() { return false; }
    async loadFile(file) { this.webContents.mainFrame.url = pathToFileURL(file).href; }
    async loadURL(url) { this.webContents.mainFrame.url = url; }
  }
  class Backend extends EventEmitter {
    async start() { this.ready = { origin: `http://127.0.0.1:${nextPort++}`, version: 'test' };this.exited = false;return this.ready; }
    async stop() { this.exited = true; }
  }
  const io = Object.create(fs);io.existsSync = file => String(file).includes('assets/themes/') || String(file).endsWith('neural-studio-backend') || String(file).endsWith('frontend/dist/index.html') || fs.existsSync(file);
  const session = new EventEmitter();session.setPermissionRequestHandler = session.setPermissionCheckHandler = () => {};
  const electron = { app, BrowserWindow: Window,Menu: { buildFromTemplate: value => value,setApplicationMenu(value) { state.menu = value; } },
    dialog: { showMessageBox: async () => ({ response: 0 }) },ipcMain: { handle(name, callback) { handlers.set(name, callback); },on() {} },
    shell: { openPath: async () => '' },session: { defaultSession: session } };
  vm.runInNewContext(fs.readFileSync(path.join(desktop, 'main.cjs'), 'utf8'), {
    require(name) { if (name === 'electron') return electron;if (name === 'node:fs') return io;if (name === './backend-process.cjs') return { BackendProcess: Backend };if (name === './theme-manager.cjs') return require('../theme-manager.cjs');return require(name); },
    __dirname: desktop,process: { env: { NFS_USER_DATA_DIR: path.join(root, 'user-data') } },setTimeout,clearTimeout,console,AbortSignal,URL,
  });
  await new Promise(resolve => setImmediate(resolve));
  state.invoke = (channel, value, event) => handlers.get(channel)(event || { sender: state.window.webContents, senderFrame: state.window.webContents.mainFrame }, value);
  return state;
}

test('native menu, Dock, window and trusted IPC stay synchronized across service restart and app relaunch', async t => {
  const root = temporary(t), host = await mainHarness(root);
  assert.equal(host.appName, 'Neural Flow Studio');assert.equal(host.window.title, '神经网络工作台');
  assert.equal(await host.invoke('studio:current-theme'), 'original');
  const foreignFrame = { sender: host.window.webContents, senderFrame: { url: host.window.webContents.mainFrame.url } };
  await assert.rejects(host.invoke('studio:set-theme', 'nightlords', foreignFrame), /仅供本机工作台/);
  await assert.rejects(host.invoke('studio:set-theme', '../../path'), /主题/);
  assert.equal(await host.invoke('studio:set-theme', 'nightlords'), 'nightlords');
  assert.equal(host.window.title, '午夜矩阵');assert.equal(host.dock.at(-1), path.join(desktop, 'assets/themes/nightlords.png'));
  const themeMenu = () => host.menu.find(item => item.label === '显示').submenu.find(item => item.label === '主题').submenu;
  assert.equal(themeMenu().filter(item => item.checked).length, 1);assert.equal(themeMenu()[1].checked, true);
  assert.deepEqual(host.window.webContents.sent.at(-1), ['studio:theme-changed', 'nightlords']);
  const before = (await host.invoke('studio:current-backend')).origin;
  await host.invoke('studio:retry');assert.notEqual((await host.invoke('studio:current-backend')).origin, before);
  assert.equal(await host.invoke('studio:current-theme'), 'nightlords');
  await themeMenu()[2].click();assert.equal(host.window.title, '普洛斯佩罗秘仪');
  assert.equal(await host.invoke('studio:current-theme'), 'thousandsons');
  const relaunched = await mainHarness(root, 49700);
  assert.equal(await relaunched.invoke('studio:current-theme'), 'thousandsons');
  assert.equal(relaunched.window.title, '普洛斯佩罗秘仪');
  assert.equal(relaunched.dock.at(-1), path.join(desktop, 'assets/themes/thousandsons.png'));
});
