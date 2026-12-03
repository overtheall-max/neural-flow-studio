'use strict';
const { contextBridge, ipcRenderer } = require('electron');
let prepareClose = async () => ({ ok: true });
const statusListeners = new Set();
const backendListeners = new Set();
const cancelListeners = new Set();
const themeListeners = new Set();
const validTheme = value => ['original', 'nightlords', 'thousandsons'].includes(value);
ipcRenderer.on('studio:prepare-close', async (_event, token) => {
  try {
    const value = await prepareClose();
    ipcRenderer.send('studio:close-result', token, { ok: value?.ok === true, error: String(value?.error || '') });
  } catch (error) { ipcRenderer.send('studio:close-result', token, { ok: false, error: String(error?.message || error) }); }
});
ipcRenderer.on('studio:backend-ready', (_event, value) => { for (const fn of backendListeners) fn(value); });
ipcRenderer.on('studio:close-cancelled', () => { for (const fn of cancelListeners) fn(); });
ipcRenderer.on('studio:status', (_event, value) => { for (const fn of statusListeners) fn(value); });
ipcRenderer.on('studio:theme-changed', (_event, value) => { if (validTheme(value)) for (const fn of themeListeners) fn(value); });
contextBridge.exposeInMainWorld('neuralDesktop', {
  onPrepareClose(callback) {
    prepareClose = callback;
    return () => { if (prepareClose === callback) prepareClose = async () => ({ ok: true }); };
  },
  onStatus(callback) { statusListeners.add(callback); return () => statusListeners.delete(callback); },
  onBackendReady(callback) { backendListeners.add(callback); return () => backendListeners.delete(callback); },
  onCloseCancelled(callback) { cancelListeners.add(callback); return () => cancelListeners.delete(callback); },
  currentBackend: () => ipcRenderer.invoke('studio:current-backend'),
  retry: () => ipcRenderer.invoke('studio:retry'),
  openLogs: () => ipcRenderer.invoke('studio:open-logs'),
  openData: () => ipcRenderer.invoke('studio:open-data'),
  quit: () => ipcRenderer.invoke('studio:quit'),
  currentStatus: () => ipcRenderer.invoke('studio:current-status'),
  currentTheme: () => ipcRenderer.invoke('studio:current-theme'),
  async setTheme(theme) {
    if (!validTheme(theme)) throw new TypeError('未知主题。');
    return ipcRenderer.invoke('studio:set-theme', theme);
  },
  onThemeChanged(callback) {
    if (typeof callback !== 'function') throw new TypeError('主题监听需要回调函数。');
    themeListeners.add(callback);
    return () => themeListeners.delete(callback);
  },
});
