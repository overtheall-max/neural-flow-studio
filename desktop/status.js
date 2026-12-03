'use strict';
const themes = Object.freeze({ original: '神经网络工作台', nightlords: '午夜矩阵', thousandsons: '普洛斯佩罗秘仪' });
function updateTheme(theme) {
  if (!Object.hasOwn(themes, theme)) return;
  document.documentElement.dataset.theme = theme;
  document.title = themes[theme];
  document.querySelector('#theme-name').textContent = themes[theme];
  const icon = document.querySelector('#theme-icon');
  icon.onerror = () => { icon.onerror = null; icon.src = 'assets/icon.png'; };
  icon.src = `assets/themes/${theme}.png`;
}
function update(state) {
  document.querySelector('#title').textContent = state.title || '正在启动本机工作台';
  document.querySelector('#message').textContent = state.message || '';
  document.querySelector('#retry').hidden = !state.retry;
  document.querySelector('#progress').hidden = !!state.retry;
}
window.neuralDesktop.onStatus(update);
window.neuralDesktop.currentStatus().then(update);
window.neuralDesktop.onThemeChanged(updateTheme);
window.neuralDesktop.currentTheme().then(updateTheme).catch(() => updateTheme('original'));
document.querySelector('#retry').onclick = () => window.neuralDesktop.retry();
document.querySelector('#logs').onclick = () => window.neuralDesktop.openLogs();
document.querySelector('#quit').onclick = () => window.neuralDesktop.quit();
