'use strict';
const fs = require('node:fs');
const path = require('node:path');
const { randomUUID } = require('node:crypto');
const { EventEmitter } = require('node:events');

const THEMES = Object.freeze({
  original: Object.freeze({ name: '神经网络工作台', menuLabel: '原版 · 神经网络工作台', background: '#101824', icon: 'original.png' }),
  nightlords: Object.freeze({ name: '午夜矩阵', menuLabel: '第 VIII 军团 · 午夜矩阵', background: '#080d19', icon: 'nightlords.png' }),
  thousandsons: Object.freeze({ name: '普洛斯佩罗秘仪', menuLabel: '第 XV 军团 · 普洛斯佩罗秘仪', background: '#0b1522', icon: 'thousandsons.png' }),
});
const DEFAULT_THEME = 'original';
function validTheme(value) { return typeof value === 'string' && Object.hasOwn(THEMES, value); }
function themeDetails(value) {
  if (!validTheme(value)) throw new TypeError('主题只能选择原版、午夜矩阵或普洛斯佩罗秘仪。');
  return THEMES[value];
}
function themeIconPath(directory, value) { return path.join(directory, 'assets', 'themes', themeDetails(value).icon); }

class ThemeManager extends EventEmitter {
  constructor({ userData, io = fs, log = () => {} }) {
    super();
    this.file = path.join(userData, 'theme.json');
    this.io = io;
    this.log = log;
    this.current = DEFAULT_THEME;
    try {
      if (io.statSync(this.file).size > 4096) throw new Error('主题配置过大');
      const data = JSON.parse(io.readFileSync(this.file, 'utf8'));
      if (!data || data.version !== 1 || !validTheme(data.theme)) throw new Error('主题配置无效');
      this.current = data.theme;
    } catch (error) {
      if (error.code !== 'ENOENT') log(`主题配置无法读取，使用原版：${error.message}`);
    }
  }
  set(value) {
    themeDetails(value); // Accept an identifier only, never a renderer-supplied path.
    if (value === this.current) return this.current;
    this.io.mkdirSync(path.dirname(this.file), { recursive: true });
    const temporary = `${this.file}.tmp-${randomUUID()}`;
    try {
      this.io.writeFileSync(temporary, JSON.stringify({ version: 1, theme: value }) + '\n', { encoding: 'utf8', mode: 0o600, flag: 'wx' });
      this.io.renameSync(temporary, this.file);
    } catch (error) {
      try { this.io.unlinkSync(temporary); } catch {}
      throw new Error(`主题未能保存，请检查应用配置目录：${error.message}`);
    }
    this.current = value;
    this.emit('changed', value);
    return value;
  }
}
module.exports = { ThemeManager, THEMES, DEFAULT_THEME, validTheme, themeDetails, themeIconPath };
