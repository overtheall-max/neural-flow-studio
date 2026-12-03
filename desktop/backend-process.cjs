'use strict';
const { spawn } = require('node:child_process');
const { EventEmitter } = require('node:events');
const { randomUUID } = require('node:crypto');

function parseReady(line, instance) {
  const value = JSON.parse(line);
  if (value.type !== 'ready' || value.instance_id !== instance || value.host !== '127.0.0.1'
      || !Number.isInteger(value.port) || value.port < 1 || value.port > 65535
      || typeof value.version !== 'string') throw new Error('后端就绪信息与本次启动不匹配。');
  return { ...value, origin: `http://127.0.0.1:${value.port}` };
}

function runtimeEnvironment(source = process.env) {
  const result = { ...source, PYTHONUNBUFFERED: '1', PYTHONNOUSERSITE: '1', PYTHONDONTWRITEBYTECODE: '1' };
  for (const key of Object.keys(result)) {
    if (/^(PYTHONPATH|PYTHONHOME|VIRTUAL_ENV|CONDA_|_CE_|DYLD_|LD_LIBRARY_PATH|ELECTRON_RUN_AS_NODE)/.test(key)) delete result[key];
  }
  result.PATH = process.platform === 'win32' ? source.PATH : '/usr/bin:/bin:/usr/sbin:/sbin';
  return result;
}

class BackendProcess extends EventEmitter {
  constructor({ executable, prefixArgs = [], home, frontend, log = () => {}, timeout = 60000, env }) {
    super();
    Object.assign(this, { executable, prefixArgs, home, frontend, log, timeout, env });
    this.instance = randomUUID();
    this.child = null;
    this.ready = null;
    this.stopping = false;
    this.exited = false;
  }
  start() {
    if (this.child) throw new Error('后端已启动。');
    return new Promise((resolve, reject) => {
      let buffer = '', settled = false;
      const fail = (error) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        reject(error);
      };
      const timer = setTimeout(() => fail(new Error('启动超过 60 秒，请重试或查看日志。')), this.timeout);
      const args = [...this.prefixArgs, '--serve', '--home', this.home, '--frontend', this.frontend, '--instance', this.instance];
      const child = this.child = spawn(this.executable, args, {
        shell: false, detached: process.platform !== 'win32', stdio: ['pipe', 'pipe', 'pipe'],
        cwd: this.home, env: this.env || runtimeEnvironment(), windowsHide: true,
      });
      this.log(`启动后端 pid=${child.pid || 'pending'} instance=${this.instance}`);
      child.stdin.on('error', error => this.log(`控制管道：${error.message}`));
      child.stderr.setEncoding('utf8');
      child.stderr.on('data', text => this.log(text.trimEnd()));
      child.stdout.setEncoding('utf8');
      child.stdout.on('data', chunk => {
        buffer += chunk;
        if (buffer.length > 65536) { fail(new Error('后端就绪信息过长。')); return; }
        let newline;
        while ((newline = buffer.indexOf('\n')) !== -1) {
          const line = buffer.slice(0, newline).trim(); buffer = buffer.slice(newline + 1);
          if (!line) continue;
          if (settled) { this.log(`后端输出：${line}`); continue; }
          try {
            this.ready = parseReady(line, this.instance);
            settled = true; clearTimeout(timer); resolve(this.ready);
          } catch (error) { fail(error); }
        }
      });
      child.once('error', error => { this.log(error.message); fail(new Error(`无法启动本地服务：${error.message}`)); });
      child.once('close', (code, signal) => {
        this.exited = true;
        this.log(`后端结束 code=${code} signal=${signal}`);
        fail(new Error(`本地服务在就绪前结束（${signal || code}）。`));
        this.emit('closed', { code, signal, expected: this.stopping });
      });
    });
  }
  groupAlive() {
    if (!this.child?.pid) return false;
    try { process.kill(process.platform === 'win32' ? this.child.pid : -this.child.pid, 0); return true; }
    catch (error) { if (error.code === 'ESRCH') return false; throw error; }
  }
  signal(signal) {
    if (!this.child?.pid) return;
    try { process.kill(process.platform === 'win32' ? this.child.pid : -this.child.pid, signal); }
    catch (error) { if (error.code !== 'ESRCH') this.log(`进程回收：${error.message}`); }
  }
  async waitForExit(ms) {
    const end = Date.now() + ms;
    while ((!this.exited || this.groupAlive()) && Date.now() < end) await new Promise(resolve => setTimeout(resolve, 50));
    return this.exited && !this.groupAlive();
  }
  async stop() {
    if (this.stopPromise) return this.stopPromise;
    this.stopping = true;
    this.stopPromise = (async () => {
      if (!this.child?.pid) return;
      if (!this.child.stdin.destroyed) this.child.stdin.end('shutdown\n');
      if (await this.waitForExit(30000)) return;
      this.log('正常关闭超时，回收本应用的进程组。'); this.signal('SIGTERM');
      if (await this.waitForExit(3000)) return;
      this.signal('SIGKILL');
      if (!await this.waitForExit(3000)) throw new Error('本地服务进程仍未退出，请查看日志。');
    })();
    return this.stopPromise;
  }
}
module.exports = { BackendProcess, parseReady, runtimeEnvironment };
