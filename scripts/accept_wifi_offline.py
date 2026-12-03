#!/usr/bin/env python3
"""Bounded, reversible Wi-Fi offline acceptance of the installed desktop app.

This intentionally changes only the power state of the already-on en0 interface.
The detached guard proves it can turn Wi-Fi on BEFORE the parent may turn it off.
It restores on parent exit or after 60 seconds, independent of the QA process.
"""
from __future__ import annotations
import argparse,datetime,json,os,signal,subprocess,sys,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'build/qa/offline-window'
REPORT=ROOT/'docs/技术方案/整App物理离线验收.json'
NETWORK='/usr/sbin/networksetup'
def now():return datetime.datetime.now().astimezone().isoformat()
def command(args,timeout=8):
    p=subprocess.run(args,text=True,capture_output=True,timeout=timeout)
    return {'args':args,'returncode':p.returncode,'stdout':p.stdout.strip(),'stderr':p.stderr.strip(),'time':now()}
def state():return command([NETWORK,'-getairportpower','en0'])
def enable():
    attempts=[]
    for _ in range(3):
        try:
            result=command([NETWORK,'-setairportpower','en0','on']);attempts.append(result)
            status=state();attempts.append(status)
            if result['returncode']==0 and status['stdout'].endswith(': On'):return attempts
        except Exception as exc:attempts.append({'error':str(exc),'time':now()})
        time.sleep(.5)
    raise RuntimeError('Wi-Fi restoration did not confirm On: '+json.dumps(attempts))
def write(path,data):
    temporary=path.with_suffix(path.suffix+f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    os.replace(temporary,path)
def process_table():
    p=subprocess.run(['/bin/ps','-axo','pid=,ppid=,lstart=,comm='],capture_output=True,text=True,check=True)
    rows={}
    for line in p.stdout.splitlines():
        parts=line.split(None,7)
        if len(parts)==8:
            rows[int(parts[0])]={'pid':int(parts[0]),'parent':int(parts[1]),'started':' '.join(parts[2:7]),'command':parts[7]}
    return rows
def survivors(owned):
    table=process_table()
    return [row for row in owned if row['pid'] in table and all(table[row['pid']][key]==row[key] for key in ('started','command'))]
def cleanup_processes(owned):
    sent=[]
    for sig in (signal.SIGTERM,signal.SIGKILL):
        for row in survivors(owned):
            try:os.kill(row['pid'],sig);sent.append({'pid':row['pid'],'signal':sig.name})
            except ProcessLookupError:pass
        time.sleep(.4)
    return {'sent':sent,'surviving':survivors(owned)}
def run_gui(timeout,owned_file):
    env={k:v for k,v in os.environ.items() if not (k.startswith(('PYTHON','CONDA','VIRTUAL_ENV','DYLD_','LD_LIBRARY_PATH')) or 'proxy' in k.lower())}
    env['PATH']='/usr/bin:/bin:/usr/sbin:/sbin'
    known={};deadline=time.monotonic()+timeout
    with (OUT/'gui-run.log').open('w') as log:
        child=subprocess.Popen(['/opt/homebrew/bin/node',str(ROOT/'scripts/accept_offline_window.cjs')],cwd='/private/tmp',env=env,stdout=log,stderr=log,start_new_session=True)
        try:
            while child.poll() is None:
                table=process_table();ids={child.pid,*known}
                for _ in range(8):
                    added={pid for pid,row in table.items() if row['parent'] in ids}-ids
                    if not added:break
                    ids.update(added)
                for pid in ids:
                    if pid in table:known[pid]=table[pid]
                write(owned_file,list(known.values()))
                if time.monotonic()>=deadline:raise subprocess.TimeoutExpired(child.args,timeout)
                time.sleep(.15)
            return child.wait()
        except BaseException:
            # Restore before spending any time terminating the GUI workload.
            enable()
            child.terminate()
            try:child.wait(timeout=3)
            except subprocess.TimeoutExpired:pass
            cleanup_processes(list(known.values()))
            child.wait(timeout=2)
            raise
def probe():
    # A complete TLS+HTTP exchange avoids treating a VPN's local TCP acceptance
    # as proof of internet access. Disable proxy environment injection.
    env={k:v for k,v in os.environ.items() if 'proxy' not in k.lower()}
    args=['/usr/bin/curl','--silent','--show-error','--noproxy','*','--connect-timeout','2','--max-time','4','--output','/dev/null','--write-out','%{http_code}',f'https://example.com/?nfs_offline={time.time_ns()}']
    p=subprocess.run(args,env=env,text=True,capture_output=True,timeout=6)
    return {'returncode':p.returncode,'http_status':p.stdout,'stderr':p.stderr.strip(),'time':now()}
def guard(parent,receipt,release):
    data={'pid':os.getpid(),'parent':parent,'started_at':now()}
    try:
        data['restore_preflight']=enable();data['ready']=True;write(receipt,data)
        deadline=time.monotonic()+60
        while time.monotonic()<deadline:
            if release.exists():data['released_after_parent_restore']=True;write(receipt,data);return
            try:os.kill(parent,0)
            except ProcessLookupError:break
            time.sleep(.2)
        data['restored_by_guard']=enable();data['restored_at']=now()
        owned=receipt.with_suffix('.owned.json')
        if owned.exists():data['gui_cleanup']=cleanup_processes(json.loads(owned.read_text()))
        write(receipt,data)
    except Exception as exc:data['error']=str(exc);write(receipt,data);raise
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--guard',type=int);parser.add_argument('--receipt',type=Path);parser.add_argument('--release',type=Path);parser.add_argument('--verify-timeout-cleanup',action='store_true');parser.add_argument('--allow-system-wifi-toggle',action='store_true',help='Run only after explicit permission for temporary whole-computer Wi-Fi changes');args=parser.parse_args()
    if args.guard:return guard(args.guard,args.receipt,args.release)
    if not args.allow_system_wifi_toggle:
        raise SystemExit('This manual acceptance changes whole-computer Wi-Fi. Obtain explicit permission and pass --allow-system-wifi-toggle. It is not part of normal build or test commands.')
    OUT.mkdir(parents=True,exist_ok=True)
    if args.verify_timeout_cleanup:
        owned_file=OUT/'timeout-probe.owned.json'
        try:run_gui(2,owned_file)
        except subprocess.TimeoutExpired:pass
        else:raise AssertionError('Expected a deliberately short timeout')
        remaining=survivors(json.loads(owned_file.read_text()))
        write(OUT/'timeout-cleanup.json',{'passed':not remaining,'wifi_was_not_disabled':True,'surviving':remaining,'time':now()})
        assert not remaining,remaining
        return
    receipt=OUT/f'restore-guard-{os.getpid()}.json';release=OUT/f'restore-release-{os.getpid()}.json'
    report={'started_at':now(),'interface':'en0','network_configuration_changed':False,'scope':'Temporary Wi-Fi power Off, installed App cold start/training, restore On','before':state()}
    assert report['before']['stdout'].endswith(': On'),'Refuse to change an interface that was not already On'
    report['online_probe']=probe();assert report['online_probe']['returncode']==0 and report['online_probe']['http_status']=='200','No confirmed online baseline'
    report['interfaces_before']=command(['/usr/sbin/scutil','--nwi'])
    with (OUT/'restore-guard.log').open('a') as log:
        watcher=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--guard',str(os.getpid()),'--receipt',str(receipt),'--release',str(release)],stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True,close_fds=True)
    report['guard_pid']=watcher.pid;write(REPORT,report)
    for _ in range(100):
        if receipt.exists():break
        time.sleep(.1)
    assert receipt.exists(),'Guard did not signal ready'
    guard_data=json.loads(receipt.read_text());assert guard_data.get('ready') and not guard_data.get('error'),guard_data
    report['restore_preflight']=guard_data
    try:
        report['wifi_off']=command([NETWORK,'-setairportpower','en0','off']);assert report['wifi_off']['returncode']==0,report['wifi_off']
        report['off_state_before_gui']=state();assert report['off_state_before_gui']['stdout'].endswith(': Off')
        report['offline_probe_before_gui']=probe();assert report['offline_probe_before_gui']['returncode']!=0,'External HTTPS remains available; stop test'
        report['gui_started_at']=now();write(REPORT,report)
        result=run_gui(38,receipt.with_suffix('.owned.json'))
        report['gui_returncode']=result;report['gui_completed_at']=now()
        report['off_state_after_gui']=state();report['offline_probe_after_gui']=probe()
        assert result==0,'GUI check failed; inspect gui-run.log'
        assert report['off_state_after_gui']['stdout'].endswith(': Off'),'Guard restored network before GUI completed'
        assert report['offline_probe_after_gui']['returncode']!=0,'External HTTPS available before test ended'
        report['status']='passed'
    except Exception as exc:report['status']='failed';report['error']=repr(exc);raise
    finally:
        report['restore_attempts']=enable();report['restored_at']=now()
        for _ in range(10):
            report['restored_online_probe']=probe()
            if report['restored_online_probe']['returncode']==0 and report['restored_online_probe']['http_status']=='200':break
            time.sleep(.5)
        report['network_restored']=report['restored_online_probe']['returncode']==0 and report['restored_online_probe']['http_status']=='200'
        if report['network_restored']:write(release,{'restored_at':now()})
        watcher.wait(timeout=65)
        report['guard_final']=json.loads(receipt.read_text());report['completed_at']=now();write(REPORT,report)
        assert report['network_restored'],'Wi-Fi On but internet reconnection not confirmed'
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
