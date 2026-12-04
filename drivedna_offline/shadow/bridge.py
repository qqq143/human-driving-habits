"""Nonblocking bounded IPC; a stuck worker is killed, never awaited by control."""
import json
import os
from pathlib import Path
import queue
import subprocess
import threading
import time
from drivedna_offline.simulation.common import ROOT, write_json
from .history import History
from .clock import seconds


def result_status(task, result, episode, now, sim_now, config):
    if result.get('episode_id') != episode or task['episode_id'] != episode:
        return 'old_episode'
    if now-task['submitted_wall'] > config['prediction_budget_seconds']:
        return 'timeout'
    if sim_now-task['cutoff_sim_time_s'] > config['stale_sim_seconds']:
        return 'stale_result'
    return result['status']


class Bridge:
    def __init__(self, folder, episode, contract_path, task, config, world_step, fault='none'):
        self.folder=Path(folder); self.config=config; self.episode=episode
        self.history=History(episode,task,world_step,config['sampling_tolerance_seconds'])
        self.stream=(self.folder/'shadow_events.jsonl').open('x',encoding='utf-8')
        self.pending={}; self.received=queue.Queue(maxsize=config['queue_capacity']+2)
        self.outgoing=queue.Queue(maxsize=config['queue_capacity']); self.threads=[]
        self.process=None; self.disabled=None; self.latest_sim=0.; self.all_tasks=0; self.poll_seconds=0.
        self.stderr=(self.folder/'worker.stderr.log').open('x',encoding='utf-8')
        try:
            env=dict(os.environ,PYTHONUTF8='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
            self.process=subprocess.Popen([str(ROOT/config['inference_python']),'-u','-m','drivedna_offline.shadow.worker',
                '--contract',str(contract_path),'--fault',fault],cwd=str(ROOT),env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                stderr=self.stderr,text=True,encoding='utf-8',bufsize=1)
            thread=threading.Thread(target=self._read,daemon=True); thread.start(); self.threads.append(thread)
            # This wait occurs before run_one creates a world/session or control loop.
            ready=self.received.get(timeout=config['startup_timeout_seconds'])
            self.write(dict(ready,kind='worker_startup'))
            if ready.get('status')!='ready': self.disabled=ready.get('status','model_load_failed')
            else:
                thread=threading.Thread(target=self._send,daemon=True); thread.start(); self.threads.append(thread)
        except Exception as exc:
            self.disabled='model_load_failed'; self.write({'kind':'worker_startup','status':self.disabled,'reason':str(exc)})

    def write(self, event):
        self.stream.write(json.dumps(event,ensure_ascii=False,allow_nan=False)+'\n'); self.stream.flush()

    def _read(self):
        try:
            for line in self.process.stdout:
                self.received.put_nowait(json.loads(line))
        except Exception:
            pass  # Main loop observes worker death/deadline; no control callback.

    def _send(self):
        while True:
            task=self.outgoing.get()
            if task is None: return
            try:
                self.process.stdin.write(json.dumps(task,allow_nan=False)+'\n'); self.process.stdin.flush()
            except (OSError,ValueError): return

    def poll(self):
        now=seconds()
        while True:
            try: result=self.received.get_nowait()
            except queue.Empty: break
            now=seconds()
            task=self.pending.pop(result.get('task_id'),None)
            if task is None:
                self.write({'kind':'discarded_result','status':'unknown_or_expired_task','task_id':result.get('task_id')}); continue
            status=result_status(task,result,self.episode,now,self.latest_sim,self.config)
            self.write(dict(result,kind='completion',status=status,returned_status=result['status'],
                            total_seconds=now-task['submitted_wall']))
        expired=[key for key,t in self.pending.items() if now-t['submitted_wall']>self.config['prediction_budget_seconds']]
        if expired:
            for key in list(self.pending):
                task=self.pending.pop(key)
                self.write({'kind':'completion','task_id':key,'episode_id':self.episode,'status':'timeout' if key in expired else 'worker_terminated',
                            'total_seconds':now-task['submitted_wall']})
            self.disabled='worker_timeout'
            if self.process and self.process.poll() is None: self.process.kill()
        if self.process and self.process.poll() is not None and not self.disabled:
            self.disabled='worker_exited'

    def observe(self, row):
        start=seconds(); self.latest_sim=row['simulation_time_s']; self.poll()
        for record in self.history.push(row,self.config):
            self.all_tasks+=1
            if record['status']=='ready':
                if self.disabled: record['status']=self.disabled
                elif len(self.pending)>=self.config['queue_capacity']: record['status']='queue_full_drop_newest'
                else:
                    record['submitted_wall']=seconds(); record['status']='submitted'
                    try:
                        self.outgoing.put_nowait(dict(record)); self.pending[record['task_id']]=dict(record)
                    except queue.Full: record['status']='queue_full_drop_newest'
            self.write(dict(record,kind='trigger'))
        self.poll_seconds+=seconds()-start

    def close(self):
        self.poll()
        for key,task in self.pending.items():
            self.write({'kind':'completion','task_id':key,'episode_id':self.episode,'status':'episode_ended',
                        'total_seconds':seconds()-task['submitted_wall']})
        self.pending.clear()
        if self.process:
            if self.process.poll() is None: self.process.terminate()
            try: self.process.wait(timeout=2)
            except subprocess.TimeoutExpired: self.process.kill(); self.process.wait(timeout=2)
        try: self.outgoing.put_nowait(None)
        except queue.Full: pass
        for thread in self.threads: thread.join(timeout=1)
        if self.process:
            self.process.stdin.close(); self.process.stdout.close()
        result={'worker_stopped':self.process is None or self.process.poll() is not None,
                'threads_stopped':all(not t.is_alive() for t in self.threads),'disabled_reason':self.disabled,
                'planned_triggers':self.all_tasks,'observer_wall_seconds':self.poll_seconds}
        self.write(dict(result,kind='cleanup')); self.stream.close(); self.stderr.close()
        write_json(self.folder/'shadow_cleanup.json',result)
        return result
