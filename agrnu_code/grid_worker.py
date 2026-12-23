"""grid_worker.py (v7.1, 19 Dec 2026): one worker process of the parallel CPU grid.

The grid (step 5b) starts it with its own CPUs and torch threads. It loads every task's data once, then reads one job per
line on stdin and answers one line on stdout (JSON after '@@'):
  {"kind": "run", "cfg": {...}}                 train one run with train.run_one; an error writes the run's FAILED file
  {"kind": "time", "cfgs": [...], "n": k}      seconds per training step of each config (timing only, nothing is saved)
  {"kind": "config", "cpus": [...], "threads": n}
  {"kind": "quit"}
Jobs are read in the main thread, and only between jobs: on Windows a thread blocked reading a pipe makes every DLL that
loads meanwhile hang in its start-up (torch loads dozens), so v7.0, which read in a background thread, hung in `import torch`.
A watchdog thread waits on the grid's process instead and ends the worker the moment the grid ends; a run it was training
then has no DONE file and is redone at the next start. Everything else it prints goes to its own log file, with each start-up
stage, and with a traceback of every thread if the start-up is still going after 5 minutes."""
import argparse, faulthandler, json, os, sys, threading, time, traceback

ap = argparse.ArgumentParser()
for a in ('--root', '--data', '--code-hash', '--tasks', '--log'): ap.add_argument(a)
ap.add_argument('--cpus', default='')
ap.add_argument('--threads', type=int, default=1)
ap.add_argument('--k', type=int, default=0)
ap.add_argument('--parent', type=int, default=0)
ap.add_argument('--smoke', action='store_true')
ap.add_argument('--low-priority', action='store_true')
A = ap.parse_args()
_pipe = sys.stdout                                              # answers to the grid, and nothing else
_log = open(A.log, 'a', encoding='utf-8', buffering=1) if A.log else sys.stderr
sys.stdout = sys.stderr = _log
faulthandler.enable(_log); faulthandler.dump_traceback_later(300, repeat=True, file=_log)


def say(*a):
    print(time.strftime('%Y-%m-%d %H:%M:%S'), f'worker {A.k}:', *a, flush=True)


def answer(**d):
    _pipe.write('@@' + json.dumps(d) + '\n'); _pipe.flush()


def pin(cpus, low=False):
    """keep this process on the given logical CPUs (and below-normal priority); returns True if it worked"""
    try:
        try:
            import psutil
            p = psutil.Process(); p.cpu_affinity(list(cpus))
            if low: p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == 'nt' else 5)
            return True
        except ImportError:
            pass
        if os.name == 'nt':
            import ctypes; k = ctypes.windll.kernel32
            k.GetCurrentProcess.restype = ctypes.c_void_p
            k.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]; k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            h = k.GetCurrentProcess()
            if not k.SetProcessAffinityMask(h, sum(1 << c for c in cpus)): raise OSError(f'SetProcessAffinityMask error {k.GetLastError()}')
            if low: k.SetPriorityClass(h, 0x00004000)
        else:
            os.sched_setaffinity(0, list(cpus))
            if low: os.nice(5)
        return True
    except Exception as e:
        print('could not pin to', cpus, ':', e, flush=True); return False


def rss_bytes():
    try:
        import psutil; return psutil.Process().memory_info().rss
    except ImportError:
        try:
            for line in open('/proc/self/status'):
                if line.startswith('VmRSS:'): return int(line.split()[1]) * 1024
        except OSError:
            pass
    return None


def watch_parent(pid):
    """end this worker as soon as the grid process ends (a process handle, not a pipe, so DLL loads are not held up)"""
    if not pid: return
    if os.name == 'nt':
        import ctypes; k = ctypes.windll.kernel32
        k.OpenProcess.restype = ctypes.c_void_p; k.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        k.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        h = k.OpenProcess(0x00100000, False, pid)                     # SYNCHRONIZE
        if not h: say('cannot watch the grid process', pid, 'error', k.GetLastError()); return
        def wait(): k.WaitForSingleObject(h, 0xFFFFFFFF); os._exit(0)
    else:
        def wait():
            while os.getppid() == pid: time.sleep(2)
            os._exit(0)
    threading.Thread(target=wait, daemon=True).start()


say('start, pid', os.getpid(), 'grid pid', A.parent)
watch_parent(A.parent)
cpus = [int(c) for c in A.cpus.split(',') if c != '']
pinned = pin(cpus, A.low_priority) if cpus else False
say('pinned to', cpus, pinned)
import torch
torch.set_num_threads(A.threads)
say('torch', torch.__version__, 'imported,', torch.get_num_threads(), 'threads')
import morph_runs as M, tasks as TK, train as TR
say('grid code imported')
t0 = time.time()
TASKS = {k: getattr(TK, cls)(*args) for k, (cls, args) in json.loads(A.tasks).items()}
for name, t in TASKS.items():
    t.load(A.data, fake=A.smoke)
    if hasattr(t, 'to'): t.to('cpu')
    say('data loaded:', name, f'({time.time() - t0:.0f} s)')
faulthandler.cancel_dump_traceback_later()
answer(kind='ready', k=A.k, pid=os.getpid(), cpus=cpus, pinned=pinned, threads=torch.get_num_threads(),
       load_seconds=time.time() - t0, rss=rss_bytes())


def time_steps(c, n):
    t = TASKS[c['task']]; torch.manual_seed(0); m = t.model(c['width'], c['act']); opt = torch.optim.Adam(m.parameters(), 1e-3)
    g, gn = torch.Generator().manual_seed(0), torch.Generator().manual_seed(0)
    for i in range(n + 2):
        if i == 2: t1 = time.time()
        loss, _ = t.train_loss(m, g, gn, c, 'cpu'); opt.zero_grad(); loss.backward(); opt.step()
    return (time.time() - t1) / n


while True:
    line = sys.stdin.readline()                                       # main thread, between jobs only (see the top)
    if not line: say('the grid closed the pipe: exiting'); break
    if not line.strip(): continue
    job = json.loads(line); kind = job.get('kind')
    if kind == 'quit':
        say('quit'); answer(kind='quit', k=A.k); break
    if kind == 'config':
        cpus = list(job['cpus']); pinned = pin(cpus, A.low_priority); torch.set_num_threads(int(job['threads']))
        say('config: cpus', cpus, 'threads', torch.get_num_threads())
        answer(kind='config', k=A.k, cpus=cpus, pinned=pinned, threads=torch.get_num_threads()); continue
    if kind == 'time':
        t1 = time.time(); s = [time_steps(c, int(job.get('n', 6))) for c in job['cfgs']]
        answer(kind='time', k=A.k, s_per_step=s, seconds=time.time() - t1, rss=rss_bytes()); continue
    if kind == 'run':
        c = dict(job['cfg']); c['threads'] = torch.get_num_threads(); c['worker_cpus'] = cpus; t1 = time.time()
        say('run', M.rel(c))
        try:
            st, ev = TR.run_one(A.root, TASKS[c['task']], c, A.code_hash, 'cpu')
            answer(kind='run', k=A.k, rel=M.rel(c), status=st, ev=ev, seconds=time.time() - t1)
        except Exception:
            tb = traceback.format_exc(); print(tb, flush=True)
            try: M.Run(A.root, c, A.code_hash).fail(tb)
            except Exception: pass
            answer(kind='run', k=A.k, rel=M.rel(c), status='failed', error=tb[-1500:], seconds=time.time() - t1)
        continue
    answer(kind='error', k=A.k, error=f'unknown job {kind!r}')
