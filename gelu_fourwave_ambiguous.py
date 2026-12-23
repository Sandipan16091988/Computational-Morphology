"""gelu_fourwave_ambiguous.py: follow-up to the 385-run AGRNU morphology grid (20 Dec 2026).

The question. In the grid, GELU on fourwave with the traditional loss (50K) failed: future R2 0.58, 0, 0.44, 0, 0 over
seeds 0-4, while AGRNU and frozen AGRNU reached 0.997. Its learning rate (0.01) came from the learning-rate check, which
used only the cause-side loss at 50K. So the failure may be GELU under the traditional loss, or only that learning rate.

What this runs. The same 5 configs (fourwave, gelu, 50K, trad, seeds 0-4), copied from the grid's own config.json files,
with only lr_net changed: 0.003 and 0.001, so 10 runs. Same code (agrnu_code, checked against the grid's last code version),
same workers (grid_worker.py), 5 workers x 2 threads on the last 10 logical CPUs. Each seed starts from the same weights at
every learning rate (the seed sets the initial weights and data), so only the learning rate differs from the grid runs.

Verdict, fixed before the runs. A seed 'trains' when future R2 (neuron noise 0.05) is at least 0.9; GELU with the cause-side
loss reaches 0.997. If every seed trains at some lower learning rate: the grid's failure is a learning-rate artefact. If no
lower learning rate trains more than 2 of the 5 seeds: it is not the learning rate. Anything in between: partly.

Where things go (the grid's folders are not touched, and the grid never sees these runs):
  E:\\AGRNUARCHIVE\\agrnu_followup_gelu_fourwave\\      runs/, private/, code/, env/, manifest.csv
  ...\\results\\gelu_fourwave_lr_check.csv and .md     one row per run, the table and the verdict
  E:\\AGRNUARCHIVE\\gelu_fourwave_ambiguous_log.txt     progress; worker logs in worker_logs_followup\\

Start: start_gelu_fourwave_ambiguous.bat (or python -u gelu_fourwave_ambiguous.py). Stop after the runs in progress:
stop_gelu_fourwave_ambiguous.bat. Safe to start again: finished runs are skipped.
Options: --lrs 0.003 0.001   --seeds 0 1 2 3 4   --workers 5 --threads 2   --summary-only   --smoke (tiny runs, fake data)
"""
import argparse, csv, glob, json, os, platform, queue, statistics, subprocess, sys, threading, time, traceback

HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
ap = argparse.ArgumentParser()
ap.add_argument('--lrs', type=float, nargs='+', default=[0.003, 0.001])
ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
ap.add_argument('--workers', type=int, default=None, help='default: the grid\'s timed layout (5)')
ap.add_argument('--threads', type=int, default=None, help='default: the grid\'s timed layout (2)')
ap.add_argument('--cpu-set', type=int, default=10, help='use the last N logical CPUs, as the grid did (the first ones stay free)')
ap.add_argument('--summary-only', action='store_true')
ap.add_argument('--smoke', action='store_true', help='tiny runs on fake data in a separate _smoke folder, to test the script')
ap.add_argument('--allow-other-code', action='store_true', help='run even if agrnu_code differs from the grid\'s last version')
A = ap.parse_args()

TAG = '_smoke' if A.smoke else ''
LOG = os.path.join(HERE, f'gelu_fourwave_ambiguous{TAG}_log.txt')
class _Tee:
    def __init__(self, *s): self.s = [x for x in s if x is not None]          # pythonw has no console: sys.__stdout__ is None
    def write(self, t):
        for x in self.s: x.write(t); x.flush()
    def flush(self):
        for x in self.s: x.flush()
_logf = open(LOG, 'a', encoding='utf-8', buffering=1)
sys.stdout = _Tee(sys.__stdout__, _logf); sys.stderr = _Tee(sys.__stderr__, _logf)
print('\n==== start', time.strftime('%Y-%m-%d %H:%M:%S'), 'smoke' if A.smoke else 'follow-up', '====', flush=True)

GRID_ROOT = os.path.join(HERE, 'agrnu_morph')
ROOT = os.path.join(HERE, 'agrnu_followup_gelu_fourwave' + TAG)
CODE = os.path.join(HERE, 'agrnu_code')
STOP_FILE = os.path.join(HERE, 'STOP_GELU_FOURWAVE')
WLOG = os.path.join(HERE, 'worker_logs_followup' + TAG)
GRID_CODE_HASH = '953ad905442e'                       # the code version of the grid's last 230 runs (v7.1)
TASK, ACT, SIZE, LOSS = 'fourwave', 'gelu', 50_000, 'trad'
PRIMARY, TRAINS = 'future_n05', 0.9
GRID_SEED_CFG = os.path.join(GRID_ROOT, 'runs', TASK, ACT, str(SIZE), LOSS, 'seed{s}_*', 'config.json')

if os.name == 'nt':
    import ctypes, msvcrt
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # keep the PC awake while this runs
    _lock = open(os.path.join(HERE, f'followup{TAG}.lock'), 'w')
    try: msvcrt.locking(_lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError: print('another copy of this script is running: exiting'); sys.exit(0)
    if not A.smoke and not A.summary_only and os.path.exists(os.path.join(HERE, 'grid.lock')):
        _g = open(os.path.join(HERE, 'grid.lock'), 'a')
        try: msvcrt.locking(_g.fileno(), msvcrt.LK_NBLCK, 1); msvcrt.locking(_g.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError: print('the grid (run_grid.py) is running: start this when it has finished'); sys.exit(0)
        finally: _g.close()
if os.path.exists(STOP_FILE) and not A.summary_only: os.remove(STOP_FILE)

sys.path.insert(0, CODE)
import morph_runs as M                                # the grid's own bookkeeping: same run ids, folders and DONE files


def summarise():
    """per-run table and verdict: the grid's GELU runs at 0.01 next to this follow-up's runs"""
    rows = []
    base = os.path.join(GRID_ROOT, 'results', 'runs_summary.csv')
    if os.path.exists(base):
        for r in csv.DictReader(open(base)):
            if r['task'] == TASK and int(float(r['size'])) == SIZE and r[PRIMARY] != '':
                rows.append(dict(source='grid', act=r['act'], loss=r['loss'], lr_net=float(r['lr_net']), seed=int(float(r['seed'])),
                                 future_n05=float(r[PRIMARY]), future_clean=float(r['future_clean']) if r.get('future_clean') else None))
    for d in sorted(glob.glob(os.path.join(ROOT, 'runs', TASK, ACT, str(SIZE), LOSS, 'seed*'))):
        if not os.path.exists(os.path.join(d, 'DONE')): continue
        cfg = json.load(open(os.path.join(d, 'config.json'))); ev = json.load(open(os.path.join(d, 'eval.json')))
        rows.append(dict(source='follow-up', act=ACT, loss=LOSS, lr_net=cfg['lr_net'], seed=cfg['seed'], future_n05=ev[PRIMARY],
                         future_clean=ev.get('future_clean')))
    for r in rows:                                    # training traces of the GELU traditional-loss runs, grid and follow-up
        if r['act'] != ACT or r['loss'] != LOSS: continue
        top = GRID_ROOT if r['source'] == 'grid' else ROOT
        for d in glob.glob(os.path.join(top, 'runs', TASK, ACT, str(SIZE), LOSS, f"seed{r['seed']}_*")):
            c = json.load(open(os.path.join(d, 'config.json')))
            if abs(c['lr_net'] - r['lr_net']) > 1e-12 or not os.path.exists(os.path.join(d, 'log.jsonl')): continue
            L = [json.loads(l) for l in open(os.path.join(d, 'log.jsonl'))]
            r.update(landscape_start=L[0].get('landscape'), landscape_end=L[-1].get('landscape'), readout_loss_start=L[0].get('retro'),
                     readout_loss_end=L[-1].get('retro'), grad_norm_max=max(x.get('grad_norm', 0) for x in L))
    if not rows: print('nothing to summarise yet'); return
    os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
    keys = ['source', 'act', 'loss', 'lr_net', 'seed', 'future_n05', 'future_clean', 'landscape_start', 'landscape_end',
            'readout_loss_start', 'readout_loss_end', 'grad_norm_max']
    out = os.path.join(ROOT, 'results', 'gelu_fourwave_lr_check.csv')
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore'); w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r['act'], r['loss'], -r['lr_net'], r['seed'])))
    groups = {}
    for r in rows: groups.setdefault((r['act'], r['loss'], r['lr_net'], r['source']), []).append(r)
    lines = ['| arm | loss | lr_net | seeds | future R2 (noise 0.05) per seed | mean | seeds >= 0.9 |', '|---|---|---|---|---|---|---|']
    for (act, loss, lr, src), g in sorted(groups.items(), key=lambda kv: (kv[0][0] != ACT, kv[0][0], kv[0][1] != LOSS, -kv[0][2])):
        v = [r['future_n05'] for r in sorted(g, key=lambda r: r['seed'])]
        lines.append(f"| {act} ({src}) | {loss} | {lr:g} | {len(v)} | {', '.join(f'{x:.3f}' for x in v)} | {statistics.mean(v):.3f} | {sum(x >= TRAINS for x in v)} |")
    new = {lr: [r for r in rows if r['source'] == 'follow-up' and r['lr_net'] == lr] for lr in sorted({r['lr_net'] for r in rows if r['source'] == 'follow-up'})}
    done = {lr: g for lr, g in new.items() if len(g) == len(A.seeds)}
    if len(done) < len(A.lrs): verdict = f'not yet: {sum(map(len, new.values()))} of {len(A.lrs) * len(A.seeds)} follow-up runs finished'
    else:
        ok = {lr: sum(r['future_n05'] >= TRAINS for r in g) for lr, g in done.items()}
        if any(n == len(A.seeds) for n in ok.values()):
            lr = max(l for l, n in ok.items() if n == len(A.seeds))
            verdict = (f'learning-rate artefact: at lr_net {lr:g} all {len(A.seeds)} seeds train (future R2 >= {TRAINS}). The grid\'s '
                       f'failure at 0.01 comes from tuning the learning rate with the cause-side loss only.')
        elif all(n <= 2 for n in ok.values()):
            verdict = (f'not the learning rate: GELU with the traditional loss still fails at ' + ', '.join(f'{l:g} ({n} of {len(A.seeds)} seeds train)' for l, n in ok.items())
                       + ', as at 0.01 in the grid.')
        else:
            verdict = 'partly the learning rate: ' + ', '.join(f'{n} of {len(A.seeds)} seeds train at {l:g}' for l, n in ok.items()) + '.'
    md = os.path.join(ROOT, 'results', 'gelu_fourwave_lr_check.md')
    open(md, 'w', encoding='utf-8').write('# GELU on fourwave with the traditional loss: learning-rate follow-up\n\n'
        f'Verdict: {verdict}\n\nA seed trains when future R2 (neuron noise 0.05) >= {TRAINS}. Same configs as the grid, lr_net changed only; '
        'each seed starts from the same weights at every learning rate.\n\n' + '\n'.join(lines) + '\n\n'
        'Per run, with training traces (landscape and read-out loss at the first and last logged step, largest gradient norm '
        'before clipping): `gelu_fourwave_lr_check.csv`\n')
    print('\n'.join(lines)); print('\nverdict:', verdict); print('written:', out, '|', md, flush=True)


if A.summary_only:
    summarise(); sys.exit(0)

# ---------------------------------------------------------------- code, configs
CODE_FILES = sorted(os.path.join(CODE, f) for f in os.listdir(CODE) if f.endswith('.py'))
M.init_root(ROOT)
CODE_HASH = M.snapshot_code(ROOT, CODE_FILES)
if CODE_HASH != GRID_CODE_HASH and not (A.smoke or A.allow_other_code):
    raise SystemExit(f'agrnu_code is version {CODE_HASH}, not the grid\'s {GRID_CODE_HASH}: the runs would not be comparable. '
                     'Check agrnu_code (or pass --allow-other-code).')
M.session_env(ROOT)
DROP = ('run_id', 'code_hash', 'threads', 'worker_cpus')
cfgs = []
for s in A.seeds:
    found = sorted(glob.glob(GRID_SEED_CFG.format(s=s)))
    if not found: raise SystemExit(f'no grid config for seed {s}: {GRID_SEED_CFG.format(s=s)}')
    g = json.load(open(found[0]))
    for lr in A.lrs:
        c = {k: v for k, v in g.items() if k not in DROP}
        c.update(lr_net=lr, block='lr_followup', machine=platform.node(), device='cpu')
        if A.smoke: c['steps'] = 8
        same = [k for k in M.ID_FIELDS if k not in ('lr_net', 'steps') and c.get(k) != g.get(k)]
        assert not same, f'config differs from the grid in {same}'
        cfgs.append(c)
M.write_manifest(ROOT, cfgs)
todo = [c for c in cfgs if not M.Run(ROOT, c, CODE_HASH).is_done()]
print(f'code {CODE_HASH} | {len(cfgs)} runs, {len(todo)} to do | learning rates {A.lrs}, seeds {A.seeds} | folder {ROOT}', flush=True)

# ---------------------------------------------------------------- workers (the grid's grid_worker.py and protocol)
n_cpu = os.cpu_count() or 1
CPU_LIST = list(range(n_cpu - A.cpu_set, n_cpu)) if (A.cpu_set and n_cpu > A.cpu_set) else list(range(n_cpu))
layout_path = os.path.join(GRID_ROOT, 'env', f'layout_{platform.node()}_{len(CPU_LIST)}cpu.json')
lay = json.load(open(layout_path))['layout'] if os.path.exists(layout_path) else [5, 2]
NW, NT = A.workers or int(lay[0]), A.threads or int(lay[1])
if A.smoke: NW, NT = min(NW, 2), 1
NW = max(1, min(NW, len(CPU_LIST) // NT, len(todo) or 1))
CHUNKS = [CPU_LIST[j * NT:(j + 1) * NT] for j in range(NW)]
INBOX = queue.Queue()

def _pyexe():
    exe = sys.executable
    if os.name == 'nt' and os.path.basename(exe).lower() == 'pythonw.exe':
        alt = os.path.join(os.path.dirname(exe), 'python.exe')
        if os.path.exists(alt): return alt
    return exe

class Worker:
    def __init__(self, k, cpus, threads):
        self.k, self.cpus, self.threads = k, list(cpus), int(threads)
        os.makedirs(WLOG, exist_ok=True); log = os.path.join(WLOG, f'worker{k}.txt'); self.err = open(log, 'a', encoding='utf-8')
        args = [_pyexe(), '-u', os.path.join(CODE, 'grid_worker.py'), '--k', str(k), '--root', ROOT, '--data', os.path.join(ROOT, 'data'),
                '--code-hash', CODE_HASH, '--tasks', json.dumps({TASK: ['FourWave', []]}), '--cpus', ','.join(map(str, self.cpus)),
                '--threads', str(self.threads), '--log', log, '--parent', str(os.getpid()), '--low-priority'] + ['--smoke'] * A.smoke
        env = {**os.environ, 'PYTHONPATH': os.pathsep.join([CODE] + [p for p in os.environ.get('PYTHONPATH', '').split(os.pathsep) if p])}
        self.p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, text=True, encoding='utf-8',
                                  bufsize=1, env=env, creationflags=0x08000000 if os.name == 'nt' else 0)
        threading.Thread(target=self._read, daemon=True).start()
    def _read(self):
        for line in self.p.stdout:
            if line.startswith('@@'): INBOX.put((self, json.loads(line[2:])))
        INBOX.put((self, None))
    def send(self, **job):
        try: self.p.stdin.write(json.dumps(job) + '\n'); self.p.stdin.flush(); return True
        except (OSError, ValueError): return False
    def stop(self):
        self.send(kind='quit')
        try: self.p.wait(60)
        except subprocess.TimeoutExpired: self.p.kill()

def wait_ready(ws, timeout=900):
    got, end = set(), time.time() + timeout
    while len(got) < len(ws):
        try: w, msg = INBOX.get(timeout=max(0.1, end - time.time()))
        except queue.Empty: break
        if msg is None: print(f'worker {w.k} ended while starting (log: {WLOG})', flush=True); got.add(w)
        elif msg.get('kind') == 'ready': got.add(w); w.ready = True
    for w in ws:
        if not getattr(w, 'ready', False): w.p.kill()
    return [w for w in ws if getattr(w, 'ready', False)]

if todo:
    POOL = wait_ready([Worker(k, cp, NT) for k, cp in enumerate(CHUNKS)])
    if not POOL: raise SystemExit(f'no worker started: see {WLOG}')
    print(f'{len(POOL)} workers x {NT} threads on CPUs {CPU_LIST}; worker logs in {WLOG}', flush=True)
    free, running, starting, queue_, stop, restarts, n = list(POOL), {}, set(), list(todo), None, 0, len(todo)
    try:
        while True:
            while free and queue_ and stop is None:
                if os.path.exists(STOP_FILE):
                    stop = 'STOP_GELU_FOURWAVE found: no new runs (start the script again to continue)'
                    if running: print(f'{stop}; waiting for the {len(running)} runs in progress', flush=True)
                    break
                c = queue_.pop(0)
                if M.Run(ROOT, c, CODE_HASH).is_done(): continue
                w = free.pop(0)
                if w.send(kind='run', cfg=c): running[w] = (c, time.time())
                else: queue_.insert(0, c)
            if not running and not starting: break
            w, msg = INBOX.get()
            if msg is not None and msg.get('kind') == 'ready':
                starting.discard(w); free.append(w); print(f'worker {w.k} restarted', flush=True); continue
            if msg is not None and msg.get('kind') != 'run': continue
            job = running.pop(w, None); starting.discard(w)
            if msg is None:
                print(f'worker {w.k} ended unexpectedly' + (f' during {M.rel(job[0])}: that run is redone at the next start' if job else ''), flush=True)
                if w in free: free.remove(w)
                if restarts < 3 and stop is None:
                    restarts += 1; nw = Worker(w.k, w.cpus, w.threads); starting.add(nw); POOL.append(nw)
                continue
            if job is None: continue
            c, t0 = job
            if msg['status'] == 'failed': print('FAILED', msg['rel']); print(msg['error'][-600:], flush=True)
            else:
                ev = msg.get('ev') or {}
                print(f"[{n - len(queue_) - len(running)}/{n}] lr_net {c['lr_net']:g} seed {c['seed']}  {msg['seconds'] / 60:5.1f} min  "
                      f"{PRIMARY} {ev.get(PRIMARY, float('nan')):.3f}  (worker {w.k})", flush=True)
            free.append(w)
    finally:
        for w in POOL: w.stop()
    if stop: print(stop, flush=True)
M.write_manifest(ROOT, cfgs)
summarise()
print('==== end', time.strftime('%Y-%m-%d %H:%M:%S'), '====', flush=True)
