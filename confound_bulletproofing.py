"""confound_bulletproofing.py: is the census's record of the task really a record of the learning rate? (21 Dec 2026)

Why. In the cross-architecture runs the learning rate was tuned per dataset, so it differs between datasets (speech is
lower in every network, cross-modal in two of three). The practice runs show that a 3x change of learning rate moves the
census nearly as far as a change of dataset (0.08 against 0.12), and among the three datasets trained at the same rate the
dataset of an unseen CNN or transformer was named only at chance. So the task record may partly be a learning-rate record.

Design. Change only the learning rate. Text (charlm) and physics (lorenz), the two datasets trained at 0.01 in all three
networks, are run again at 0.003 in all three networks (SeqNet, transformer, 1D CNN), both losses, 5 seeds:
2 datasets x 3 networks x 2 losses x 5 seeds = 60 runs. Each config is copied from the matching run at 0.01 (the grid's
SeqNet runs, the cross-architecture runs for the transformer and the CNN) and only lr_net is changed, so the 0.01 runs
are the other half of the design and nothing else differs. Code: the cross-architecture runs' code (checked).

Order: longest first (SeqNet text, SeqNet physics, then the new networks). No pause.
Time (estimated, 5 workers x 2 threads, from the earlier runs): SeqNet text about 30 min a run, SeqNet physics about
18 min, the new networks 3-7 min. About 2.5 h in all.

The analysis plan and its pass/fail rules are fixed before any run, in results/PREREGISTRATION_LR.md (first start).
Where things go (other folders are only read):
  E:\\AGRNUARCHIVE\\agrnu_lr_confound\\              runs/, private/, code/, env/, manifest.csv, results/
  E:\\AGRNUARCHIVE\\confound_bulletproofing_log.txt  progress; worker logs in worker_logs_lr_confound\\
Start: start_confound_bulletproofing.bat. Stop after the runs in progress: stop_confound_bulletproofing.bat.
Safe to start again at any time (finished runs are skipped).
Options: --seeds 0 1 2 (fewer seeds)   --summary-only   --workers 5 --threads 2   --smoke (tiny runs on fake data)
"""
import argparse, csv, glob, hashlib, itertools, json, math, os, platform, queue, statistics, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
ap = argparse.ArgumentParser()
ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
ap.add_argument('--workers', type=int, default=None, help='default: the grid\'s timed layout (5)')
ap.add_argument('--threads', type=int, default=None, help='default: the grid\'s timed layout (2)')
ap.add_argument('--cpu-set', type=int, default=10, help='use the last N logical CPUs, as the grid did (the first ones stay free)')
ap.add_argument('--summary-only', action='store_true')
ap.add_argument('--smoke', action='store_true', help='tiny runs on fake data in a separate _smoke folder, to test the script')
ap.add_argument('--grid-root', default=None, help='the grid\'s folder (default: agrnu_morph next to this script)')
ap.add_argument('--cross-root', default=None, help='the cross-architecture runs\' folder (default: agrnu_cross_arch next to this script)')
ap.add_argument('--allow-other-code', action='store_true', help='run even if the code differs from the cross-architecture runs\'')
A = ap.parse_args()

TAG = '_smoke' if A.smoke else ''
LOG = os.path.join(HERE, f'confound_bulletproofing{TAG}_log.txt')
class _Tee:
    def __init__(self, *s): self.s = [x for x in s if x is not None]          # pythonw has no console: sys.__stdout__ is None
    def write(self, t):
        for x in self.s: x.write(t); x.flush()
    def flush(self):
        for x in self.s: x.flush()
_logf = open(LOG, 'a', encoding='utf-8', buffering=1)
sys.stdout = _Tee(sys.__stdout__, _logf); sys.stderr = _Tee(sys.__stderr__, _logf)
print('\n==== start', time.strftime('%Y-%m-%d %H:%M:%S'), 'smoke test' if A.smoke else 'learning-rate confound runs', '====', flush=True)

GRID_ROOT = A.grid_root or os.path.join(HERE, 'agrnu_morph')
XROOT = A.cross_root or os.path.join(HERE, 'agrnu_cross_arch' + TAG)
ROOT = os.path.join(HERE, 'agrnu_lr_confound' + TAG)
RESULTS = os.path.join(ROOT, 'results')
CODE = os.path.join(HERE, 'agrnu_code')
ARCH_CODE = os.path.join(HERE, 'agrnu_arch_code')
STOP_FILE = os.path.join(HERE, 'STOP_LR_CONFOUND')
WLOG = os.path.join(HERE, 'worker_logs_lr_confound' + TAG)
DATA = os.path.join(ROOT, 'data') if A.smoke else os.path.join(GRID_ROOT, 'data')
GRID_CODE_HASH, XARCH_CODE_HASH = '953ad905442e', '84bfaa537185'   # the grid's last code; the cross-architecture runs' code

DATASETS = ('charlm', 'lorenz')
NETS = ('seqnet', 'tf', 'tcn')
LOSSES = ('cause', 'trad')
SIZE, ACT, OLD_LR, NEW_LR = 50_000, 'agrnu', 0.01, 0.003
PRIMARY = dict(charlm='neg_val_bpc_clean', lorenz='next_r2_clean')                    # the grid's main scores (higher = better)
SHOWN = dict(charlm=('val_bpc_clean', 'bits per character (lower = better)'), lorenz=('next_r2_clean', 'next-state R2'))
RETRO = dict(charlm='retro_acc_clean', lorenz='retro_r2_clean')
SH = ('unchanged', 'V-rectifier', 'rising', 'falling', 'bump', 'wiggle')

if os.name == 'nt' and not A.summary_only:
    import ctypes, msvcrt
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # keep the PC awake while this runs
    _lock = open(os.path.join(HERE, f'lr_confound{TAG}.lock'), 'w')
    try: msvcrt.locking(_lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError: print('another copy of this script is running: exiting'); sys.exit(0)
    if not A.smoke:
        for other, what in (('grid.lock', 'the grid (run_grid.py)'), ('followup.lock', 'the GELU fourwave follow-up'),
                            ('cross_arch.lock', 'the cross-architecture runs')):
            if not os.path.exists(os.path.join(HERE, other)): continue
            _g = open(os.path.join(HERE, other), 'a')
            try: msvcrt.locking(_g.fileno(), msvcrt.LK_NBLCK, 1); msvcrt.locking(_g.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError: print(f'{what} is running: start this when it has finished'); sys.exit(0)
            finally: _g.close()
if os.path.exists(STOP_FILE) and not A.summary_only: os.remove(STOP_FILE)

sys.path[:0] = [ARCH_CODE, CODE]
import morph_runs as M                                # the grid's own bookkeeping: same run ids, folders and DONE files

def files_hash(files):
    """morph_runs.snapshot_code's hash, without copying anything"""
    h = hashlib.sha1()
    for f in sorted(files): h.update(os.path.basename(f).encode()); h.update(open(f, 'rb').read().replace(b'\r\n', b'\n'))
    return h.hexdigest()[:12]

def pyfiles(d): return sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith('.py'))

# ---------------------------------------------------------------- the analysis plan, fixed before any run
PREREG = """# Learning-rate confound runs: analysis plan, fixed before any run

Written {when} by confound_bulletproofing.py, before the first run. The analysis follows it; anything else is exploratory.

## Question
Is the census's record of the task (the cross-architecture fossil-record test) a record of the learning rate instead? How
large is the learning rate's own mark on the census, next to the dataset's and the loss's?

## Runs
Text (charlm) and physics (lorenz) at learning rates 0.003 (60 new runs) and 0.01 (the existing runs), in SeqNet, the
transformer and the 1D CNN, both losses, 5 seeds: 120 runs. Only lr_net differs between the two halves.

## Census feature
As in the cross-architecture plan: the 6 label shares among each network's compared units (SeqNet post-layer L1 + L2,
transformer MLP L1 + L2, CNN conv1d L1-L6), final checkpoint. Logistic regression on standardised shares (primary), 1-NN
by L1 distance beside it; balanced accuracy; p from 200 label shuffles (floor 0.005).

## Tests and their verdicts
L1. The learning rate's mark. Within each network and dataset (20 runs: 2 rates x 2 losses x 5 seeds), name the learning
    rate with one seed held out at a time; predictions pooled over the two datasets; shuffles within dataset.
    LEAVES A MARK: p < 0.05, per network.
L2. How large is it? Total-variation distance between cell means (5 seeds) that differ only in learning rate, only in
    dataset, or only in loss (same network). Reported per network as medians, with the ratio learning rate / dataset.
    SMALLER THAN THE DATASET'S: ratio < 1 in all three networks.
L3. Does the task record survive with the learning rate held fixed, and across a change of it?
    (a) At each learning rate separately: name the dataset (text or physics, chance 0.50) of a held-out network from
        classifiers trained on the other two. SURVIVES: p < 0.05 for all 3 held-out networks at both learning rates.
    (b) Crossed: train on two networks at one learning rate, test the held-out network at the other learning rate, both
        directions. SURVIVES: p < 0.05 for at least 2 of the 3 held-out networks in both directions.
    Secondary (reported, not a verdict): the same with the moved units' mix only (the 5 shapes, renormalised).
L4. Is the loss's mark stable across learning rates? Within each network and dataset, train the loss classifier at one
    learning rate and test it at the other, both directions, pooled over datasets. PASS: p < 0.05 per network, both
    directions.

## Known limits
Two datasets and two learning rates only; the learning-rate schedule (cosine to 1 %) is the same in both halves.
"""
def write_prereg():
    os.makedirs(RESULTS, exist_ok=True); p = os.path.join(RESULTS, 'PREREGISTRATION_LR.md')
    if not os.path.exists(p):
        open(p, 'w', encoding='utf-8').write(PREREG.format(when=time.strftime('%Y-%m-%d %H:%M')))
        print('analysis plan fixed:', p, flush=True)
    return p


# ---------------------------------------------------------------- summary (tables only; the tests are run afterwards)
def _read_run(d, source):
    import agrnu_arch as AA
    cfg = json.load(open(os.path.join(d, 'config.json'))); ev = json.load(open(os.path.join(d, 'eval.json')))
    arch = cfg.get('arch', 'seqnet'); ds = cfg.get('dataset', cfg['task'])
    cen = [r for r in csv.DictReader(open(os.path.join(d, 'census.csv'))) if r['group'] in AA.MAIN_GROUPS[arch]]
    last = max(int(r['step']) for r in cen); fin = [r for r in cen if int(r['step']) == last]; n = len(fin)
    sh = {s: sum(r['shape'] == s for r in fin) / n for s in SH}
    return dict(source=source, run_id=cfg['run_id'], dataset=ds, arch=arch, loss=cfg['loss'], seed=cfg['seed'], lr_net=cfg['lr_net'],
                shown=ev.get(SHOWN[ds][0]), retro=ev.get(RETRO[ds]), diverged_at_step=ev.get('diverged_at_step'),
                train_seconds=ev.get('train_seconds'), n_units=n, **sh)

def summarise(cfgs=None):
    runs = []
    for c in (cfgs or []):                                                   # the 0.01 half: the runs these configs were copied from
        for d in glob.glob(c['_ref_dir']) if c.get('_ref_dir') else []:
            if os.path.exists(os.path.join(d, 'DONE')): runs.append(_read_run(d, 'reference'))
    for done in glob.glob(os.path.join(ROOT, 'runs', '**', 'DONE'), recursive=True):
        runs.append(_read_run(os.path.dirname(done), 'lr_confound'))
    if not runs: print('nothing to summarise yet', flush=True); return
    os.makedirs(RESULTS, exist_ok=True)
    keys = list(runs[0].keys())
    with open(os.path.join(RESULTS, 'lr_confound_runs.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(sorted(runs, key=lambda r: (r['dataset'], NETS.index(r['arch']), r['loss'], -r['lr_net'], r['seed'])))
    lines = ['| dataset | network | loss | learning rate | seeds | main score: mean (SD) | retrodiction | unchanged | V-rectifier | rising |',
             '|---|---|---|---|---|---|---|---|---|---|']
    for ds in DATASETS:
        for a in NETS:
            for lo in LOSSES:
                for lr in (OLD_LR, NEW_LR):
                    g = [r for r in runs if (r['dataset'], r['arch'], r['loss']) == (ds, a, lo) and abs(r['lr_net'] - lr) < 1e-12]
                    if not g: lines.append(f'| {ds} | {a} | {lo} | {lr:g} | 0 | | | | | |'); continue
                    v = [r['shown'] for r in g if r['shown'] is not None and math.isfinite(r['shown'])]
                    m = lambda k: statistics.mean(r[k] for r in g)
                    sd = f' ({statistics.stdev(v):.3f})' if len(v) > 1 else ''
                    div = sum(r['diverged_at_step'] is not None for r in g)
                    lines.append(f"| {ds} | {a} | {lo} | {lr:g} | {len(g)}{f' ({div} diverged)' if div else ''} | "
                                 f"{(statistics.mean(v) if v else float('nan')):.3f}{sd} | {m('retro'):.3f} | {m('unchanged'):.2f} | {m('V-rectifier'):.2f} | {m('rising'):.2f} |")
    status = ''
    if cfgs:
        dn = sum(M.Run(ROOT, c, CODE_HASH).is_done() for c in cfgs); fl = sum(M.Run(ROOT, c, CODE_HASH).is_failed() for c in cfgs)
        status = f'{dn} of {len(cfgs)} new runs finished' + (f', {fl} failed' if fl else '') + '.\n\n'
    md = os.path.join(RESULTS, 'lr_confound_summary.md')
    open(md, 'w', encoding='utf-8').write('# Learning-rate confound runs: summary\n\n' + status +
        'Main score: text bits per character (lower = better), physics next-state R2. Retrodiction: text accuracy naming the '
        'character 4 back, physics R2 of the state 4 back. Census: shares of the compared units at the final checkpoint, mean '
        'of the seeds. The 0.01 rows are the existing runs these were copied from. The tests of PREREGISTRATION_LR.md are run '
        'afterwards.\n\n' + '\n'.join(lines) + '\n')
    print('\n'.join(lines)); print('written:', md, flush=True)


# ---------------------------------------------------------------- code, configs
if not os.path.isdir(ARCH_CODE) or not os.path.isdir(CODE): raise SystemExit(f'need {CODE} and {ARCH_CODE} next to this script')
GRID_FILES, ARCH_FILES = pyfiles(CODE), pyfiles(ARCH_CODE)
CODE_HASH = files_hash(GRID_FILES + ARCH_FILES)
DROP = ('run_id', 'code_hash', 'threads', 'worker_cpus', 'device', 'machine', 'n_params_planned')

def ref_dir(ds, arch, loss, seed):
    if arch == 'seqnet': pat = os.path.join(GRID_ROOT, 'runs', ds, ACT, str(SIZE), loss, f'seed{seed}_*')
    else: pat = os.path.join(XROOT, 'runs', f'{ds}__{arch}', ACT, str(SIZE), loss, f'seed{seed}_*')
    found = sorted(d for d in glob.glob(pat) if os.path.exists(os.path.join(d, 'config.json')))
    if not found: raise SystemExit(f'no run at {OLD_LR} to copy for {ds} {arch} {loss} seed {seed} ({pat})')
    return found[0]

def cfg_for(ds, arch, loss, seed):
    """the existing run at 0.01, copied, with only the learning rate changed"""
    d = ref_dir(ds, arch, loss, seed); ref = json.load(open(os.path.join(d, 'config.json')))
    if abs(ref['lr_net'] - OLD_LR) > 1e-12 and not A.smoke: raise SystemExit(f'{d}: its learning rate is {ref["lr_net"]}, not {OLD_LR}')
    c = {k: v for k, v in ref.items() if k not in DROP}
    c.update(block='lr_confound', dataset=ds, arch=arch, lr_net=NEW_LR, copied_from=ref['run_id'], machine=platform.node(), device='cpu')
    if A.smoke: c['steps'] = 8
    c['_ref_dir'] = d
    return c

def task_specs(cfgs):
    return {c['task']: ['ArchTask', [c['dataset'], c['arch']]] for c in cfgs}

if A.summary_only:
    summarise([cfg_for(ds, a, lo, s) for ds in DATASETS for a in NETS for lo in LOSSES for s in A.seeds]); sys.exit(0)
if files_hash(GRID_FILES) != GRID_CODE_HASH and not (A.smoke or A.allow_other_code):
    raise SystemExit(f'agrnu_code is version {files_hash(GRID_FILES)}, not the grid\'s {GRID_CODE_HASH}: check it (or pass --allow-other-code).')
if CODE_HASH != XARCH_CODE_HASH and not (A.smoke or A.allow_other_code):
    raise SystemExit(f'the code is version {CODE_HASH}, not the cross-architecture runs\' {XARCH_CODE_HASH}: check agrnu_code and agrnu_arch_code.')
import tasks as TK, agrnu_arch as AA
M.init_root(ROOT)
assert M.snapshot_code(ROOT, GRID_FILES + ARCH_FILES) == CODE_HASH
M.session_env(ROOT)
write_prereg()
print(f'code {CODE_HASH} (grid code {files_hash(GRID_FILES)} + agrnu_arch_code) | folder {ROOT}', flush=True)

# ---------------------------------------------------------------- workers (the grid's grid_worker.py and protocol)
n_cpu = os.cpu_count() or 1
CPU_LIST = list(range(n_cpu - A.cpu_set, n_cpu)) if (A.cpu_set and n_cpu > A.cpu_set) else list(range(n_cpu))
layout_path = os.path.join(GRID_ROOT, 'env', f'layout_{platform.node()}_{len(CPU_LIST)}cpu.json')
lay = json.load(open(layout_path))['layout'] if os.path.exists(layout_path) else [5, 2]
NW0, NT = A.workers or int(lay[0]), A.threads or int(lay[1])
if A.smoke: NW0, NT = min(NW0, 2), 1
def _pyexe():
    exe = sys.executable
    if os.name == 'nt' and os.path.basename(exe).lower() == 'pythonw.exe':
        alt = os.path.join(os.path.dirname(exe), 'python.exe')
        if os.path.exists(alt): return alt
    return exe

class Worker:
    """one worker process; its messages go to its pool's own inbox (a later pool never reads an earlier pool's messages)"""
    def __init__(self, k, cpus, threads, root, specs, inbox):
        self.k, self.cpus, self.threads, self.root, self.specs, self.inbox = k, list(cpus), int(threads), root, specs, inbox
        os.makedirs(WLOG, exist_ok=True); log = os.path.join(WLOG, f'worker{k}.txt'); self.err = open(log, 'a', encoding='utf-8')
        args = [_pyexe(), '-u', os.path.join(ARCH_CODE, 'arch_worker.py'), '--k', str(k), '--root', root, '--data', DATA,
                '--code-hash', CODE_HASH, '--tasks', json.dumps(specs), '--cpus', ','.join(map(str, self.cpus)),
                '--threads', str(self.threads), '--log', log, '--parent', str(os.getpid()), '--low-priority'] + ['--smoke'] * A.smoke
        env = {**os.environ, 'PYTHONPATH': os.pathsep.join([ARCH_CODE, CODE] + [p for p in os.environ.get('PYTHONPATH', '').split(os.pathsep) if p])}
        self.p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, text=True, encoding='utf-8',
                                  bufsize=1, env=env, creationflags=0x08000000 if os.name == 'nt' else 0)
        threading.Thread(target=self._read, daemon=True).start()
    def _read(self):
        for line in self.p.stdout:
            if line.startswith('@@'): self.inbox.put((self, json.loads(line[2:])))
        self.inbox.put((self, None))
    def send(self, **job):
        try: self.p.stdin.write(json.dumps(job) + '\n'); self.p.stdin.flush(); return True
        except (OSError, ValueError): return False
    def stop(self):
        self.send(kind='quit')
        try: self.p.wait(60)
        except subprocess.TimeoutExpired: self.p.kill()

def wait_ready(ws, inbox, timeout=900):
    got, end = set(), time.time() + timeout
    while len(got) < len(ws):
        try: w, msg = inbox.get(timeout=max(0.1, end - time.time()))
        except queue.Empty: break
        if msg is None: print(f'worker {w.k} ended while starting (log: {WLOG})', flush=True); got.add(w)
        elif msg.get('kind') == 'ready': got.add(w); w.ready = True
    for w in ws:
        if not getattr(w, 'ready', False): w.p.kill()
    return [w for w in ws if getattr(w, 'ready', False)]

def run_pool(root, cfgs, label):
    """train every unfinished config in cfgs (in order) on the worker pool; returns 'stopped' if the stop file ended it"""
    todo = [c for c in cfgs if not M.Run(root, c, CODE_HASH).is_done()]
    if not todo: return None
    nw = max(1, min(NW0, len(CPU_LIST) // NT, len(todo))); chunks = [CPU_LIST[j * NT:(j + 1) * NT] for j in range(nw)]
    specs, inbox = task_specs(todo), queue.Queue()
    pool = wait_ready([Worker(k, cp, NT, root, specs, inbox) for k, cp in enumerate(chunks)], inbox)
    if not pool: raise SystemExit(f'no worker started: see {WLOG}')
    print(f'{label}: {len(todo)} runs on {len(pool)} workers x {NT} threads (CPUs {CPU_LIST}); worker logs in {WLOG}', flush=True)
    free, running, starting, queue_, stop, restarts, n, t_start = list(pool), {}, set(), list(todo), None, 0, len(todo), time.time()
    secs = {}
    try:
        while True:
            while free and queue_ and stop is None:
                if os.path.exists(STOP_FILE):
                    stop = 'STOP_LR_CONFOUND found: no new runs (start the script again to continue)'
                    if running: print(f'{stop}; waiting for the {len(running)} runs in progress', flush=True)
                    break
                c = queue_.pop(0)
                if M.Run(root, c, CODE_HASH).is_done(): continue
                w = free.pop(0)
                if w.send(kind='run', cfg=c): running[w] = (c, time.time())
                else: queue_.insert(0, c)
            if not running and not starting: break
            w, msg = inbox.get()
            if msg is not None and msg.get('kind') == 'ready':
                starting.discard(w); free.append(w); print(f'worker {w.k} restarted', flush=True); continue
            if msg is not None and msg.get('kind') != 'run': continue
            job = running.pop(w, None); starting.discard(w)
            if msg is None:
                print(f'worker {w.k} ended unexpectedly' + (f' during {M.rel(job[0])}: that run is redone at the next start' if job else ''), flush=True)
                if w in free: free.remove(w)
                if restarts < 3 and stop is None:
                    restarts += 1; nw_ = Worker(w.k, w.cpus, w.threads, root, specs, inbox); starting.add(nw_); pool.append(nw_)
                continue
            if job is None: continue
            c, t0 = job
            if msg['status'] == 'failed': print('FAILED', msg['rel']); print(msg['error'][-600:], flush=True)
            else:
                ev = msg.get('ev') or {}; secs.setdefault(c['task'], []).append(msg['seconds'])
                left = sum(statistics.mean(secs.get(q['task'], [statistics.mean(sum(secs.values(), []))])) for q in queue_) / max(1, len(pool))
                print(f"[{n - len(queue_) - len(running)}/{n}] {c['task']:22s} {c['loss']:5s} lr {c['lr_net']:g} seed {c['seed']}  "
                      f"{msg['seconds'] / 60:5.1f} min  {PRIMARY[c['dataset']]} {ev.get(PRIMARY[c['dataset']], float('nan')):.3f}  "
                      f"(worker {w.k}; about {left / 3600:.1f} h of this phase left)", flush=True)
            free.append(w)
    finally:
        for w in pool: w.stop()
    if stop: print(stop, flush=True); return 'stopped'
    return None


# ---------------------------------------------------------------- the runs, longest first
ORDER = [('charlm', 'seqnet'), ('lorenz', 'seqnet'), ('charlm', 'tf'), ('charlm', 'tcn'), ('lorenz', 'tf'), ('lorenz', 'tcn')]
RUNS = [cfg_for(ds, a, lo, s) for ds, a in ORDER for s in A.seeds for lo in LOSSES]
WORK = [{k: v for k, v in c.items() if k != '_ref_dir'} for c in RUNS]      # what the workers get
assert len({M.run_id(c) for c in WORK}) == len(WORK)
M.write_manifest(ROOT, WORK)
print(f'{len(WORK)} runs at learning rate {NEW_LR:g} ({sum(M.Run(ROOT, c, CODE_HASH).is_done() for c in WORK)} finished)', flush=True)
st = run_pool(ROOT, WORK, 'learning-rate confound runs')
M.write_manifest(ROOT, WORK)
summarise(RUNS)
if st is None: print('\nAll runs are done: the tests of PREREGISTRATION_LR.md can be run.', flush=True)
print('==== end', time.strftime('%Y-%m-%d %H:%M:%S'), '====', flush=True)
