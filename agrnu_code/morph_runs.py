"""morph_runs.py: folder layout and bookkeeping for the AGRNU morphology runs (16 Dec 2026).

<root>/                                   e.g. /content/drive/MyDrive/agrnu_morph  (no personal names in paths)
  code/                                   exact code files used + code_hash.txt
  manifest.csv                            one row per planned run: run_id, config fields, status
  env/session_<stamp>.json                python / torch / CUDA versions, GPU, pip freeze
  runs/<task>/<act>/<size>/<loss>/seed<k>/            RELEASED (supplement / Zenodo)
      seed<k>_<run_id>/  config.json  log.jsonl  ckpt/step_XXXXXXX.pt  ckpt/final.pt  eval.json  census.csv  DONE
  private/<task>/<act>/<size>/<loss>/seed<k>/         NEVER RELEASED: detail for later analysis and design work
      detail.json                         every AGRNU unit at every checkpoint: raw + derived parameters, input
                                          percentiles, saturation reach, sampled curves, moved, shape
  results/                                written only by aggregate(): runs_summary.csv, census_summary.csv, figures/

A run counts as finished only when DONE exists (written last). start() wipes a half-written run.
v2 (16 Dec 2026): run folders end in the run id, so two configs can never share a folder (v1 folders 'seed<k>' let the
learning-rate check's practice runs collide); migrate_v1() renames v1 folders; aggregate() takes the current grid's run ids;
supersede() moves finished runs that are no longer in the grid to superseded/ (kept, never deleted).
v6 (17 Dec 2026): ID field fw_fit for the cross-fitted fourwave future term.
"""
import os, json, hashlib, shutil, time, platform, subprocess, glob, csv
import numpy as np, torch, torch.nn.functional as F
import agrnu_census as G

ID_FIELDS = ('task', 'act', 'size', 'loss', 'seed', 'steps', 'lr_net', 'lr_shape', 'train_noise', 'retro_K', 'fw_fit')
# fw_fit (v6) is set only in fourwave configs, so every other run id is unchanged; run_id() hashes only the fields present
SCHEMA = 'agrnu-morph-detail/1'

def run_id(cfg):
    key = json.dumps({k: cfg[k] for k in ID_FIELDS if k in cfg}, sort_keys=True)
    return hashlib.sha1(key.encode()).hexdigest()[:12]

def rel(cfg):
    return os.path.join(cfg['task'], cfg['act'], str(cfg['size']), cfg['loss'], f"seed{cfg['seed']}_{run_id(cfg)}")

def init_root(root):
    for d in ('code', 'env', 'runs', 'private', 'results/figures'): os.makedirs(os.path.join(root, d), exist_ok=True)
    readme = os.path.join(root, 'private', 'README.md')
    if not os.path.exists(readme):
        open(readme, 'w').write(f"# private/ (never released)\nOne detail.json per run, schema {SCHEMA}: see morph_runs.unit_detail for fields.\n")

def snapshot_code(root, files):
    """copy the code files into code/<hash>/ (one folder per code version) and return the hash"""
    h = hashlib.sha1()
    for f in sorted(files): h.update(os.path.basename(f).encode()); h.update(open(f, 'rb').read().replace(b'\r\n', b'\n'))  # same hash on Windows
    code_hash = h.hexdigest()[:12]; dst = os.path.join(root, 'code', code_hash); os.makedirs(dst, exist_ok=True)
    for f in files: shutil.copy(f, os.path.join(dst, os.path.basename(f)))
    return code_hash

def session_env(root):
    info = dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), python=platform.python_version(), torch=torch.__version__,
                cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    import sys
    try: info['pip_freeze'] = subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True, timeout=120).stdout.splitlines()
    except Exception as e: info['pip_freeze'] = f'unavailable: {e}'
    path = os.path.join(root, 'env', f"session_{time.strftime('%Y%m%d_%H%M%S')}.json"); json.dump(info, open(path, 'w'), indent=1)
    return path

def write_manifest(root, cfgs):
    path = os.path.join(root, 'manifest.csv'); fields = ['run_id', 'path'] + list(ID_FIELDS) + ['status']
    rels = [rel(c) for c in cfgs]; assert len(set(rels)) == len(rels), 'two configs map to the same run folder'
    old = {}                                                      # the manifest lists exactly the current grid
    for c in cfgs:
        rid = run_id(c); d = os.path.join(root, 'runs', rel(c))
        st = 'done' if os.path.exists(os.path.join(d, 'DONE')) else 'failed' if os.path.exists(os.path.join(d, 'FAILED')) else 'pending'
        old[rid] = {**{k: c.get(k, '') for k in ID_FIELDS}, 'run_id': rid, 'path': rel(c), 'status': st}
    tmp = path + '.tmp'
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(old.values())
    os.replace(tmp, path)                                         # atomic: two notebooks may share the folder
    return path

def migrate_v1(root):
    """rename v1 run folders 'seed<k>' to 'seed<k>_<run_id>' (run id read from their config.json), in runs/ and private/"""
    moved = 0
    for cfgp in glob.glob(os.path.join(root, 'runs', '*', '*', '*', '*', 'seed*', 'config.json')):
        d = os.path.dirname(cfgp); base = os.path.basename(d)
        if '_' in base: continue
        rid = json.load(open(cfgp))['run_id']; new = d + '_' + rid
        pd_old = d.replace(os.path.join(root, 'runs'), os.path.join(root, 'private'), 1); pd_new = pd_old + '_' + rid
        os.rename(d, new); moved += 1
        if os.path.isdir(pd_old): os.rename(pd_old, pd_new)
    return moved

def supersede(root, keep_ids):
    """move run folders whose run id is not in keep_ids to superseded/ (runs and private); nothing is deleted"""
    moved = 0
    for cfgp in glob.glob(os.path.join(root, 'runs', '*', '*', '*', '*', 'seed*', 'config.json')):
        d = os.path.dirname(cfgp); rid = json.load(open(cfgp)).get('run_id')
        if rid in keep_ids: continue
        r = os.path.relpath(d, os.path.join(root, 'runs'))
        for top in ('runs', 'private'):
            src = os.path.join(root, top, r)
            if os.path.isdir(src):
                dst = os.path.join(root, 'superseded', top, r); os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.move(src, dst)
        moved += 1
    return moved

class Run:
    def __init__(self, root, cfg, code_hash):
        self.cfg = {**cfg, 'run_id': run_id(cfg), 'code_hash': code_hash}
        self.dir = os.path.join(root, 'runs', rel(cfg)); self.pdir = os.path.join(root, 'private', rel(cfg)); self.detail = []
    def is_done(self): return os.path.exists(os.path.join(self.dir, 'DONE'))
    def is_failed(self): return os.path.exists(os.path.join(self.dir, 'FAILED'))
    def fail(self, text):
        os.makedirs(self.dir, exist_ok=True); open(os.path.join(self.dir, 'FAILED'), 'w').write(text)
    def start(self):
        for d in (self.dir, self.pdir):
            if os.path.exists(d): shutil.rmtree(d)
            os.makedirs(d)
        os.makedirs(os.path.join(self.dir, 'ckpt'))
        json.dump(self.cfg, open(os.path.join(self.dir, 'config.json'), 'w'), indent=1)
    def log(self, step, **metrics):
        with open(os.path.join(self.dir, 'log.jsonl'), 'a') as f: f.write(json.dumps({'step': step, **metrics}) + '\n')
    def checkpoint(self, model, step, units, final=False):
        """units: list of (group, head, unit, params, z_samples) for every AGRNU unit at this checkpoint"""
        torch.save(model.state_dict(), os.path.join(self.dir, 'ckpt', 'final.pt' if final else f'step_{step:07d}.pt'))
        rows = [dict(step=step, group=g, head=h, unit=u, **G.classify(p, z)) for g, h, u, p, z in units]
        self.detail.append(dict(step=step, final=final, units=[unit_detail(g, h, u, p, z) for g, h, u, p, z in units]))
        return rows
    def finish(self, eval_dict, census_rows):
        json.dump(eval_dict, open(os.path.join(self.dir, 'eval.json'), 'w'), indent=1)
        fields = list(census_rows[0]) if census_rows else ['step', 'group', 'head', 'unit', 'used_lo', 'used_hi', 'moved', 'shape', 'shape_any']
        with open(os.path.join(self.dir, 'census.csv'), 'w', newline='') as f:      # header only for static activations
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(census_rows)
        json.dump(dict(schema=SCHEMA, run_id=self.cfg['run_id'], config=self.cfg, checkpoints=self.detail),
                  open(os.path.join(self.pdir, 'detail.json'), 'w'))
        open(os.path.join(self.dir, 'DONE'), 'w').close()

def _r(x, n=4): return [round(float(v), n) for v in np.atleast_1d(x)]

def unit_detail(group, head, unit, params, z, npts=17):
    """private record of one unit: raw parameters, derived quantities, inputs, curves, census"""
    p = {k: float(params[k]) for k in G.NAMES}; z = np.asarray(z)
    c = float(F.softplus(torch.tensor(p['c_raw']))); pct = np.percentile(z, [1, 5, 25, 50, 75, 95, 99])
    lo, hi = pct[1], pct[5]; tt = lambda v: {k: torch.tensor(val) for k, val in v.items()}
    with torch.no_grad():
        zu = torch.linspace(float(lo), float(hi), npts); zg = torch.linspace(-4, 4, npts)
        cu, cg = G.agrnu_curve(zu, **tt(p)).numpy(), G.agrnu_curve(zg, **tt(p)).numpy()
    cls = G.classify(p, z)
    return dict(group=group, head=head, unit=unit, params=_r(list(p.values()), 5),
                derived=dict(c=round(c, 5), threshold=round(float(F.softplus(torch.tensor(p['tau']))), 5),
                             slope=round(float(F.softplus(torch.tensor(p['p']))), 5),
                             arm_limit_pos=round(p['gain'] + np.sign(p['a']) * c, 5), arm_limit_neg=round(float(np.sign(p['a']) * c), 5),
                             reach=round(float(max(abs(lo), abs(hi)) * abs(p['gamma']) / c), 5)),
                z_pct_1_5_25_50_75_95_99=_r(pct), curve_used=_r(cu), curve_grid_m4_4=_r(cg),
                moved=round(cls['moved'], 5), shape=cls['shape'], shape_any=cls['shape_any'])

def aggregate(root, run_ids=None):
    """results/runs_summary.csv (one row per finished run of the grid: run_ids) and results/census_summary.csv"""
    runs, cen = [], []
    for done in glob.glob(os.path.join(root, 'runs', '**', 'DONE'), recursive=True):
        d = os.path.dirname(done); cfg = json.load(open(os.path.join(d, 'config.json'))); ev = json.load(open(os.path.join(d, 'eval.json')))
        if run_ids is not None and cfg.get('run_id') not in run_ids: continue
        rows = list(csv.DictReader(open(os.path.join(d, 'census.csv'))))
        fin = [r for r in rows if int(r['step']) == max(int(r['step']) for r in rows)] if rows else []
        row = {k: cfg.get(k) for k in ('run_id', 'code_hash', 'block', 'width') + ID_FIELDS}
        row.update({k: v for k, v in ev.items() if isinstance(v, (int, float))})
        for g in sorted({r['group'] for r in fin}):
            gr = [r for r in fin if r['group'] == g]
            for s in ('unchanged', 'V-rectifier', 'rising', 'bump', 'falling', 'wiggle', 'flat'):
                row[f'{g}|{s}'] = sum(r['shape'] == s for r in gr) / len(gr)
        runs.append(row)
    if not runs: return None
    keys = sorted({k for r in runs for k in r}, key=lambda k: (k not in ('run_id', 'code_hash', 'block', 'width') + ID_FIELDS, k))
    path = os.path.join(root, 'results', 'runs_summary.csv')
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(runs)
    import pandas as pd
    df = pd.read_csv(path); share = [c for c in df.columns if '|' in c]
    if not share: return path
    by = [k for k in ('task', 'act', 'size', 'loss', 'train_noise', 'retro_K') if k in df.columns]
    summ = df.groupby(by, dropna=False)[share].agg(['mean', 'min', 'max']); summ.columns = [f'{a}|{b}' for a, b in summ.columns]
    summ.insert(0, 'n_seeds', df.groupby(by, dropna=False).size()); summ.reset_index().to_csv(os.path.join(root, 'results', 'census_summary.csv'), index=False)
    return path


def units_attn_toy(m, A, n=500, seed=7):
    """(group, head, unit, params, z_samples) for every AGRNU unit of attn_toy.AttnNet"""
    Z = A.unit_inputs(m, n=n, seed=seed); out = []
    for L, act in ((1, m.act1), (2, m.act2)):
        for j in range(m.d): out.append((f'post-layer L{L}', 0, j, {k: getattr(act, k)[j].item() for k in G.NAMES}, Z[f'post {L}'][:, j].numpy()))
    for L, at in ((1, m.att1), (2, m.att2)):
        for w, fm in (('q', at.fq), ('k', at.fk)):
            for h in range(at.H):
                for j in range(at.hd): out.append((f'attention {w} L{L}', h + 1, j, {k: getattr(fm, k)[h, j].item() for k in G.NAMES}, Z[f'{w} {L}'][:, h, j].numpy()))
    return out
