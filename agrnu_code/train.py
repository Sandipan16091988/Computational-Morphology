"""train.py: one run of the grid, in the morph_runs layout (checkpoints and census at 0, 10, 25, 50, 75, 100 % of training;
75 % from v7, 19 Dec 2026: runs finished before then have no 75 % checkpoint)."""
import math, time, torch, torch.nn as nn
import morph_runs as M, agrnu_core as AC

CKPT_FRACS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)

def cosine(step, steps, lr0, lr1): return lr1 + 0.5 * (lr0 - lr1) * (1 + math.cos(math.pi * step / steps))

def run_one(root, task, cfg, code_hash, dev, log_every=50):
    run = M.Run(root, cfg, code_hash)
    if run.is_done(): return 'skipped', None
    run.start(); t0 = time.time(); torch.manual_seed(cfg['seed'])
    m = task.model(cfg['width'], cfg['act']).to(dev)
    sid = {id(p) for p in AC.shape_params(m)}; shape_p = [p for p in AC.shape_params(m) if p.requires_grad]
    groups = [dict(params=[p for p in m.parameters() if id(p) not in sid], lr=cfg['lr_net'], lr0=cfg['lr_net'], lr1=cfg['lr_net'] * cfg['lr_net_end_frac'])]
    if shape_p: groups.append(dict(params=shape_p, lr=cfg['lr_shape'], lr0=cfg['lr_shape'], lr1=cfg['lr_shape_end']))
    opt = torch.optim.Adam(groups)
    g = torch.Generator().manual_seed(100 + cfg['seed']); gn = torch.Generator(device=dev).manual_seed(200 + cfg['seed'])
    steps = cfg['steps']; ck = sorted({int(round(f * steps)) for f in CKPT_FRACS}); census = []; diverged = None
    for step in range(steps + 1):
        if step in ck: census += run.checkpoint(m, step, task.units(m, dev), final=(step == steps))
        if step == steps: break
        for gr in opt.param_groups: gr['lr'] = cosine(step, steps, gr['lr0'], gr['lr1'])
        loss, logs = task.train_loss(m, g, gn, cfg, dev)
        opt.zero_grad(set_to_none=True); loss.backward(); gnorm = nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if step % log_every == 0 or step == steps - 1:
            lv = loss.item()
            run.log(step, loss=lv, grad_norm=float(gnorm), lr_net=opt.param_groups[0]['lr'], **{k: float(v.detach()) if torch.is_tensor(v) else float(v) for k, v in logs.items()})
            if not math.isfinite(lv):                             # diverged: keep the state, stop training, still evaluate
                diverged = step; census += run.checkpoint(m, step, task.units(m, dev), final=True); break
    m.eval(); ev = task.evaluate(m, cfg, dev); ev.update(train_seconds=time.time() - t0, n_params=AC.n_params(m), diverged_at_step=diverged)
    run.finish(ev, census)
    return 'trained', ev
