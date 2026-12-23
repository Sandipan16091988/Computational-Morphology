"""env_check.py: find the Python environments on this PC and check which one can run the AGRNU grid (PyTorch with CUDA,
torchvision, numpy, pandas). Writes E:\\AGRNUARCHIVE\\env_check.json. Reads only; installs and changes nothing."""
import os, sys, json, glob, subprocess

out = {'idle_python': sys.executable}
home = os.path.expanduser('~')
cands = {sys.executable}
bases = [os.path.join(home, n) for n in ('anaconda3', 'miniconda3', 'miniforge3', 'mambaforge')]
bases += [os.path.join(home, 'AppData', 'Local', n) for n in ('anaconda3', 'miniconda3')]
bases += [r'C:\ProgramData\anaconda3', r'C:\ProgramData\miniconda3', r'C:\anaconda3', r'C:\miniconda3', r'D:\anaconda3', r'E:\anaconda3']
for base in bases:
    for py in [os.path.join(base, 'python.exe')] + glob.glob(os.path.join(base, 'envs', '*', 'python.exe')):
        if os.path.exists(py): cands.add(py)
try:
    p = subprocess.run('conda env list --json', capture_output=True, text=True, shell=True, timeout=120)
    for e in json.loads(p.stdout).get('envs', []):
        py = os.path.join(e, 'python.exe')
        if os.path.exists(py): cands.add(py)
except Exception as e:
    out['conda_error'] = f'{type(e).__name__}: {e}'
try:
    for line in subprocess.run(['where', 'python'], capture_output=True, text=True, timeout=60).stdout.splitlines():
        line = line.strip()
        if line.lower().endswith('python.exe') and 'windowsapps' not in line.lower(): cands.add(line)
except Exception as e:
    out['where_error'] = f'{type(e).__name__}: {e}'

PROBE = r'''
import json, sys
r = {'exe': sys.executable, 'version': sys.version.split()[0]}
for m in ('torch', 'torchvision', 'numpy', 'pandas', 'notebook', 'jupyterlab', 'ipykernel'):
    try:
        mod = __import__(m); r[m] = getattr(mod, '__version__', 'ok')
    except Exception as e:
        r[m] = 'MISSING'
try:
    import torch
    r['cuda'] = torch.cuda.is_available(); r['cuda_version'] = torch.version.cuda
    if r['cuda']:
        r['gpu'] = torch.cuda.get_device_name(0); r['gpu_mem_gb'] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)
        x = torch.randn(256, 256, device='cuda'); r['cuda_matmul_ok'] = bool(torch.isfinite(x @ x).all())
except Exception as e:
    r['torch_error'] = f'{type(e).__name__}: {e}'
print(json.dumps(r))
'''
res = []
for py in sorted(cands):
    try:
        p = subprocess.run([py, '-c', PROBE], capture_output=True, text=True, timeout=300)
        lines = p.stdout.strip().splitlines()
        res.append(json.loads(lines[-1]) if lines else {'exe': py, 'error': p.stderr[-800:]})
    except Exception as e:
        res.append({'exe': py, 'error': f'{type(e).__name__}: {e}'})
out['pythons'] = res
json.dump(out, open(r'E:\AGRNUARCHIVE\env_check.json', 'w'), indent=1)
print('done: E:\\AGRNUARCHIVE\\env_check.json')
