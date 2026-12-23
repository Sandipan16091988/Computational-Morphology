"""agrnu_arch.py: two more architectures for the AGRNU morphology study (21 Dec 2026), trained on the grid's own tasks.

tf    causal transformer: input projection + learned positions, 2 pre-norm blocks (4-head causal softmax attention, then an
      MLP d -> width -> d with one AGRNU unit on each of its hidden units; d = width / 4), final RMS norm. AGRNU sits
      only in the MLPs (census groups 'MLP L1', 'MLP L2'); the attention is plain softmax attention.
      'width' is AGRNU units per layer in all three architectures (SeqNet: neurons per layer; CNN: channels).
tcn   causal 1D CNN: input projection, 6 residual layers of causal convolution (kernel 3, dilations 1, 2, 4, 8, 16, 32, so each
      state sees 127 steps back: every task's whole sequence), one AGRNU unit on each channel after each convolution (census
      groups 'conv1d L1' ... 'conv1d L6'), final RMS norm.
Neither has recurrence. SeqNet (the grid's network) has both recurrence and linear attention, so the three differ as much as
possible: recurrence, attention only, convolution only.

Both have SeqNet's interface: forward(x, noise, g) returns the read-out states (batch, time, width); op is the main read-out
and retro the retrodiction read-out. So the grid's tasks run on them unchanged. Neuron noise (training 0.05; evaluation 0,
0.05, 0.1) is added to every layer's output state except the last, and to the read-out state: two noisy states in the
transformer, as SeqNet adds noise to its two layers' states. AGRNU units have no stage-1 norm, like SeqNet's post-layer units;
the layer's input is RMS-normed before its projection instead (pre-norm).

The tasks are the grid's (tasks.py of code 953ad905442e, not changed): ArchTask(dataset, arch) only swaps the model, so the
data, the main loss, the cause-side term (0.7 x recover the input 4 steps back; fourwave: the past wave on the last 10
states), the evaluation and the census inputs are exactly the grid's.
Run ids: task = '<dataset>__<arch>' (e.g. 'charlm__tf'), so no run here can share an id with a grid run. Arch 'seqnet' keeps
the grid's own task name: it is used for the 5 MNIST traditional-loss runs that complete the grid's 50K reference.
"""
import math
import torch, torch.nn as nn, torch.nn.functional as F
import agrnu_core as AC, tasks as TK

ARCHS = ('tf', 'tcn')
DATASETS = ('charlm', 'fsdd_digit', 'lorenz', 'mnist_rows', 'fourwave')
BASE_CLS = dict(fourwave=('FourWave', ()), charlm=('CharLM', ()), fsdd_digit=('FSDD', ('digit',)), lorenz=('Lorenz', ()),
                mnist_rows=('MNISTRows', ()))
T_LEN = dict(fourwave=TK.T_FW, charlm=TK.CharLM.L, fsdd_digit=TK.T_FS, lorenz=TK.LZ_T, mnist_rows=28)
TF_LAYERS, TF_HEADS, TF_FF = 2, 4, 4
TCN_DILATIONS, TCN_KERNEL = (1, 2, 4, 8, 16, 32), 3
GROUPS = {**{f'blocks.{i}.act': f'MLP L{i + 1}' for i in range(TF_LAYERS)},
          **{f'layers.{i}.act': f'conv1d L{i + 1}' for i in range(len(TCN_DILATIONS))}}
MAIN_GROUPS = dict(seqnet=('post-layer L1', 'post-layer L2'), tf=tuple(f'MLP L{i + 1}' for i in range(TF_LAYERS)),
                   tcn=tuple(f'conv1d L{i + 1}' for i in range(len(TCN_DILATIONS))))   # the units compared across architectures


def _noisy(h, noise, g):
    return h + noise * torch.randn(h.shape, generator=g, device=h.device) if noise else h


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__(); self.weight = nn.Parameter(torch.ones(d))
    def forward(self, x): return AC.rms_norm(x, -1) * self.weight


def _act2d(act, z):
    """apply an activation over the last dimension of (B, T, n): AGRNU sees (B*T, n), so the census reads it like SeqNet's units"""
    B, T, n = z.shape
    return act(z.reshape(B * T, n)).reshape(B, T, n)


class Block(nn.Module):
    """pre-norm transformer block: causal softmax attention (heads x ceil(d / heads) inner width), then an MLP with the
    activation on each hidden unit"""
    def __init__(self, d, heads, d_ff, act):
        super().__init__(); self.heads, self.hd = heads, -(-d // heads); inner = heads * self.hd
        self.n1, self.qkv, self.proj = RMSNorm(d), nn.Linear(d, 3 * inner), nn.Linear(inner, d)
        self.n2, self.fc1, self.fc2 = RMSNorm(d), nn.Linear(d, d_ff), nn.Linear(d_ff, d)
        self.act = AC.make_act(act, (d_ff,))
    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.hd)
        att = att.masked_fill(torch.ones(T, T, dtype=torch.bool, device=x.device).triu(1), float('-inf')).softmax(-1)
        x = x + self.proj((att @ v).transpose(1, 2).reshape(B, T, self.heads * self.hd))
        return x + self.fc2(_act2d(self.act, self.fc1(self.n2(x))))


def tf_dims(width, ff=TF_FF):
    """the transformer's width is its AGRNU units per layer (MLP hidden units), as SeqNet's and the CNN's width is units per
    layer; its model width is width / 4, rounded. Returns (model width, MLP hidden units)"""
    return max(8, round(width / ff)), width


class TfNet(nn.Module):
    def __init__(self, d_in, width, n_op, act, T, n_retro=0, layers=TF_LAYERS, heads=TF_HEADS):
        super().__init__(); d, d_ff = tf_dims(width); self.d, self.d_ff = d, d_ff
        self.inp, self.pos = nn.Linear(d_in, d), nn.Parameter(0.02 * torch.randn(T, d))
        self.blocks = nn.ModuleList([Block(d, heads, d_ff, act) for _ in range(layers)])
        self.norm, self.op = RMSNorm(d), nn.Linear(d, n_op)
        self.retro = nn.Linear(d, n_retro) if n_retro else None
    def forward(self, x, noise=0.0, g=None):
        h = self.inp(x) + self.pos[:x.shape[1]]
        for i, b in enumerate(self.blocks):
            h = b(h)
            if i < len(self.blocks) - 1: h = _noisy(h, noise, g)
        return _noisy(self.norm(h), noise, g)


class TcnLayer(nn.Module):
    """pre-norm residual layer: causal dilated convolution, then the activation on each channel"""
    def __init__(self, C, dilation, act, k=TCN_KERNEL):
        super().__init__(); self.pad = (k - 1) * dilation
        self.norm, self.conv, self.act = RMSNorm(C), nn.Conv1d(C, C, k, dilation=dilation), AC.make_act(act, (C,))
    def forward(self, x):                                                  # x: (B, T, C)
        z = self.conv(F.pad(self.norm(x).transpose(1, 2), (self.pad, 0))).transpose(1, 2)   # left padding only: causal
        return x + _act2d(self.act, z)


class TcnNet(nn.Module):
    def __init__(self, d_in, C, n_op, act, n_retro=0, dilations=TCN_DILATIONS):
        super().__init__(); self.d = C
        self.inp = nn.Linear(d_in, C)
        self.layers = nn.ModuleList([TcnLayer(C, dl, act) for dl in dilations])
        self.norm, self.op = RMSNorm(C), nn.Linear(C, n_op)
        self.retro = nn.Linear(C, n_retro) if n_retro else None
    def forward(self, x, noise=0.0, g=None):
        h = self.inp(x)
        for i, l in enumerate(self.layers):
            h = l(h)
            if i < len(self.layers) - 1: h = _noisy(h, noise, g)
        return _noisy(self.norm(h), noise, g)


_BASE = {}                                                                 # one base task (and one copy of its data) per dataset


def base_task(ds):
    if ds not in _BASE:
        cls, args = BASE_CLS[ds]; _BASE[ds] = dict(task=getattr(TK, cls)(*args), info=None, dev=None)
    return _BASE[ds]


class ArchTask(TK.Task):
    """the grid's task `dataset` with its model replaced by architecture `arch` ('tf', 'tcn', or 'seqnet': the grid's own)"""
    def __init__(self, dataset, arch):
        assert dataset in BASE_CLS and arch in ARCHS + ('seqnet',), (dataset, arch)
        self.dataset, self.arch, self._b = dataset, arch, base_task(dataset)
        b = self._b['task']
        self.name = dataset if arch == 'seqnet' else f'{dataset}__{arch}'
        self.seq, self.losses, self.primary = b.seq, b.losses, b.primary
        self.GROUPS = {**TK.Task.GROUPS, **GROUPS}
    @property
    def base(self): return self._b['task']
    def __getattr__(self, k):                                              # e.g. V (charlm's vocabulary), used by solve_width
        if k.startswith('_') or k in ('dataset', 'arch'): raise AttributeError(k)
        return getattr(self._b['task'], k)
    def load(self, data_dir, fake=False):
        if self._b['info'] is None: self._b['info'] = self.base.load(data_dir, fake=fake)
        return self._b['info']
    def to(self, dev):
        if self._b['dev'] != dev and hasattr(self.base, 'to'): self.base.to(dev); self._b['dev'] = dev
        return self
    def width_candidates(self):
        return {'tf': range(32, 1025, 2), 'tcn': range(4, 257)}.get(self.arch) or self.base.width_candidates()
    def io(self):
        """(inputs per step, main read-out size, retrodiction read-out size): read from the grid's own SeqNet for this task"""
        s = self.base.model(4, 'gelu')
        return s.W1.in_features, s.op.out_features, (s.retro.out_features if s.retro is not None else 0)
    def model(self, width, act):
        if self.arch == 'seqnet': return self.base.model(width, act)
        d_in, n_op, n_retro = self.io()
        if self.arch == 'tf': return TfNet(d_in, width, n_op, act, T_LEN[self.dataset], n_retro)
        return TcnNet(d_in, width, n_op, act, n_retro)
    def train_loss(self, m, g, gn, cfg, dev): return self.base.train_loss(m, g, gn, cfg, dev)
    def evaluate(self, m, cfg, dev): return self.base.evaluate(m, cfg, dev)
    def census_forward(self, m, dev): return self.base.census_forward(m, dev)


def receptive_field(dilations=TCN_DILATIONS, k=TCN_KERNEL): return 1 + (k - 1) * sum(dilations)
