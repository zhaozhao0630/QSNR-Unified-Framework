import os
import time
import json
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from models.cnn_4layer import QuantCNN, real_quant
from utils.common import (load_data, evaluate, flat_params, make_fixed_batch,
                          landscape, sharpness, sample_points)

parser = argparse.ArgumentParser()
parser.add_argument('--seed', type=int, default=0, help='random seed (run with 0/1/2 for multi-seed)')
args = parser.parse_args()

torch.manual_seed(args.seed)
np.random.seed(args.seed)
torch.set_num_threads(16)
DEVICE = 'cpu'

os.makedirs('figures', exist_ok=True)
os.makedirs('results', exist_ok=True)

# ============ Configuration ============
NUM_EPOCHS = 15
BATCH = 128
LR = 0.05
MOMENTUM = 0.9
WD = 5e-4
BIT_WIDTHS = [32, 8, 6, 5, 4, 3, 2]
NUM_CLASSES = 10
IN_CH = 1


# ============ Q-SNR ============
def measure_qsnr(num_bits, n=200000):
    if num_bits >= 32:
        return float('inf')
    q = torch.randn(n)
    qhat = real_quant(q, num_bits)
    return float(10 * torch.log10((q**2).sum() / ((qhat - q)**2).sum()))


# ============ Training ============
def train_model(num_bits, train_loader, test_loader):
    model = QuantCNN(num_bits).to(DEVICE)
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, NUM_EPOCHS)
    hist = dict(train_acc=[], test_acc=[], train_loss=[], test_loss=[], grad_norm=[], grad_var=[])
    for ep in range(NUM_EPOCHS):
        model.train()
        correct = total = 0
        loss_sum = 0.0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            out = model(x)
            loss = F.cross_entropy(out, y)
            loss.backward()
            g = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
            hist['grad_norm'].append(g.norm().item())
            hist['grad_var'].append(g.var().item())
            opt.step()
            correct += (out.argmax(1) == y).sum().item()
            total += y.numel()
            loss_sum += loss.item() * y.numel()
        sched.step()
        hist['train_acc'].append(correct / total)
        hist['train_loss'].append(loss_sum / total)
        ta, tl = evaluate(model, test_loader)
        hist['test_acc'].append(ta)
        hist['test_loss'].append(tl)
        print(f'  bits={num_bits:2d} epoch {ep+1:2d}/{NUM_EPOCHS}  train_acc={hist["train_acc"][-1]:.4f} test_acc={hist["test_acc"][-1]:.4f}')
    return model, hist


# ============ Main ============
train_loader, test_loader = load_data(batch_size=BATCH)
fx, fy = make_fixed_batch(test_loader, 1024)

qsnr = {nb: measure_qsnr(nb) for nb in BIT_WIDTHS}
print('Q-SNR (dB):', {nb: (round(qsnr[nb], 2) if np.isfinite(qsnr[nb]) else 'Inf') for nb in BIT_WIDTHS})

results = {}
for nb in BIT_WIDTHS:
    print(f'\n===== Training {nb}-bit model =====')
    t0 = time.time()
    model, hist = train_model(nb, train_loader, test_loader)
    hist['time'] = time.time() - t0
    results[nb] = dict(model=model, hist=hist)


def plot_qsnr(nb):
    return 80.0 if np.isinf(qsnr[nb]) else qsnr[nb]


xs = [plot_qsnr(nb) for nb in BIT_WIDTHS]
gaps = [results[nb]['hist']['train_acc'][-1] - results[nb]['hist']['test_acc'][-1] for nb in BIT_WIDTHS]
grad_var = [np.var(results[nb]['hist']['grad_norm']) for nb in BIT_WIDTHS]
train_acc = [results[nb]['hist']['train_acc'][-1] for nb in BIT_WIDTHS]
test_acc = [results[nb]['hist']['test_acc'][-1] for nb in BIT_WIDTHS]

# ---- Fig. 1: learning curves ----
colors = plt.cm.viridis(np.linspace(0, 1, len(BIT_WIDTHS)))
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for i, nb in enumerate(BIT_WIDTHS):
    h = results[nb]['hist']
    ax[0].plot(h['train_acc'], color=colors[i], label=f'{nb}-bit', lw=1.5)
    ax[1].plot(h['test_acc'], color=colors[i], label=f'{nb}-bit', lw=1.5)
ax[0].set_xlabel('Epoch'); ax[0].set_ylabel('Train acc'); ax[0].set_title('Training accuracy'); ax[0].grid(True); ax[0].legend(fontsize=8)
ax[1].set_xlabel('Epoch'); ax[1].set_ylabel('Test acc'); ax[1].set_title('Test accuracy'); ax[1].grid(True); ax[1].legend(fontsize=8)
fig.suptitle('Learning curves (QAT on FashionMNIST)')
fig.tight_layout(); fig.savefig(os.path.join('figures', 'qat_learning_curves.png'), dpi=110)

# ---- Fig. 2: generalization gap vs Q-SNR ----
fig, ax = plt.subplots(figsize=(6, 4.3))
ax.plot(xs, gaps, 'o-', lw=1.5, color='tab:blue')
for i, nb in enumerate(BIT_WIDTHS):
    ax.annotate(f'{nb}-bit', (xs[i], gaps[i]), textcoords='offset points', xytext=(0, 8), ha='center')
ax.set_xlabel('Q-SNR (dB)'); ax.set_ylabel('Generalization gap (train - test acc)')
ax.set_title('Generalization gap vs Q-SNR (lower = better regularization)')
ax.grid(True)
fig.tight_layout(); fig.savefig(os.path.join('figures', 'qat_gap_vs_qsnr.png'), dpi=110)

# ---- Fig. 3: gradient variance vs Q-SNR ----
fig, ax = plt.subplots(figsize=(6, 4.3))
ax.plot(xs, grad_var, 'o-', lw=1.5, color='tab:red')
for i, nb in enumerate(BIT_WIDTHS):
    ax.annotate(f'{nb}-bit', (xs[i], grad_var[i]), textcoords='offset points', xytext=(0, 8), ha='center')
ax.set_xlabel('Q-SNR (dB)'); ax.set_ylabel('Variance of gradient norm')
ax.set_title('Gradient variance vs Q-SNR (optimization stability)')
ax.set_yscale('log'); ax.grid(True)
fig.tight_layout(); fig.savefig(os.path.join('figures', 'qat_gradvar_vs_qsnr.png'), dpi=110)

# ---- Fig. 4: accuracy vs Q-SNR ----
fig, ax = plt.subplots(figsize=(6, 4.3))
ax.plot(xs, train_acc, 's-', lw=1.5, label='Train acc')
ax.plot(xs, test_acc, 'o-', lw=1.5, label='Test acc')
for i, nb in enumerate(BIT_WIDTHS):
    ax.annotate(f'{nb}-bit', (xs[i], test_acc[i]), textcoords='offset points', xytext=(0, 8), ha='center', fontsize=8)
ax.set_xlabel('Q-SNR (dB)'); ax.set_ylabel('Accuracy')
ax.set_title('Train/Test accuracy vs Q-SNR'); ax.grid(True); ax.legend()
fig.tight_layout(); fig.savefig(os.path.join('figures', 'qat_acc_vs_qsnr.png'), dpi=110)

# ---- Fig. 5: loss landscape (32 vs 4) ----
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, nb in zip(axes, [32, 4]):
    m = results[nb]['model']
    bp = flat_params(m)
    L = landscape(m, bp, fx, fy, grid=21)
    c = ax.contourf(np.linspace(-1, 1, 21), np.linspace(-1, 1, 21), L, levels=30, cmap='viridis')
    ax.set_title(f'{nb}-bit loss landscape'); ax.set_xlabel('direction 1'); ax.set_ylabel('direction 2')
    fig.colorbar(c, ax=ax)
fig.suptitle('2D loss landscape (random directions)')
fig.tight_layout(); fig.savefig(os.path.join('figures', 'qat_landscape.png'), dpi=110)

# ---- Fig. 6: sharpness vs Q-SNR ----
flat = {nb: sharpness(results[nb]['model'], fx, fy) for nb in BIT_WIDTHS}
flat_vals = [flat[nb] for nb in BIT_WIDTHS]
print('\nSharpness (loss increase under perturbation):', {nb: round(flat[nb], 4) for nb in BIT_WIDTHS})
fig, ax = plt.subplots(figsize=(6, 4.3))
ax.plot(xs, flat_vals, 'o-', lw=1.5, color='tab:green')
for i, nb in enumerate(BIT_WIDTHS):
    ax.annotate(f'{nb}-bit', (xs[i], flat_vals[i]), textcoords='offset points', xytext=(0, 8), ha='center')
ax.set_xlabel('Q-SNR (dB)'); ax.set_ylabel('Sharpness (loss increase under perturbation)')
ax.set_title('Sharpness vs Q-SNR (lower = flatter minimum)')
ax.grid(True)
fig.tight_layout(); fig.savefig(os.path.join('figures', 'qat_flatness_vs_qsnr.png'), dpi=110)

# ---- Fig. 7: t-SNE (32 vs 4) ----
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, nb in zip(axes, [32, 4]):
    m = results[nb]['model']
    bp = flat_params(m)
    pts, ls = sample_points(m, bp, fx, fy, n=250)
    Xp = PCA(n_components=30).fit_transform(pts)
    Xt = TSNE(n_components=2, init='pca', random_state=0, perplexity=30).fit_transform(Xp)
    sc = ax.scatter(Xt[:, 0], Xt[:, 1], c=ls, cmap='viridis', s=14)
    ax.set_title(f'{nb}-bit t-SNE loss surface'); ax.set_xlabel('t-SNE 1'); ax.set_ylabel('t-SNE 2')
    fig.colorbar(sc, ax=ax)
fig.suptitle('t-SNE projection of loss surface')
fig.tight_layout(); fig.savefig(os.path.join('figures', 'qat_tsne.png'), dpi=110)

# ============ Summary ============
print('\n===== Results summary =====')
for nb in BIT_WIDTHS:
    h = results[nb]['hist']
    qs = round(qsnr[nb], 2) if np.isfinite(qsnr[nb]) else 'Inf'
    print(f'{nb:2d}-bit (Q-SNR={qs} dB): train={h["train_acc"][-1]:.4f} test={h["test_acc"][-1]:.4f} '
          f'gap={gaps[BIT_WIDTHS.index(nb)]:.4f} gradVar={grad_var[BIT_WIDTHS.index(nb)]:.3e} time={h["time"]:.0f}s')
print('Figures saved to figures/: qat_learning_curves/gap_vs_qsnr/gradvar_vs_qsnr/acc_vs_qsnr/landscape/flatness_vs_qsnr/tsne.png')

summary = {
    'seed': args.seed,
    'bit_widths': BIT_WIDTHS,
    'qsnr_db': [None if np.isinf(qsnr[nb]) else qsnr[nb] for nb in BIT_WIDTHS],
    'train_acc': [float(v) for v in train_acc],
    'test_acc': [float(v) for v in test_acc],
    'gap': [float(v) for v in gaps],
    'grad_var': [float(v) for v in grad_var],
    'sharpness': [float(v) for v in flat_vals],
}
with open(os.path.join('results', f'qat_seed{args.seed}.json'), 'w') as f:
    json.dump(summary, f, indent=2)
print(f'Results saved to results/qat_seed{args.seed}.json')
