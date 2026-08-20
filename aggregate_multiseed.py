"""Aggregate results over 3 seeds, compute mean +/- std, print tables and error-bar figures."""
import os
import json
import glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RESULTS = 'results'
FIG = 'figures'
SEEDS = [0, 1, 2]

os.makedirs(FIG, exist_ok=True)


def load_all(prefix):
    allr = []
    for s in SEEDS:
        p = os.path.join(RESULTS, f'{prefix}_seed{s}.json')
        if os.path.exists(p):
            with open(p) as f:
                allr.append(json.load(f))
    return allr


def mean_std(mat):
    mat = np.array(mat, dtype=float)
    m = np.mean(mat, axis=0)
    sd = np.std(mat, axis=0, ddof=1) if mat.shape[0] > 1 else np.zeros_like(m)
    return m, sd


def fmt(m, s, nd=4):
    return f'{m:.{nd}f} ± {s:.{nd}f}'


# ============ QAT ============
qat = load_all('qat')
if qat:
    bw = qat[0]['bit_widths']
    M = {k: np.array([r[k] for r in qat], dtype=float) for k in
         ['train_acc', 'test_acc', 'gap', 'grad_var', 'sharpness']}
    qsnr_arr = np.array([[np.nan if v is None else v for v in r['qsnr_db']] for r in qat], dtype=float)
    qsnr_m = np.nanmean(qsnr_arr, axis=0)
    qsnr_s = np.nanstd(qsnr_arr, axis=0, ddof=1)

    print('\n===== QAT (Table 2) mean ± std over %d seeds =====' % len(qat))
    print('%-6s %-14s %-20s %-20s %-20s %-20s %-20s' % ('B', 'Q-SNR(dB)', 'Train acc', 'Test acc', 'Gap', 'Grad var', 'Sharpness'))
    for i, b in enumerate(bw):
        qs = 'Inf' if np.isnan(qsnr_m[i]) else fmt(qsnr_m[i], qsnr_s[i], 2)
        print('%-6s %-14s %-20s %-20s %-20s %-20s %-20s' % (
            b, qs,
            fmt(M['train_acc'][:, i].mean(), M['train_acc'][:, i].std(ddof=1)),
            fmt(M['test_acc'][:, i].mean(), M['test_acc'][:, i].std(ddof=1)),
            fmt(M['gap'][:, i].mean(), M['gap'][:, i].std(ddof=1)),
            fmt(M['grad_var'][:, i].mean(), M['grad_var'][:, i].std(ddof=1)),
            fmt(M['sharpness'][:, i].mean(), M['sharpness'][:, i].std(ddof=1)),
        ))

    x = np.where(np.isnan(qsnr_m), 80.0, qsnr_m)
    specs = [
        ('gap', 'Generalization gap', 'qat_multiseed_gap.png', False),
        ('grad_var', 'Gradient norm variance', 'qat_multiseed_gradvar.png', True),
        ('test_acc', 'Test accuracy', 'qat_multiseed_acc.png', False),
        ('sharpness', 'Sharpness', 'qat_multiseed_sharpness.png', False),
    ]
    for key, ylab, fname, logy in specs:
        m, sd = mean_std(M[key])
        fig, ax = plt.subplots(figsize=(6, 4.3))
        ax.errorbar(x, m, yerr=sd, fmt='o-', capsize=4, lw=1.5)
        for i, b in enumerate(bw):
            ax.annotate(f'{b}-bit', (x[i], m[i]), textcoords='offset points', xytext=(0, 8), ha='center', fontsize=8)
        ax.set_xlabel('Q-SNR (dB)'); ax.set_ylabel(ylab)
        ax.set_title(f'{ylab} vs Q-SNR (mean ± std over {len(qat)} seeds)')
        ax.grid(True)
        if logy:
            ax.set_yscale('log')
        fig.tight_layout(); fig.savefig(os.path.join(FIG, fname), dpi=110)
        plt.close(fig)

    out = {'bit_widths': bw,
           'qsnr_mean': qsnr_m.tolist(), 'qsnr_std': qsnr_s.tolist(),
           **{k + '_mean': mean_std(M[k])[0].tolist() for k in M},
           **{k + '_std': mean_std(M[k])[1].tolist() for k in M},
           'n_seeds': len(qat)}
    with open(os.path.join(RESULTS, 'qat_aggregated.json'), 'w') as f:
        json.dump(out, f, indent=2)

# ============ Noise ============
noise = load_all('noise')
if noise:
    snr = noise[0]['snr']
    M = {k: np.array([r[k] for r in noise], dtype=float) for k in
         ['train_acc', 'test_acc', 'gap', 'grad_var', 'sharpness']}

    print('\n===== Noise (Table 3) mean ± std over %d seeds =====' % len(noise))
    print('%-12s %-20s %-20s %-20s %-20s %-20s' % ('SNR', 'Train acc', 'Test acc', 'Gap', 'Grad var', 'Sharpness'))
    for i, s in enumerate(snr):
        print('%-12s %-20s %-20s %-20s %-20s %-20s' % (
            s,
            fmt(M['train_acc'][:, i].mean(), M['train_acc'][:, i].std(ddof=1)),
            fmt(M['test_acc'][:, i].mean(), M['test_acc'][:, i].std(ddof=1)),
            fmt(M['gap'][:, i].mean(), M['gap'][:, i].std(ddof=1)),
            fmt(M['grad_var'][:, i].mean(), M['grad_var'][:, i].std(ddof=1)),
            fmt(M['sharpness'][:, i].mean(), M['sharpness'][:, i].std(ddof=1)),
        ))

    x = np.array([100.0 if s == 'no-noise' else float(s.replace('dB', '')) for s in snr])
    specs = [
        ('gap', 'Generalization gap', 'noise_multiseed_gap.png', False),
        ('grad_var', 'Gradient norm variance', 'noise_multiseed_gradvar.png', True),
        ('test_acc', 'Test accuracy', 'noise_multiseed_acc.png', False),
        ('sharpness', 'Sharpness', 'noise_multiseed_sharpness.png', False),
    ]
    for key, ylab, fname, logy in specs:
        m, sd = mean_std(M[key])
        fig, ax = plt.subplots(figsize=(6, 4.3))
        ax.errorbar(x, m, yerr=sd, fmt='o-', capsize=4, lw=1.5)
        for i, s in enumerate(snr):
            ax.annotate(s, (x[i], m[i]), textcoords='offset points', xytext=(0, 8), ha='center', fontsize=8)
        ax.set_xlabel('Weight SNR (dB)'); ax.set_ylabel(ylab)
        ax.set_title(f'{ylab} vs weight SNR (mean ± std over {len(noise)} seeds)')
        ax.grid(True)
        if logy:
            ax.set_yscale('log')
        fig.tight_layout(); fig.savefig(os.path.join(FIG, fname), dpi=110)
        plt.close(fig)

    out = {'snr': snr,
           **{k + '_mean': mean_std(M[k])[0].tolist() for k in M},
           **{k + '_std': mean_std(M[k])[1].tolist() for k in M},
           'n_seeds': len(noise)}
    with open(os.path.join(RESULTS, 'noise_aggregated.json'), 'w') as f:
        json.dump(out, f, indent=2)

print('\naggregation done')
