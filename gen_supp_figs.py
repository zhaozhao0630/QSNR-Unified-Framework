import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

os.makedirs('figures', exist_ok=True)

rng = np.random.default_rng(1)


def uniform_quantizer(x, B, Vmax):
    if B <= 0 or np.isinf(B):
        return x
    L = 2**B
    delta = 2 * Vmax / L
    idx = np.floor((x + Vmax) / delta).astype(int)
    idx = np.clip(idx, 0, L - 1)
    return -Vmax + (idx + 0.5) * delta


def compute_qsnr(q, qhat):
    num = np.sum(np.abs(q)**2)
    den = np.sum(np.abs(qhat - q)**2)
    return 10 * np.log10(num / den)


# ============ Fig 1: Q-SNR vs resolution B ============
headroom = 1.2
Vmax = 4.0          # Gaussian 4-sigma loading: sigma=1, Vmax=4
q = rng.standard_normal(200000)

B_vec = np.arange(2, 15)
qsnr = np.array([compute_qsnr(q, uniform_quantizer(q, B, Vmax)) for B in B_vec])

fig, ax = plt.subplots(figsize=(6.4, 4.4))
ax.plot(B_vec, qsnr, 'o-', lw=1.8, mfc='tab:blue', color='tab:blue', label='Measured Q-SNR (Gaussian 4-sigma loading)')
ax.plot(B_vec, 6.02 * B_vec + 1.76, 'k--', lw=1.5, label='Classical SQNR = 6.02B + 1.76 dB (full-scale sinusoid)')
for B, qs in zip(B_vec, qsnr):
    ax.annotate(f'{qs:.1f}', (B, qs), textcoords='offset points', xytext=(0, 7), ha='center', fontsize=8)
ax.set_xlabel('Resolution B (bit)')
ax.set_ylabel('Q-SNR (dB)')
ax.set_title('Q-SNR versus resolution B')
ax.grid(True, ls='--', alpha=0.5)
ax.legend(loc='lower right')
fig.tight_layout()
fig.savefig(os.path.join('figures', 'fig_qsnr_vs_b.png'), dpi=130)
print('saved figures/fig_qsnr_vs_b.png')

# ============ Fig (supplementary): uniform quantizer transfer ============
B = 3
Vmax = 4.0
L = 2**B
delta = 2 * Vmax / L

x = np.linspace(-Vmax * 1.15, Vmax * 1.15, 4000)
xq = uniform_quantizer(x, B, Vmax)

fig, axes = plt.subplots(2, 1, figsize=(6.4, 6.0), sharex=True)

axes[0].plot(x, xq, lw=1.5, color='tab:blue')
axes[0].plot(x, x, 'k:', lw=0.8, alpha=0.5)
axes[0].set_ylabel('Quantized output $\\hat{x}$')
axes[0].set_title(f'Uniform mid-rise quantizer transfer (B={B} bit, L={L} levels)')
axes[0].grid(True, ls='--', alpha=0.5)

e = xq - x
axes[1].plot(x, e, lw=1.2, color='tab:red')
axes[1].set_xlabel('Input $x$')
axes[1].set_ylabel('Quantization error $e = \\hat{x} - x$')
axes[1].set_title('Quantization error (sawtooth)')
axes[1].grid(True, ls='--', alpha=0.5)
axes[1].set_ylim(-delta * 0.75, delta * 0.75)

fig.tight_layout()
fig.savefig(os.path.join('figures', 'fig_quantizer_transfer.png'), dpi=130)
print('saved figures/fig_quantizer_transfer.png')
