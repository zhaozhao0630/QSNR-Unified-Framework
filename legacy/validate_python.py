import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from math import erfc as _erfc
erfc = np.vectorize(_erfc)

rng = np.random.default_rng(1)

# ---- 1. parameters (mirror MATLAB) ----
M = 16
k = int(np.log2(M))
Rs = 10e6
fs = 2 * Rs
Nbits = 1_000_000
EbN0_dB = np.arange(0, 21, 2)
headroom = 1.2
B_dac = 8
B_adc = 8

# ---- 2. QAM constellation ----
def qammod_constellation(M):
    n = int(np.sqrt(M))
    a = np.arange(-(n-1), n, 2)
    I, Q = np.meshgrid(a, a)
    const = (I + 1j*Q).ravel()
    const = const / np.sqrt(np.mean(np.abs(const)**2))
    return const

const = qammod_constellation(M)
peak = np.max(np.abs(const.real))
Vmax_dac = peak * headroom
Vmax_adc = peak * headroom

def qfunc(x):
    return 0.5 * erfc(x / np.sqrt(2))

EsN0_dB = EbN0_dB + 10*np.log10(k)
theo_ber = (4/k)*(1-1/np.sqrt(M))*qfunc(np.sqrt(3*k/(M-1) * 10**(EsN0_dB/10)))

test_gauss = (Vmax_adc/4) * rng.standard_normal(100000)

# ---- quantizer ----
def uniform_quantizer(x, B, Vmax):
    if B <= 0 or np.isinf(B):
        return x
    L = 2**B
    delta = 2*Vmax/L
    def q(v):
        idx = np.floor((v + Vmax)/delta).astype(int)
        idx = np.clip(idx, 0, L-1)
        return -Vmax + (idx + 0.5)*delta
    if np.isrealobj(x):
        return q(x)
    return q(x.real) + 1j*q(x.imag)

def compute_qsnr(q, qhat):
    num = np.sum(np.abs(q)**2)
    den = np.sum(np.abs(qhat - q)**2)
    return 10*np.log10(num/den)

# ---- 3. TX + DAC quant ----
def qammod_bits(bits, const):
    nbits = int(np.log2(len(const)))
    sym_per = len(bits)//nbits
    b = bits.reshape(sym_per, nbits)
    idx = np.zeros(sym_per, dtype=int)
    for j in range(nbits):
        idx = idx ^ (b[:, j] << (nbits-1-j))
    nat = idx
    shift = 1
    while shift < nbits:
        nat = nat ^ (nat >> shift)
        shift <<= 1
    return const[nat]

bits = rng.integers(0, 2, Nbits)
sym = qammod_bits(bits, const)
tx = uniform_quantizer(sym, B_dac, Vmax_dac)
qsnr_dac = compute_qsnr(test_gauss, uniform_quantizer(test_gauss, B_dac, Vmax_dac))
print(f"DAC quantizer intrinsic Q-SNR (B={B_dac}): {qsnr_dac:.2f} dB")

# ---- 4. BER vs EbN0 for different ADC B ----
def qamdemod_bits(sym, const):
    nbits = int(np.log2(len(const)))
    d = np.abs(sym[:, None] - const[None, :])
    nat = np.argmin(d, axis=1)
    gray = nat ^ (nat >> 1)
    out = np.zeros((len(sym), nbits), dtype=np.int64)
    for j in range(nbits):
        out[:, nbits-1-j] = (gray >> j) & 1
    return out.ravel()

B_adc_vec = [4, 6, 8]
ber = np.zeros((len(B_adc_vec), len(EbN0_dB)))
for bi, Badc in enumerate(B_adc_vec):
    for i, ebn0 in enumerate(EbN0_dB):
        N0 = 1 / (k * 10**(ebn0/10))
        noise = np.sqrt(N0/2)*(rng.standard_normal(tx.shape) + 1j*rng.standard_normal(tx.shape))
        rx = tx + noise
        rq = uniform_quantizer(rx, Badc, Vmax_adc)
        rx_bits = qamdemod_bits(rq, const)
        ber[bi, i] = np.sum(rx_bits != bits)/Nbits

# ---- 5. throughput ----
Lframe = 1024
FER = 1 - (1-ber)**Lframe
Rb = Rs*k
throughput = Rb*(1-FER)

# ---- 6. power ----
FOM_adc = 100e-15
FOM_dac = 50e-15
P_rf = 5e-3
P_adc = FOM_adc*fs*2**B_adc
P_dac = FOM_dac*fs*2**B_dac
P_tot = P_adc + P_dac + P_rf
print(f"P_adc={P_adc*1e3:.3f} mW, P_dac={P_dac*1e3:.3f} mW, P_rf={P_rf*1e3:.1f} mW, P_tot={P_tot*1e3:.3f} mW")

# ---- 7. pareto ----
B_vec = np.arange(2, 15)
QSNR_vec = np.zeros(len(B_vec))
Ptot_vec = np.zeros(len(B_vec))
for j, B in enumerate(B_vec):
    tq = uniform_quantizer(test_gauss, B, Vmax_adc)
    QSNR_vec[j] = compute_qsnr(test_gauss, tq)
    Ptot_vec[j] = FOM_adc*fs*2**B + FOM_dac*fs*2**B + P_rf

is_pareto = np.ones(len(B_vec), dtype=bool)
for i in range(len(B_vec)):
    for j in range(len(B_vec)):
        if i != j and Ptot_vec[j] <= Ptot_vec[i] and QSNR_vec[j] >= QSNR_vec[i] and \
           (Ptot_vec[j] < Ptot_vec[i] or QSNR_vec[j] > QSNR_vec[i]):
            is_pareto[i] = False
            break

EE = QSNR_vec/(Ptot_vec*1e3)
idx_opt = int(np.argmax(EE))
B_opt = B_vec[idx_opt]

print("\n=== Q-SNR vs B (Gaussian test, monotonic) ===")
for B, q, p in zip(B_vec, QSNR_vec, Ptot_vec):
    print(f"  B={B:2d}: Q-SNR={q:6.2f} dB, P_tot={p*1e3:7.3f} mW, EE={q/(p*1e3):6.3f} dB/mW")

print(f"\nPareto-optimal widths: {B_vec[is_pareto].tolist()}")
print(f"Energy-optimal: B={B_opt}, Q-SNR={QSNR_vec[idx_opt]:.1f} dB, P_tot={Ptot_vec[idx_opt]*1e3:.2f} mW, EE={EE[idx_opt]:.3f} dB/mW")

# ---- 8. plots ----
markers = ['o', 's', '^']
fig1, ax = plt.subplots(figsize=(6.2, 4.5))
ax.semilogy(EbN0_dB, theo_ber, 'k--', lw=1.5, label='Theory (no quant)')
for bi in range(len(B_adc_vec)):
    ax.semilogy(EbN0_dB, ber[bi], '-'+markers[bi], lw=1.2, label=f'ADC B={B_adc_vec[bi]} bit')
ax.set_xlabel('Eb/N0 (dB)'); ax.set_ylabel('BER'); ax.grid(True)
ax.set_title(f'{M}-QAM BER with DAC/ADC quantization'); ax.legend(loc='lower left')
fig1.savefig('fig_ber.png', dpi=110)

fig2, ax = plt.subplots(figsize=(6.2, 4.5))
for bi in range(len(B_adc_vec)):
    ax.plot(EbN0_dB, throughput[bi]/1e6, '-'+markers[bi], lw=1.2, label=f'ADC B={B_adc_vec[bi]} bit')
ax.set_xlabel('Eb/N0 (dB)'); ax.set_ylabel('Effective throughput (Mbps)'); ax.grid(True)
ax.set_title('Throughput vs Eb/N0 (frame 1024 bit, selective repeat)'); ax.legend(loc='lower right')
fig2.savefig('fig_throughput.png', dpi=110)

fig3, ax = plt.subplots(figsize=(6.2, 4.5))
ax.plot(Ptot_vec*1e3, QSNR_vec, 'bo', mfc='b', label='design points')
ax.plot(Ptot_vec[is_pareto]*1e3, QSNR_vec[is_pareto], 'r-s', lw=1.5, mfc='r', label='Pareto front')
ax.plot(Ptot_vec[idx_opt]*1e3, QSNR_vec[idx_opt], 'gp', ms=14, mfc='g', label=f'optimal B={B_opt}')
for j in range(len(B_vec)):
    ax.text(Ptot_vec[j]*1e3, QSNR_vec[j]+0.8, f'B={B_vec[j]}', ha='center', fontsize=8)
ax.set_xlabel('Total power P_tot (mW)'); ax.set_ylabel('Q-SNR (dB)'); ax.grid(True)
ax.set_title('Pareto: Q-SNR vs Power'); ax.legend(loc='lower right')
fig3.savefig('fig_pareto.png', dpi=110)

fig4, ax = plt.subplots(figsize=(6.2, 4.5))
ax.plot(B_vec, EE, '-o', lw=1.2)
ax.plot(B_opt, EE[idx_opt], 'rp', ms=14, mfc='r', label=f'optimal B={B_opt}')
ax.set_xlabel('ADC quantization bits B'); ax.set_ylabel('Energy efficiency (dB/mW)'); ax.grid(True)
ax.set_title(f'Energy efficiency vs bits (optimal B={B_opt})'); ax.legend(loc='best')
fig4.savefig('fig_energy.png', dpi=110)

print("\nDone. Figures saved.")
