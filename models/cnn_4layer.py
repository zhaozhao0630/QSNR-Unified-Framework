"""Four-layer conv net (SmallCNN) and quantization/noise-injection primitives.

Architecture: 4 conv blocks (Conv -> BN -> ReLU) + global-average pooling + linear.
Two variants are provided:

- QuantCNN : quantization-aware training (QAT); weights and activations are symmetrically quantized (STE).
- NoisyCNN : weight-noise injection; Gaussian noise scaled by SNR is added to the weights.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==================== Quantization primitives (QAT) ====================
def fake_quant(x, num_bits):
    """Fake quantization with the straight-through estimator (STE)."""
    if num_bits >= 32:
        return x
    qmax = 2 ** (num_bits - 1) - 1
    scale = x.abs().max() / qmax
    if scale == 0:
        return x
    xq = torch.round(x / scale) * scale
    return x + (xq - x).detach()


def real_quant(x, num_bits):
    """Real quantization (no gradient), used to measure Q-SNR."""
    if num_bits >= 32:
        return x
    qmax = 2 ** (num_bits - 1) - 1
    scale = x.abs().max() / qmax
    if scale == 0:
        return x
    return torch.round(x / scale) * scale


class QuantConv2d(nn.Conv2d):
    def __init__(self, *a, num_bits=32, **k):
        super().__init__(*a, **k)
        self.num_bits = num_bits

    def forward(self, x):
        w = fake_quant(self.weight, self.num_bits)
        return F.conv2d(x, w, self.bias, self.stride, self.padding)


class QuantLinear(nn.Linear):
    def __init__(self, *a, num_bits=32, **k):
        super().__init__(*a, **k)
        self.num_bits = num_bits

    def forward(self, x):
        w = fake_quant(self.weight, self.num_bits)
        return F.linear(x, w, self.bias)


class FakeQuantAct(nn.Module):
    def __init__(self, num_bits=32):
        super().__init__()
        self.num_bits = num_bits

    def forward(self, x):
        return fake_quant(x, self.num_bits)


class QuantCNN(nn.Module):
    """QAT SmallCNN: activation quantization after each ReLU, quantized conv/linear weights."""

    def __init__(self, num_bits, in_ch=1, num_classes=10):
        super().__init__()
        nb = num_bits
        self.features = nn.Sequential(
            QuantConv2d(in_ch, 16, 3, padding=1, bias=False, num_bits=nb), nn.BatchNorm2d(16), nn.ReLU(), FakeQuantAct(nb),
            QuantConv2d(16, 32, 3, stride=2, padding=1, bias=False, num_bits=nb), nn.BatchNorm2d(32), nn.ReLU(), FakeQuantAct(nb),
            QuantConv2d(32, 64, 3, stride=2, padding=1, bias=False, num_bits=nb), nn.BatchNorm2d(64), nn.ReLU(), FakeQuantAct(nb),
            QuantConv2d(64, 128, 3, stride=2, padding=1, bias=False, num_bits=nb), nn.BatchNorm2d(128), nn.ReLU(), FakeQuantAct(nb),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = QuantLinear(128, num_classes, num_bits=nb)

    def forward(self, x):
        x = self.features(x)
        x = self.gap(x).flatten(1)
        return self.fc(x)


# ==================== Weight-noise injection primitives ====================
def weight_noise_std(w, snr_db):
    """Given a weight tensor and a target SNR (dB), return the Gaussian noise std to inject.

    SNR = 10*log10(P_signal / P_noise), with P_signal = mean(w^2) and P_noise = std^2.
    """
    if not np.isfinite(snr_db):
        return 0.0
    p_signal = (w.detach() ** 2).mean()
    if p_signal == 0:
        return 0.0
    return float(torch.sqrt(p_signal / (10 ** (snr_db / 10.0))))


def inject_weight_noise(w, snr_db):
    std = weight_noise_std(w, snr_db)
    if std == 0.0:
        return w
    return w + torch.randn_like(w) * std


class NoisyConv2d(nn.Conv2d):
    def __init__(self, *a, snr_db=np.inf, **k):
        super().__init__(*a, **k)
        self.snr_db = snr_db

    def forward(self, x):
        w = inject_weight_noise(self.weight, self.snr_db)
        return F.conv2d(x, w, self.bias, self.stride, self.padding, self.dilation, self.groups)


class NoisyLinear(nn.Linear):
    def __init__(self, *a, snr_db=np.inf, **k):
        super().__init__(*a, **k)
        self.snr_db = snr_db

    def forward(self, x):
        w = inject_weight_noise(self.weight, self.snr_db)
        return F.linear(x, w, self.bias)


class NoisyCNN(nn.Module):
    """Noise-injection SmallCNN: Gaussian noise scaled by SNR added to conv/linear weights."""

    def __init__(self, snr_db, in_ch=1, num_classes=10):
        super().__init__()
        nb = snr_db
        self.features = nn.Sequential(
            NoisyConv2d(in_ch, 16, 3, padding=1, bias=False, snr_db=nb), nn.BatchNorm2d(16), nn.ReLU(),
            NoisyConv2d(16, 32, 3, stride=2, padding=1, bias=False, snr_db=nb), nn.BatchNorm2d(32), nn.ReLU(),
            NoisyConv2d(32, 64, 3, stride=2, padding=1, bias=False, snr_db=nb), nn.BatchNorm2d(64), nn.ReLU(),
            NoisyConv2d(64, 128, 3, stride=2, padding=1, bias=False, snr_db=nb), nn.BatchNorm2d(128), nn.ReLU(),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = NoisyLinear(128, num_classes, snr_db=nb)

    def forward(self, x):
        x = self.features(x)
        x = self.gap(x).flatten(1)
        return self.fc(x)
