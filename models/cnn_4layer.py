"""四层卷积网络（SmallCNN）及量化/噪声注入原语。

论文使用的网络结构：4 个卷积块 (Conv -> BN -> ReLU) + 全局平均池化 + 全连接。
这里提供两个变体：

- QuantCNN : 量化感知训练 (QAT)，权重 + 激活均做对称均匀量化（STE 直通估计器）。
- NoisyCNN : 权重噪声注入，对权重叠加按 SNR 缩放的高斯噪声。
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==================== 量化原语（QAT） ====================
def fake_quant(x, num_bits):
    """STE 假量化：前向做量化，反向梯度直通。"""
    if num_bits >= 32:
        return x
    qmax = 2 ** (num_bits - 1) - 1
    scale = x.abs().max() / qmax
    if scale == 0:
        return x
    xq = torch.round(x / scale) * scale
    return x + (xq - x).detach()


def real_quant(x, num_bits):
    """真实量化（无梯度），用于测量 Q-SNR。"""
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
    """QAT 版 SmallCNN：每个 ReLU 后插入激活量化层，卷积/全连接权重量化。"""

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


# ==================== 权重噪声注入原语 ====================
def weight_noise_std(w, snr_db):
    """给定权重张量与目标 SNR(dB)，返回应注入的高斯噪声标准差。

    SNR = 10*log10(P_signal / P_noise)，P_signal = mean(w^2)，P_noise = std^2。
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
    """噪声注入版 SmallCNN：对卷积/全连接权重叠加按 SNR 缩放的高斯噪声。"""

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
