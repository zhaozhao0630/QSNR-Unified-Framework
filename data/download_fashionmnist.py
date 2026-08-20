"""预下载 FashionMNIST 到本地 data/ 目录（可单独运行）。

main_qat.py 与 main_noise_injection.py 首次运行时会自动下载，
本脚本仅用于提前一次性把数据拉到本地。
"""
import os
import torchvision
import torchvision.transforms as T

os.makedirs('data', exist_ok=True)
tr = T.Compose([T.ToTensor()])
torchvision.datasets.FashionMNIST('data', train=True, download=True, transform=tr)
torchvision.datasets.FashionMNIST('data', train=False, download=True, transform=tr)
print('FashionMNIST 已下载到 ./data')
