"""Pre-download FashionMNIST into the local data/ directory (runs standalone).

main_qat.py and main_noise_injection.py auto-download on first run;
this script just pulls the data once ahead of time.
"""
import os
import torchvision
import torchvision.transforms as T

os.makedirs('data', exist_ok=True)
tr = T.Compose([T.ToTensor()])
torchvision.datasets.FashionMNIST('data', train=True, download=True, transform=tr)
torchvision.datasets.FashionMNIST('data', train=False, download=True, transform=tr)
print('FashionMNIST downloaded to ./data')
