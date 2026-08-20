# QSNR Unified Framework

面向论文 *A Unified Q-SNR Framework for Quantization Noise: From Communication-Link Design to Neural-Network Regularization* 的可复现代码。

三个实验围绕同一个标量 **Q-SNR**（信号量化噪声比）展开：

1. **通信链路**（16-QAM 端到端仿真）：量化噪声 vs 功耗的权衡、帕累托前沿与能效最优分辨率。
2. **量化感知训练（QAT）**：把量化噪声当作神经网络的正则化器。
3. **权重噪声注入**：把"量化"推广为按 SNR 缩放的加性高斯噪声。

统一度量：`Q-SNR = 10·log10( Σ|q|² / Σ|q̂ − q|² )` (dB)。

---

## 目录结构

```
QSNR_Unified_Framework/
├── README.md
├── requirements.txt
├── main_communication.m         # 通信链路实验 (MATLAB) -> Fig 2/3/4/5 + Table 1
├── main_qat.py                  # QAT 实验 (PyTorch)      -> Fig 6/7/8/9 + Table 2
├── main_noise_injection.py      # 权重噪声实验 (PyTorch)  -> Fig 10/11  + Table 3
├── gen_supp_figs.py             # 补充图 (Python)        -> Fig 1 (Q-SNR vs B)
├── utils/
│   ├── quantizer.m              # 均匀中平(mid-rise)量化器
│   ├── calc_qsnr.m              # 计算 Q-SNR (dB)
│   ├── adc_power.m              # ADC/DAC 功耗模型 P = FOM·fs·2^B
│   └── common.py                # 共享: 数据加载/评估/损失景观/锐度/t-SNE
├── models/
│   └── cnn_4layer.py            # 四层卷积网络 (QuantCNN / NoisyCNN)
├── data/
│   └── download_fashionmnist.py # 预下载 FashionMNIST
├── figures/                     # 运行后生成的图
└── legacy/                      # 未用于论文的早期原型 (MATLAB CIFAR-10 / MNIST-MLP)
```

---

## 依赖

**Python**（第 5、6 节 + Fig 1）：

```bash
pip install -r requirements.txt
```

**MATLAB**（第 4 节通信链路）：R2022a 或更高 + Communications Toolbox（`qammod`/`qamdemod`）。
`legacy/` 下的 MATLAB 原型额外需要 Deep Learning Toolbox。

---

## 运行方式（均在仓库根目录下执行）

### 1. 通信链路（Fig 2–5 + Table 1）

```matlab
main_communication
```

- 生成 `figures/fig_ber.png`、`fig_throughput.png`、`fig_pareto.png`、`fig_energy.png`
- 命令行打印 Q-SNR、总功耗、能效最优分辨率（对应 Table 1）

### 2. Q-SNR 曲线（Fig 1）

```bash
python gen_supp_figs.py
```

- 生成 `figures/fig_qsnr_vs_b.png`（Fig 1）与 `figures/fig_quantizer_transfer.png`（补充图）

### 3. QAT（Fig 6–9 + Table 2）

```bash
python main_qat.py
```

- 首次运行自动下载 FashionMNIST 到 `data/`
- 生成 `figures/qat_*.png`（学习曲线 / gap / gradvar / acc / landscape / flatness / tsne）
- 命令行打印每种位宽的 train/test 精度、泛化间隙、梯度方差、锐度（对应 Table 2）

### 4. 权重噪声注入（Fig 10–11 + Table 3）

```bash
python main_noise_injection.py
```

- 生成 `figures/noise_*.png` 并打印结果（对应 Table 3）

> 说明：实验固定随机种子（`torch.manual_seed(0)` / `rng(1)`），可复现论文中的数值。

---

## 论文图/表与代码的对应关系

| 论文 | 生成脚本 |
| --- | --- |
| Fig 1  Q-SNR vs 分辨率 B | `gen_supp_figs.py` |
| Fig 2  BER vs Eb/N0 | `main_communication.m` |
| Fig 3  有效吞吐量 vs Eb/N0 | `main_communication.m` |
| Fig 4  帕累托前沿 (Q-SNR vs 功耗) | `main_communication.m` |
| Fig 5  能效 vs 分辨率 | `main_communication.m` |
| Table 1  Q-SNR/功耗/能效 | `main_communication.m` |
| Fig 6–9 + Table 2  QAT | `main_qat.py` |
| Fig 10–11 + Table 3  权重噪声 | `main_noise_injection.py` |

---

## legacy/ 说明

`legacy/` 中的文件是论文写作早期的 MATLAB 原型，**未用于**论文最终结果，仅作查考：

- `run_qat_experiment.m`：CIFAR-10 上的 QAT（论文用的是 FashionMNIST）
- `mnist_noise_demo.m`：MNIST 全连接 MLP 的噪声注入（论文用的是 CNN）
- `fakeQuantLayer.m` / `loadCIFAR10.m` / `loadMNIST.m`：上述两个原型的依赖
- `validate_python.py`：通信链路实验的 Python 交叉验证版本
