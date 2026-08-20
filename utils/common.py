"""Shared utilities: data loading, evaluation, and loss-landscape / sharpness / t-SNE analysis.

Shared by Section 5 (QAT) and Section 6 (noise injection).
"""
import os
import numpy as np
import torch
import torch.nn.functional as F

# FashionMNIST download directory (relative to repo root)
DATA_DIR = 'data'


def load_data(data_dir=DATA_DIR, batch_size=128):
    """Load FashionMNIST train/test sets (auto-downloaded on first run)."""
    import torchvision
    import torchvision.transforms as T
    tr = T.Compose([T.ToTensor()])
    trainset = torchvision.datasets.FashionMNIST(data_dir, train=True, download=True, transform=tr)
    testset = torchvision.datasets.FashionMNIST(data_dir, train=False, download=True, transform=tr)
    train_loader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, test_loader


def evaluate(model, loader):
    model.eval()
    correct = total = 0
    loss_sum = 0.0
    with torch.no_grad():
        for x, y in loader:
            out = model(x)
            loss = F.cross_entropy(out, y)
            correct += (out.argmax(1) == y).sum().item()
            total += y.numel()
            loss_sum += loss.item() * y.numel()
    return correct / total, loss_sum / total


# ==================== Loss-landscape tools ====================
def flat_params(model):
    return [p.detach().clone() for p in model.parameters()]


def set_params(model, params):
    with torch.no_grad():
        for p, v in zip(model.parameters(), params):
            p.copy_(v)


def param_vec(params):
    return torch.cat([p.flatten().float() for p in params])


def random_dir(params):
    d = []
    for p in params:
        g = torch.randn_like(p)
        d.append(g * (p.norm() / (g.norm() + 1e-12)))
    return d


def eval_loss(model, x, y):
    model.eval()
    with torch.no_grad():
        return F.cross_entropy(model(x), y).item()


def make_fixed_batch(test_loader, n=1024):
    xb, yb = [], []
    for x, y in test_loader:
        xb.append(x)
        yb.append(y)
        if sum(b.shape[0] for b in xb) >= n:
            break
    return torch.cat(xb)[:n], torch.cat(yb)[:n]


def landscape(model, base_params, x, y, grid=21):
    d1 = random_dir(base_params)
    d2 = random_dir(base_params)
    L = np.zeros((grid, grid))
    for i, a1 in enumerate(np.linspace(-1, 1, grid)):
        for j, a2 in enumerate(np.linspace(-1, 1, grid)):
            pert = [p + a1 * q1 + a2 * q2 for p, q1, q2 in zip(base_params, d1, d2)]
            set_params(model, pert)
            L[i, j] = eval_loss(model, x, y)
    set_params(model, base_params)
    return L


def sharpness(model, x, y, sigma=0.25, nsamp=20):
    base = flat_params(model)
    bl = eval_loss(model, x, y)
    inc = []
    for _ in range(nsamp):
        d = random_dir(base)
        pert = [p + sigma * q for p, q in zip(base, d)]
        set_params(model, pert)
        inc.append(eval_loss(model, x, y) - bl)
    set_params(model, base)
    return float(np.mean(inc))


def sample_points(model, base, x, y, n=250):
    pts, ls = [], []
    for _ in range(n):
        scale = 0.05 + 0.95 * np.random.rand()
        d = random_dir(base)
        pert = [p + scale * q for p, q in zip(base, d)]
        set_params(model, pert)
        pts.append(param_vec(pert).numpy())
        ls.append(eval_loss(model, x, y))
    set_params(model, base)
    return np.array(pts), np.array(ls)
