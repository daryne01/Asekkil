"""PyTorch re-implementations of the architectures from the MSc thesis
(original Keras code: github.com/daryne01/OCR-using-Deep-Learning).

All models take (N, 1, 28, 28) and return logits, except CapsNet which returns
capsule lengths (used directly as class scores).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(),
                                 nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, n))

    def forward(self, x):
        return self.net(x)


class LeNet5(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 6, 5, padding=2), nn.Tanh(), nn.AvgPool2d(2),
            nn.Conv2d(6, 16, 5), nn.Tanh(), nn.AvgPool2d(2), nn.Flatten(),
            nn.Linear(16 * 5 * 5, 120), nn.Tanh(), nn.Linear(120, 84), nn.Tanh(), nn.Linear(84, n))

    def forward(self, x):
        return self.net(x)


class VGGSmall(nn.Module):
    def __init__(self, n):
        super().__init__()
        c = lambda i, o: [nn.Conv2d(i, o, 3, padding=1), nn.ReLU()]
        self.net = nn.Sequential(*c(1, 32), *c(32, 32), nn.MaxPool2d(2),
                                 *c(32, 64), *c(64, 64), nn.MaxPool2d(2), nn.Flatten(),
                                 nn.Linear(64 * 7 * 7, 256), nn.ReLU(), nn.Linear(256, n))

    def forward(self, x):
        return self.net(x)


class ResBlock(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.c1 = nn.Conv2d(i, o, 3, padding=1)
        self.c2 = nn.Conv2d(o, o, 3, padding=1)
        self.short = nn.Conv2d(i, o, 1) if i != o else nn.Identity()

    def forward(self, x):
        return F.relu(self.c2(F.relu(self.c1(x))) + self.short(x))


class ResNetSmall(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(),
                                 ResBlock(32, 32), nn.MaxPool2d(2), ResBlock(32, 64), nn.MaxPool2d(2),
                                 nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, n))

    def forward(self, x):
        return self.net(x)


def squash(s, dim=-1, eps=1e-7):
    n2 = (s ** 2).sum(dim, keepdim=True)
    return n2 / (1 + n2) * s / torch.sqrt(n2 + eps)

class CapsNet(nn.Module):
    """Compact CapsNet (Sabour et al., 2017) with dynamic routing, sized for the browser.
    Primary caps: 16 maps x 6x6 = 576 capsules of 8D; class capsules 16D; 3 routing iterations."""

    def __init__(self, n, prim_maps=16, routing=3):
        super().__init__()
        self.n, self.routing = n, routing
        self.conv = nn.Conv2d(1, 64, 9)
        self.prim = nn.Conv2d(64, prim_maps * 8, 9, stride=2)
        self.n_prim = prim_maps * 6 * 6
        self.W = nn.Parameter(0.01 * torch.randn(1, self.n_prim, n, 16, 8))

    def forward(self, x):
        b = x.shape[0]
        u = self.prim(F.relu(self.conv(x)))                       # (b, maps*8, 6, 6)
        u = u.view(b, -1, 8, 6, 6).permute(0, 1, 3, 4, 2).reshape(b, self.n_prim, 8)
        u = squash(u)
        u_hat = torch.einsum("pnij,bpj->bpni", self.W[0], u)      # (b, n_prim, n, 16), no W broadcast copy
        logits = torch.zeros(b, self.n_prim, self.n, device=x.device)
        for i in range(self.routing):
            c = logits.softmax(dim=2)
            v = squash((c[..., None] * u_hat).sum(1))            # (b, n, 16)
            if i < self.routing - 1:
                logits = logits + (u_hat * v[:, None]).sum(-1)
        return v.norm(dim=-1)                                     # capsule lengths in (0,1)


def margin_loss(lengths, y, m_pos=0.9, m_neg=0.1, lam=0.5):
    t = F.one_hot(y, lengths.shape[1]).float()
    loss = t * F.relu(m_pos - lengths) ** 2 + lam * (1 - t) * F.relu(lengths - m_neg) ** 2
    return loss.sum(1).mean()


REGISTRY = {
    "mlp": ("MLP", MLP),
    "lenet5": ("LeNet-5", LeNet5),
    "vgg_small": ("VGG-like CNN", VGGSmall),
    "resnet_small": ("ResNet (small)", ResNetSmall),
    "capsnet": ("Capsule Network", CapsNet),
}
