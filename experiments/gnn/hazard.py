"""One-hop neural adoption rate with additive, nonnegative neighbor effects.

The background rate uses only fixed user degrees. Dynamic neighbor fractions
enter the rate linearly, so they cannot cause exponential extrapolation of a
logit with cumulative population activity. All parameters are learned from
individual user-hour labels; there is no fit to the test adoption curve.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class HazardModel(nn.Module):
    def __init__(self, name, x, rate, linear=False):
        super().__init__()
        self.name = name
        self.background = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16,1))
        nn.init.zeros_(self.background[-1].weight)
        base_rate = rate if name == "MLP" else rate/2
        nn.init.constant_(self.background[-1].bias, float(np.log(np.expm1(base_rate))))
        if name != "MLP":
            # Split the initial mean rate evenly between background and exposure.
            mean_exposure = float(x[:, 6:8].mean(0).sum())
            coefficient = min(rate/2/max(mean_exposure, 1e-4), 1.)
            self.transmission = nn.Parameter(torch.full((2,), float(np.log(np.expm1(coefficient)))))

    def forward(self, x):
        rate = F.softplus(self.background(x[...,2:4]).squeeze(-1))
        if self.name != "MLP":
            rate = rate + (x[...,6:8] * F.softplus(self.transmission)).sum(-1)
        rate = rate.clamp(min=1e-8, max=30)
        # p=1-exp(-rate), returned as a stable logit for the shared BCE trainer.
        return rate + torch.log(-torch.expm1(-rate))
