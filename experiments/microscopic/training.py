"""Unweighted binary likelihood on inactive user-hours; chronological selection."""
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from .models import AdoptionModel


def examples(features, history, hours, name):
    xs, ys = [], []
    history = np.asarray(history)
    for hour in hours:
        risk = history >= hour
        xs.append(features.inputs(history, hour, name)[0, risk])
        ys.append(((history >= hour) & (history < hour + 1))[risk].astype(np.float32))
    if not xs or not sum(len(y) for y in ys):
        raise ValueError("No inactive user-hours in training interval")
    return torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(ys))


def fit(features, history, name, start=24, origin=72, validation_hours=12,
        checkpoints=(0, 10, 25, 50, 100), seed=42):
    if not 0 <= start < origin - validation_hours < origin:
        raise ValueError("Require training, validation, then forecast intervals")
    if not checkpoints or tuple(sorted(set(checkpoints))) != tuple(checkpoints) or min(checkpoints) < 0:
        raise ValueError("Checkpoints must be increasing nonnegative epochs")
    # This is the only history ever supplied to training/validation/refitting.
    history = np.where(np.asarray(history) < origin, history, np.inf)
    train = examples(features, history, range(start, origin - validation_hours), name)
    valid = examples(features, history, range(origin - validation_hours, origin), name)

    def initialize(data):
        torch.manual_seed(seed)
        # Smoothed training-only prevalence handles intervals with zero positives.
        rate = float((data[1].sum() + .5) / (len(data[1]) + 1))
        model = AdoptionModel(name, rate)
        return model, torch.optim.Adam(model.parameters(), lr=.01, weight_decay=1e-4)

    model, optimizer = initialize(train)
    rows = []
    for epoch in range(max(checkpoints) + 1):
        if epoch in checkpoints:
            with torch.no_grad():
                loss = float(F.binary_cross_entropy_with_logits(model(valid[0]), valid[1]))
            rows.append(dict(model=name, seed=seed, epoch=epoch, validation_bce=loss))
        if epoch < max(checkpoints):
            optimizer.zero_grad()
            F.binary_cross_entropy_with_logits(model(train[0]), train[1]).backward()
            optimizer.step()
    selected = min(rows, key=lambda row: row["validation_bce"])
    full = examples(features, history, range(start, origin), name)
    model, optimizer = initialize(full)
    for _ in range(selected["epoch"]):
        optimizer.zero_grad()
        F.binary_cross_entropy_with_logits(model(full[0]), full[1]).backward()
        optimizer.step()
    model.eval()
    return model, dict(selected, training_examples=len(full[1]), positive_examples=int(full[1].sum())), pd.DataFrame(rows)
