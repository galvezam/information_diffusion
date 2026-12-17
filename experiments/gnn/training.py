"""Chronological fitting, validation checkpoint selection, and calibration."""
from copy import deepcopy

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit
from scipy.stats import rankdata
import torch
from torch.nn import functional as F

from .models import AdoptionModel, transition


def examples(features, first_hours, hours, model):
    """Only inactive user-hours contribute to the loss or classification metrics."""
    inputs, labels = [], []
    for hour in hours:
        active, risk, adopted = transition(first_hours, hour)
        inputs.append(features.inputs(active, hour, model)[0, risk])
        labels.append(adopted[risk].astype(np.float32))
    if not labels or not sum(len(y) for y in labels):
        raise ValueError("No at-risk user-hours in this split")
    return torch.from_numpy(np.concatenate(inputs)), torch.from_numpy(np.concatenate(labels))


def fit_model(features, first_hours, name, train_end=48, validation_end=60,
              epochs=100, learning_rate=.02, weight_decays=(0.0, .001), seed=42):
    """Train [origin,48), select on [48,60), calibrate on [60,72).

    No refit: keeping the calibration interval separate avoids calibrating on
    in-sample fitted predictions. All optimization uses unweighted full-risk BCE.
    """
    if not features.seed_hour < train_end < validation_end < features.fit_end:
        raise ValueError("Require origin < train_end < validation_end < fit_end")
    if epochs < 1 or learning_rate <= 0 or not weight_decays or min(weight_decays) < 0:
        raise ValueError("Invalid optimizer settings")
    train_x, train_y = examples(features, first_hours, range(features.seed_hour, train_end), name)
    val_x, val_y = examples(features, first_hours, range(train_end, validation_end), name)
    cal_x, cal_y = examples(features, first_hours, range(validation_end, features.fit_end), name)
    rate = float(train_y.mean())
    if not 0 < rate < 1:
        raise ValueError("Training needs both adoption and non-adoption user-hours; increase sample size")
    history, candidates = [], []
    best_loss, best_state, chosen = float("inf"), None, None
    for decay in weight_decays:
        torch.manual_seed(seed)
        model = AdoptionModel(name, rate)
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=decay)
        candidate_loss, candidate_epoch = float("inf"), None
        for epoch in range(epochs + 1):
            # Include the initialized constant-rate model as a valid checkpoint.
            model.eval()
            with torch.no_grad():
                train_loss = float(F.binary_cross_entropy_with_logits(model(train_x), train_y))
                val_loss = float(F.binary_cross_entropy_with_logits(model(val_x), val_y))
            history.append(dict(model=name, weight_decay=decay, epoch=epoch,
                                train_nll=train_loss, validation_nll=val_loss))
            if val_loss < candidate_loss:
                candidate_loss, candidate_epoch = val_loss, epoch
            if val_loss < best_loss:
                best_loss, best_state = val_loss, deepcopy(model.state_dict())
                chosen = dict(model=name, weight_decay=decay, epoch=epoch, validation_nll=val_loss)
            if epoch == epochs:
                break
            model.train()
            optimizer.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(train_x), train_y)
            loss.backward()
            optimizer.step()
        candidates.append(dict(model=name, weight_decay=decay, epoch=candidate_epoch,
                               validation_nll=candidate_loss))
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits = model(cal_x).numpy().astype(np.float64)
    labels = cal_y.numpy()
    # Offset-only calibration preserves ranking. Bounds keep degenerate intervals finite.
    objective = lambda bias: float(np.mean(np.logaddexp(0, logits + bias) - labels * (logits + bias)))
    optimum = minimize_scalar(objective, bounds=(-8, 8), method="bounded")
    if not optimum.success:
        raise RuntimeError("Calibration optimization failed")
    model.calibration_bias.fill_(float(optimum.x))
    chosen.update(calibration_bias=float(optimum.x), calibration_nll_before=objective(0),
                  calibration_nll_after=objective(optimum.x), train_user_hours=len(train_y),
                  train_adoptions=int(train_y.sum()), validation_user_hours=len(val_y),
                  validation_adoptions=int(val_y.sum()), calibration_user_hours=len(cal_y),
                  calibration_adoptions=int(cal_y.sum()))
    return model, chosen, pd.DataFrame(candidates), pd.DataFrame(history)


def classification_metrics(labels, probabilities):
    """Brier, log loss, and tie-aware AP/AUC; absent classes yield undefined ranks."""
    y = np.asarray(labels, dtype=bool)
    p = np.asarray(probabilities, dtype=float)
    if y.ndim != 1 or y.shape != p.shape or not len(y):
        raise ValueError("Expected matching, nonempty label/probability vectors")
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Probabilities must lie in [0,1]")
    positive, negative = int(y.sum()), int((~y).sum())
    clipped = np.clip(p, 1e-12, 1 - 1e-12)
    order = np.argsort(-p, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(p[order]) != 0), len(p) - 1]
    tp = np.cumsum(y[order])[ends]
    precision = tp / (ends + 1)
    recall = tp / positive if positive else np.full(len(tp), np.nan)
    ap = float(np.sum(np.diff(np.r_[0, recall]) * precision)) if positive else np.nan
    auc = ((rankdata(p)[y].sum() - positive * (positive + 1) / 2) / (positive * negative)
           if positive and negative else np.nan)
    metrics = dict(user_hours=len(y), adoptions=positive, prevalence=float(y.mean()),
                   mean_probability=float(p.mean()), brier=float(np.mean((p - y) ** 2)),
                   nll=float(-np.mean(y * np.log(clipped) + (~y) * np.log1p(-clipped))),
                   average_precision=ap, roc_auc=float(auc))
    return metrics, pd.DataFrame(dict(threshold=p[order][ends], precision=precision, recall=recall))


def reliability(labels, probabilities, bins=10):
    """Equal-width bins; include counts so rare hazards are not misleading."""
    labels, probabilities = np.asarray(labels), np.asarray(probabilities)
    index = np.minimum((probabilities * bins).astype(int), bins - 1)
    return pd.DataFrame([dict(bin=i, lower=i / bins, upper=(i + 1) / bins,
        count=int((index == i).sum()), mean_probability=float(probabilities[index == i].mean()),
        observed_rate=float(labels[index == i].mean()))
        for i in range(bins) if np.any(index == i)])


@torch.inference_mode()
def one_step(model, features, first_hours, hours):
    labels, raw, calibrated, hourly = [], [], [], []
    for hour in hours:
        active, risk, adopted = transition(first_hours, hour)
        x = torch.from_numpy(features.inputs(active, hour, model.name)[0, risk])
        logits = model(x).numpy()
        p = expit(logits + float(model.calibration_bias))
        labels.extend(adopted[risk])
        raw.extend(expit(logits))
        calibrated.extend(p)
        # Keep the pooled user-hour score separate from ranking users at a fixed time.
        auc = np.nan
        if 0 < adopted.sum() < risk.sum():
            auc = classification_metrics(adopted[risk], p)[0]["roc_auc"]
        hourly.append(dict(model=model.name, hour=hour, at_risk=int(risk.sum()),
                           observed_new=int(adopted.sum()), expected_new=float(p.sum()),
                           within_hour_auc=auc))
    labels, raw, calibrated = map(np.asarray, (labels, raw, calibrated))
    before, _ = classification_metrics(labels, raw)
    after, pr = classification_metrics(labels, calibrated)
    hourly = pd.DataFrame(hourly)
    after.update(model=model.name, raw_nll=before["nll"], raw_brier=before["brier"],
                 mean_within_hour_auc=hourly.within_hour_auc.mean(),
                 evaluable_hours=int(hourly.within_hour_auc.count()))
    return after, reliability(labels, calibrated), pr, hourly
