"""History-only hourly features and a small directed, momentum-aware GNN.

The history is a first-adoption timestamp per node, censored at the forecast
origin. Simulation replaces those timestamps using its own synchronous draws.
Every window at h is half-open [h - width, h); no feature can see h or later.
"""
import numpy as np
import pandas as pd
from scipy import sparse
import torch
from torch import nn
from torch.nn import functional as F

LEARNED = ("Activity only", "Momentum GNN")
GLOBAL_NAMES = ("log new adopters, last 1h", "log mean new adopters, last 3h",
                "log mean new adopters, last 6h", "1h vs 3h momentum",
                "recent 3h vs previous 3h momentum", "fraction already active")
NODE_NAMES = ("standardized log in-degree", "standardized log out-degree")
MESSAGE_NAMES = ("incoming active fraction", "incoming new fraction, last 1h",
                 "incoming new fraction, last 3h", "incoming new fraction, last 6h",
                 "mean incoming log in-degree", "mean incoming log out-degree")
SCHEMA = dict(version=2, adjacency="A[u,v] = u influences v; aggregate with A.T",
              state="first_adoption_hour[node]; infinity = not yet observed/adopted",
              boundary="active iff first_adoption_hour < h; target is [h,h+1)",
              windows="[h-w,h), w in {1,3,6}; previous 3h is [h-6,h-3)",
              global_features=list(GLOBAL_NAMES), node_features=list(NODE_NAMES),
              incoming_mean_features=list(MESSAGE_NAMES),
              transforms="log1p(count or hourly mean)/4; log rate ratios/2; log-degree standardized on static topology",
              base_hazard="(mean new adopters in past 3h + 0.5) / max(inactive users,1), clipped to [1e-6,1-1e-6]",
              output="sigmoid(logit(base_hazard) + 2*tanh(neural residual))",
              future="during a forecast all windows advance using simulated adoptions only")


class MomentumFeatures:
    def __init__(self, graph):
        graph = sparse.csr_matrix(graph, dtype=np.float32)
        if graph.shape[0] != graph.shape[1] or not graph.shape[0]:
            raise ValueError("Require a nonempty square graph")
        if not np.isfinite(graph.data).all() or np.any(graph.data < 0):
            raise ValueError("Graph weights must be finite and nonnegative")
        degree = np.asarray(graph.sum(axis=0)).ravel()
        self.incoming = (sparse.diags(1 / np.maximum(degree, 1)) @ graph.T).tocsr()
        self.n_nodes = graph.shape[0]
        raw = np.log1p(np.column_stack((degree, np.asarray(graph.sum(axis=1)).ravel())))
        self.degree_mean, self.degree_scale = raw.mean(0), np.maximum(raw.std(0), 1e-6)
        self.static = ((raw - self.degree_mean) / self.degree_scale).astype(np.float32)
        self.neighbor_static = self.incoming @ self.static

    def build(self, history, hour, name):
        if name not in LEARNED:
            raise ValueError(f"Unknown learned model: {name}")
        times = np.asarray(history, dtype=float)
        if times.ndim == 1:
            times = times[None, :]
        if times.ndim != 2 or times.shape[1] != self.n_nodes or np.isnan(times).any():
            raise ValueError("Expected finite or infinite adoption times shaped (runs,nodes)")
        active = times < hour
        recent = [(times >= hour - width) & active for width in (1, 3, 6)]
        counts = [window.sum(1).astype(np.float32) for window in recent]
        rate1, rate3, rate6 = counts[0], counts[1] / 3, counts[2] / 6
        previous3 = (counts[2] - counts[1]) / 3
        globals_ = np.column_stack((np.log1p(rate1) / 4, np.log1p(rate3) / 4,
            np.log1p(rate6) / 4, np.log((rate1 + .5) / (rate3 + .5)) / 2,
            np.log((rate3 + .5) / (previous3 + .5)) / 2, active.mean(1))).astype(np.float32)
        hazard = np.clip((rate3 + .5) / np.maximum((~active).sum(1), 1), 1e-6, 1 - 1e-6)
        base_logit = np.log(hazard / (1 - hazard)).astype(np.float32)
        size = 6 if name == "Activity only" else 14
        x = np.empty((*times.shape, size), dtype=np.float32)
        x[:, :, :6] = globals_[:, None, :]
        if name == "Momentum GNN":
            x[:, :, 6:8] = self.static
            # One sparse multiplication for all runs and four state channels.
            state = np.stack([active, *recent], axis=-1).astype(np.float32)
            messages = self.incoming @ state.transpose(1, 0, 2).reshape(self.n_nodes, -1)
            x[:, :, 8:12] = messages.reshape(self.n_nodes, len(times), 4).transpose(1, 0, 2)
            x[:, :, 12:14] = self.neighbor_static
        return x, base_logit, ~active


class MomentumModel(nn.Module):
    def __init__(self, name, hidden=16):
        super().__init__()
        if name not in LEARNED:
            raise ValueError(f"Unknown learned model: {name}")
        self.name = name
        self.network = nn.Sequential(nn.Linear(6 if name == "Activity only" else 14, hidden),
                                     nn.ReLU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, x, base_logit):
        return base_logit + 2 * torch.tanh(self.network(x).squeeze(-1))


def examples(features, history, hours, name):
    xs, offsets, ys = [], [], []
    for hour in hours:
        x, base, risk = features.build(history, hour, name)
        risk = risk[0]
        xs.append(x[0, risk])
        offsets.append(np.full(risk.sum(), base[0], dtype=np.float32))
        ys.append(((history >= hour) & (history < hour + 1))[risk].astype(np.float32))
    if not xs or not sum(len(x) for x in xs):
        raise ValueError("No at-risk user-hours in this interval")
    return tuple(torch.from_numpy(np.concatenate(x)) for x in (xs, offsets, ys))


def _optimize(model, data, epochs, learning_rate=.01):
    x, offset, y = data
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=.001)
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(model(x, offset), y)
        loss.backward()
        optimizer.step()


def fit_momentum(features, first_hours, origin, name, start=24, validation_hours=6,
                 checkpoints=(0, 8, 16, 32, 64), seed=42):
    """Select on the last six pre-origin hours, then refit on all pre-origin data.

    Offsets are deterministic history-only recent-rate hazards. There is no test
    calibration or test-based selection. Unweighted full-risk BCE learns a
    bounded correction; epoch zero is a valid recent-rate starting point.
    """
    if not start < origin - validation_hours < origin or not checkpoints:
        raise ValueError("Need training and validation intervals before origin")
    if min(checkpoints) < 0 or tuple(sorted(set(checkpoints))) != tuple(checkpoints):
        raise ValueError("Checkpoints must be sorted, distinct nonnegative epochs")
    early = np.where(np.asarray(first_hours) < origin, first_hours, np.inf)
    train = examples(features, early, range(start, origin - validation_hours), name)
    valid = examples(features, early, range(origin - validation_hours, origin), name)
    torch.manual_seed(seed)
    model = MomentumModel(name)
    optimizer = torch.optim.Adam(model.parameters(), lr=.01, weight_decay=.001)
    rows = []
    for epoch in range(max(checkpoints) + 1):
        if epoch in checkpoints:
            with torch.no_grad():
                train_nll = float(F.binary_cross_entropy_with_logits(model(train[0], train[1]), train[2]))
                val_nll = float(F.binary_cross_entropy_with_logits(model(valid[0], valid[1]), valid[2]))
            rows.append(dict(origin=origin, model=name, epoch=epoch,
                             train_nll=train_nll, validation_nll=val_nll))
        if epoch < max(checkpoints):
            optimizer.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(train[0], train[1]), train[2])
            loss.backward()
            optimizer.step()
    selected = min(rows, key=lambda row: row["validation_nll"])
    # Fresh initialization: the validation block becomes part of the final fit,
    # but the forecast interval is still absent from every optimizer call.
    torch.manual_seed(seed)
    model = MomentumModel(name)
    full = examples(features, early, range(start, origin), name)
    _optimize(model, full, selected["epoch"])
    model.eval()
    chosen = dict(selected, training_start=start, selection_train_end=origin-validation_hours,
                  refit_end=origin, refit_user_hours=len(full[2]),
                  refit_adoptions=int(full[2].sum()))
    return model, chosen, pd.DataFrame(rows)


def fit_reconstruction(features, first_hours, name, start=24, end=168, epochs=128, seed=42):
    """All-week fit for an explicitly retrospective representation demonstration."""
    torch.manual_seed(seed)
    model = MomentumModel(name)
    data = examples(features, np.asarray(first_hours), range(start, end), name)
    _optimize(model, data, epochs)
    model.eval()
    with torch.no_grad():
        nll = float(F.binary_cross_entropy_with_logits(model(data[0], data[1]), data[2]))
    return model, dict(origin=end, model=name, epoch=epochs, train_nll=nll,
        training_start=start, refit_end=end, refit_user_hours=len(data[2]),
        refit_adoptions=int(data[2].sum()), purpose="retrospective reconstruction")


@torch.inference_mode()
def rollout(features, first_hours, origin, horizon=24, runs=50, model=None, seed=10042):
    """Generate autonomous histories; model=None is fixed recent-rate persistence."""
    if horizon < 1 or runs < 1 or np.asarray(first_hours).shape != (features.n_nodes,):
        raise ValueError("Expected positive runs/horizon and one adoption time per node")
    early = np.where(np.asarray(first_hours) < origin, first_hours, np.inf)
    times = np.tile(early, (runs, 1))
    generators = [np.random.default_rng(seed + i) for i in range(runs)]
    counts = np.empty((runs, horizon + 1), dtype=np.int32)
    counts[:, 0] = (times < origin).sum(1)
    fixed_rate = ((early >= origin - 3) & (early < origin)).sum() / 3
    for step, hour in enumerate(range(origin, origin + horizon), 1):
        risk = times >= hour
        if model is None:
            probability = np.minimum(fixed_rate / np.maximum(risk.sum(1), 1), 1)[:, None]
        else:
            x, offsets, risk = features.build(times, hour, model.name)
            probability = torch.sigmoid(model(torch.from_numpy(x), torch.from_numpy(offsets[:, None]))).numpy()
        uniforms = np.stack([rng.random(features.n_nodes) for rng in generators])
        newly_active = risk & (uniforms < probability)
        times[newly_active] = hour + .5
        counts[:, step] = (times < hour + 1).sum(1)
    return counts, times[0].copy()


@torch.inference_mode()
def observed_state_predictions(model, features, first_hours, hours):
    """Explicit teacher-forced predictions; never used inside an autonomous run."""
    rows, labels, probabilities = [], [], []
    for hour in hours:
        x, base, risk = features.build(first_hours, hour, model.name)
        p = torch.sigmoid(model(torch.from_numpy(x), torch.from_numpy(base[:, None]))).numpy()[0]
        target = (first_hours >= hour) & (first_hours < hour + 1)
        rows.append(dict(hour=hour + 1, observed_new=int(target.sum()), expected_new=float(p[risk[0]].sum())))
        labels.append(target[risk[0]])
        probabilities.append(p[risk[0]])
    return pd.DataFrame(rows), np.concatenate(labels), np.concatenate(probabilities)
