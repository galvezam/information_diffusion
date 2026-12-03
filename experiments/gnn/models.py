"""One directed mean-aggregation layer, with two logistic controls.

Sparse aggregation stays in SciPy; PyTorch learns the transformations. With one
layer and fixed input features, caching training messages is exactly equivalent
to computing them inside every forward pass. No dense N x N matrix is created.
"""
import numpy as np
from scipy import sparse
import torch
from torch import nn

MODEL_NAMES = ("Logistic", "Exposure logistic", "GNN")
FEATURE_NAMES = ("active", "log in-degree (standardized)",
                 "log out-degree (standardized)", "elapsed / fitting duration")


class Features:
    def __init__(self, graph, seed_hour=24, fit_end=72):
        graph = sparse.csr_matrix(graph, dtype=np.float32)
        if graph.shape[0] != graph.shape[1] or fit_end <= seed_hour:
            raise ValueError("Require square graph and fit_end > seed_hour")
        if not np.isfinite(graph.data).all() or np.any(graph.data < 0):
            raise ValueError("Graph weights must be finite and nonnegative")
        degree = np.asarray(graph.sum(axis=0)).ravel()
        self.incoming = (sparse.diags(1 / np.maximum(degree, 1)) @ graph.T).tocsr()
        self.n_nodes = graph.shape[0]
        raw = np.log1p(np.column_stack((degree, np.asarray(graph.sum(axis=1)).ravel())))
        # Static topology is available at training time for every sampled node.
        self.degree_mean = raw.mean(axis=0)
        self.degree_scale = np.maximum(raw.std(axis=0), 1e-6)
        self.static = ((raw - self.degree_mean) / self.degree_scale).astype(np.float32)
        self.neighbor_static = self.incoming @ self.static
        self.has_incoming = np.asarray(self.incoming.sum(axis=1)).ravel()
        self.seed_hour, self.fit_end = seed_hour, fit_end

    def inputs(self, active, hour, model):
        """Return runs x nodes x features, always using the pre-update state."""
        if model not in MODEL_NAMES:
            raise ValueError(f"Unknown model: {model}")
        active = np.asarray(active, dtype=np.float32)
        if active.ndim == 1:
            active = active[None, :]
        if active.ndim != 2 or active.shape[1] != self.n_nodes:
            raise ValueError("Expected active states shaped (runs, nodes)")
        runs = len(active)
        base = np.empty((runs, self.n_nodes, 4), dtype=np.float32)
        base[:, :, 0] = active
        base[:, :, 1:3] = self.static
        base[:, :, 3] = (hour - self.seed_hour) / (self.fit_end - self.seed_hour)
        if model == "Logistic":
            return base
        exposure = (self.incoming @ active.T).T
        if model == "Exposure logistic":
            return np.concatenate((base, exposure[:, :, None]), axis=2)
        neighbors = np.empty_like(base)
        neighbors[:, :, 0] = exposure
        neighbors[:, :, 1:3] = self.neighbor_static
        neighbors[:, :, 3] = base[:, :, 3] * self.has_incoming
        return np.concatenate((base, neighbors), axis=2)


class AdoptionModel(nn.Module):
    def __init__(self, name, initial_rate, hidden=16):
        super().__init__()
        if name not in MODEL_NAMES or not 0 < initial_rate < 1:
            raise ValueError("Expected a known model and an adoption rate strictly between 0 and 1")
        self.name = name
        if name == "GNN":
            self.network = nn.Sequential(nn.Linear(8, hidden), nn.ReLU(), nn.Linear(hidden, 1))
            final = self.network[-1]
        else:
            self.network = nn.Linear(4 if name == "Logistic" else 5, 1)
            final = self.network
        nn.init.zeros_(final.weight)
        nn.init.constant_(final.bias, float(np.log(initial_rate / (1 - initial_rate))))
        self.register_buffer("calibration_bias", torch.tensor(0.0))

    def forward(self, x):
        return self.network(x).squeeze(-1)

    def probabilities(self, x):
        return torch.sigmoid(self(x) + self.calibration_bias)


def transition(first_hours, hour):
    """At boundary h, active means first RT < h; label is first RT in [h,h+1)."""
    first_hours = np.asarray(first_hours)
    active = first_hours < hour
    return active, ~active, ((first_hours >= hour) & (first_hours < hour + 1))


@torch.inference_mode()
def ensemble(model, features, seeds, end_hour=168, runs=50, seed=10042):
    """Autonomous synchronous updates; there is deliberately no label argument."""
    seeds = np.asarray(seeds, dtype=bool)
    if seeds.shape != (features.n_nodes,) or runs < 1 or end_hour < features.seed_hour:
        raise ValueError("Incompatible seeds, runs, or end hour")
    model.eval()
    active = np.tile(seeds, (runs, 1))
    rngs = [np.random.default_rng(seed + i) for i in range(runs)]
    counts = np.empty((runs, end_hour - features.seed_hour + 1), dtype=np.int32)
    counts[:, 0] = active.sum(axis=1)
    for step, hour in enumerate(range(features.seed_hour, end_hour), 1):
        x = torch.from_numpy(features.inputs(active, hour, model.name))
        probability = model.probabilities(x).numpy()
        uniforms = np.stack([rng.random(features.n_nodes) for rng in rngs])
        active |= uniforms < probability
        counts[:, step] = active.sum(axis=1)
    return counts
