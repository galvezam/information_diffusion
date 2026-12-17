"""One directed mean-aggregation layer and a degree-aware MLP control.

A[u,v] means u influences v. Fixed input messages can be cached exactly for
this one-layer GNN; neither training nor simulation creates a dense adjacency.
"""
import numpy as np
from scipy import sparse
import torch
from torch import nn

MODEL_NAMES = ("MLP", "GNN", "GNN shuffled")
FEATURE_NAMES = ("adopted", "adopted in previous hour", "log in-degree",
                 "log out-degree", "population adopted fraction",
                 "population new-adopter fraction in previous hour")


class Features:
    def __init__(self, graph, shuffle_seed=2026):
        graph = sparse.csr_matrix(graph, dtype=np.float32)
        if not graph.shape[0] or graph.shape[0] != graph.shape[1]:
            raise ValueError("Expected a nonempty square graph")
        if not np.isfinite(graph.data).all() or np.any(graph.data < 0):
            raise ValueError("Expected finite nonnegative edges")
        self.n_nodes = graph.shape[0]
        degree = np.asarray(graph.sum(axis=0)).ravel()
        self.incoming = (sparse.diags(1 / np.maximum(degree, 1)) @ graph.T).tocsr()
        raw = np.log1p(np.column_stack((degree, np.asarray(graph.sum(axis=1)).ravel())))
        self.static = ((raw - raw.mean(0)) / np.maximum(raw.std(0), 1e-6)).astype(np.float32)
        self.permutation = np.random.default_rng(shuffle_seed).permutation(self.n_nodes)

    def inputs(self, history, hour, name):
        if name not in MODEL_NAMES:
            raise ValueError(f"Unknown model: {name}")
        history = np.asarray(history, dtype=float)
        if history.ndim == 1:
            history = history[None, :]
        if history.ndim != 2 or history.shape[1] != self.n_nodes or np.isnan(history).any():
            raise ValueError("Expected adoption times shaped (runs, nodes), infinity for inactive")
        active = history < hour
        recent = active & (history >= hour - 1)
        x = np.empty((*history.shape, 6), dtype=np.float32)
        x[:, :, 0], x[:, :, 1] = active, recent
        x[:, :, 2:4] = self.static
        x[:, :, 4] = active.mean(1)[:, None]
        x[:, :, 5] = recent.mean(1)[:, None]
        if name == "MLP":
            return x
        source = x[:, :, :4]
        if name == "GNN shuffled":
            # Same aggregation sizes and parameter count, broken source identities.
            source = source[:, self.permutation, :]
        messages = self.incoming @ source.transpose(1, 0, 2).reshape(self.n_nodes, -1)
        messages = messages.reshape(self.n_nodes, len(history), 4).transpose(1, 0, 2)
        return np.concatenate((x, messages), axis=-1)


class AdoptionModel(nn.Module):
    def __init__(self, name, initial_rate, hidden=16):
        super().__init__()
        if name not in MODEL_NAMES or not 0 < initial_rate < 1:
            raise ValueError("Expected a known model and initial_rate in (0,1)")
        self.name = name
        self.network = nn.Sequential(nn.Linear(6 if name == "MLP" else 10, hidden),
                                     nn.ReLU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.constant_(self.network[-1].bias, float(np.log(initial_rate / (1 - initial_rate))))

    def forward(self, x):
        return self.network(x).squeeze(-1)


@torch.inference_mode()
def rollout(model, features, observed_history, origin, end, runs=50, seed=10042):
    """First censor the input at origin; every subsequent state is simulated.

    Return cumulative counts and first-adoption times for every run and user.
    Decisions are synchronous: a new adopter influences neighbors next hour.
    """
    observed_history = np.asarray(observed_history, dtype=float)
    if observed_history.shape != (features.n_nodes,) or runs < 1 or end <= origin:
        raise ValueError("Incompatible history, runs, or forecast boundaries")
    history = np.tile(np.where(observed_history < origin, observed_history, np.inf), (runs, 1))
    rng = np.random.default_rng(seed)
    counts = np.empty((runs, end - origin + 1), dtype=np.int32)
    counts[:, 0] = (history < origin).sum(1)
    model.eval()
    for step, hour in enumerate(range(origin, end), 1):
        x = torch.from_numpy(features.inputs(history, hour, model.name))
        probability = torch.sigmoid(model(x)).numpy()
        new = (history >= hour) & (rng.random(history.shape) < probability)
        history[new] = hour + .5
        counts[:, step] = (history < hour + 1).sum(1)
    return counts, history
