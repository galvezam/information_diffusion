"""Shared evaluation rules for the Protocol C notebook."""
import numpy as np
from scipy import stats


def holdout(cascades, calibration_indices, count, seed):
    """Sample without replacement from non-calibration cascade IDs."""
    available = np.setdiff1d(np.arange(len(cascades)), calibration_indices)
    if not 0 < count <= len(available):
        raise ValueError("Too few non-calibration cascades")
    indices = np.random.default_rng(seed).choice(available, count, replace=False)
    return [cascades[i] for i in indices]


def run_model(graph, cascades, simulate, *, wrap, runs, seed):
    """Keep every attempt in cascade order, including draws that stop at the seed."""
    rng = np.random.default_rng(seed)
    return [wrap(simulate(graph, c.root, rng), c.root)
            for c in cascades for _ in range(runs)]


def replicate_sizes(observed, simulated):
    """Group consecutive draws by input position. Different cascades may share a root."""
    if not observed or not simulated or len(simulated) % len(observed):
        raise ValueError("Expected the same positive number of draws for every cascade")
    roots = np.array([c.root for c in simulated]).reshape(len(observed), -1)
    if not np.all(roots == np.array([c.root for c in observed])[:, None]):
        raise ValueError("Simulation order differs from observed cascade order")
    return np.array([c.size for c in simulated]).reshape(roots.shape)


def half_time(cascade):
    """Fraction of lifetime when at least half have adopted, counting the seed."""
    if cascade.duration <= 0:
        return 0.0
    return float(cascade.times[(cascade.size - 1) // 2] / cascade.duration)


def score(observed, simulated, n_boot=200, seed=4352):
    """Include seed-only attempts. Bootstrap paired cascades with all their draws."""
    sizes = replicate_sizes(observed, simulated)
    obs = np.array([c.size for c in observed])
    log_obs, log_sim = np.log10(obs), np.log10(sizes)
    t_obs = np.array(list(map(half_time, observed)))
    t_sim = np.array(list(map(half_time, simulated))).reshape(sizes.shape)

    def metrics(idx):
        return (stats.wasserstein_distance(log_obs[idx], log_sim[idx].ravel()),
                np.median(t_sim[idx]) - np.median(t_obs[idx]))

    distance, gap = metrics(np.arange(len(obs)))
    rng = np.random.default_rng(seed)
    draws = [metrics(rng.integers(len(obs), size=len(obs))) for _ in range(n_boot)]
    (w_lo, t_lo), (w_hi, t_hi) = np.percentile(draws, [2.5, 97.5], axis=0)

    def curves(group):
        return np.mean([c.adoption_curve() for c in group], axis=0)

    return dict(W1_logsize=distance, W1_lo=w_lo, W1_hi=w_hi,
                KS=stats.ks_2samp(log_obs, log_sim.ravel()).statistic,
                median_size_obs=np.median(obs), median_size_sim=np.median(sizes),
                d_t50=gap, d_t50_lo=t_lo, d_t50_hi=t_hi,
                d_t50_mean=t_sim.mean() - t_obs.mean(),
                median_t50_obs=np.median(t_obs), median_t50_sim=np.median(t_sim),
                curve_L1=np.abs(curves(observed) - curves(simulated)).mean(),
                rho=stats.spearmanr(obs, sizes.mean(1)).statistic,
                seed_only=np.mean(sizes == 1), cascades=len(obs), runs=sizes.shape[1])


def candidate_mask(samples):
    """Only non-seed nodes are prediction targets, even when a seed appears in other samples."""
    return np.concatenate([np.arange(len(s.y)) != s.root_local for s in samples])


def positive_weight(training):
    y = np.concatenate([s.y for s in training])[candidate_mask(training)]
    if not y.any() or y.all():
        raise ValueError("Training requires both classes among non-seeds")
    return min(float((len(y) - y.sum()) / y.sum()), 50.0)
