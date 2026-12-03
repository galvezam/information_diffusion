"""Compact exports, reproducibility fingerprints, and guarded baseline loading."""
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest(root, config, graph_info, node_ids, notebook_path="experiments/gnn/analysis.ipynb"):
    origin, train_end, validation_end, fit_end, end = (
        config[k] for k in ("seed_hour", "train_end", "validation_end", "fit_end", "end_hour"))
    source_paths = ["diffusion/data.py", "diffusion/evaluation.py", "pyproject.toml", "uv.lock"]
    source_paths += [str(p.relative_to(root)) for p in sorted((root / "experiments/gnn").glob("*.py"))]
    source_paths.append(notebook_path)
    return dict(config=config, graph={k: v for k, v in graph_info.items() if k != "signature"},
        node_order_sha256=hashlib.sha256(np.asarray(node_ids, dtype="<i4").tobytes()).hexdigest(),
        input_sha256={p.name: sha256(p) for p in sorted((root / "data").glob("*.gz"))},
        source_sha256={p: sha256(root / p) for p in source_paths},
        packages={p: importlib.metadata.version(p) for p in ("numpy", "scipy", "pandas", "torch", "matplotlib")},
        protocol=dict(adoption="actor first RT; active strictly before boundary",
            topology="reversed social edges; topology-only BFS; sorted node IDs",
            training=f"at-risk user-hours h={origin}..{train_end-1}; unweighted BCE",
            selection=f"minimum validation NLL h={train_end}..{validation_end-1} across checkpoints and weight decay",
            calibration=f"offset-only logit calibration h={validation_end}..{fit_end-1}; no refit",
            forecast=f"autonomous from hour {origin}; no observed states injected",
            one_step=f"observed states at h={fit_end}..{end-1}; scored separately",
            external_arrivals="allowed for all learned models, including zero-exposure users",
            uncertainty="10th–90th simulation percentiles; fixed model, not parameter uncertainty",
            status="exploratory: same week already inspected during heuristic work"))


def load_heuristic_reference(root, current_manifest, result):
    """Reject mismatched data/protocol instead of silently comparing another run.

    The legacy snapshot has no node-order hash. Its exact sampling code, input,
    seed, size, edge count, and full observed curve are checked together instead.
    """
    folder = root / "experiments/heuristic/benchmark"
    previous = json.loads((folder / "manifest.json").read_text())
    for key in ("n_nodes", "random_seed", "seed_hour", "fit_end", "end_hour"):
        if current_manifest["config"][key] != previous["config"][key]:
            raise ValueError(f"Heuristic benchmark mismatch: {key}")
    if current_manifest["input_sha256"] != previous["input_sha256"]:
        raise ValueError("Heuristic benchmark mismatch: input hashes")
    for path in ("diffusion/data.py", "diffusion/evaluation.py"):
        if current_manifest["source_sha256"][path] != previous["source_sha256"][path]:
            raise ValueError(f"Heuristic benchmark mismatch: shared code {path}")
    if current_manifest["graph"] != previous["graph"]:
        raise ValueError("Heuristic benchmark mismatch: graph metadata")
    curves = pd.read_csv(folder / "curves.csv")
    if not np.array_equal(curves.hour, result["hours"]) or not np.array_equal(curves.observed, result["observed"]):
        raise ValueError("Heuristic benchmark mismatch: observed curve or boundaries")
    return pd.read_csv(folder / "metrics.csv"), curves


def curve_table(result, fit_end=72):
    table = pd.DataFrame(dict(hour=result["hours"], observed=result["observed"], held_out=result["hours"] > fit_end))
    for name, draws in result["predictions"].items():
        table[f"{name}_mean"] = draws.mean(axis=0)
        table[f"{name}_p10"] = np.quantile(draws, .1, axis=0)
        table[f"{name}_p90"] = np.quantile(draws, .9, axis=0)
    return table


def milestone_table(result, targets=(500, 1000, 2000, 3000)):
    rows = []
    means = {"Observed": result["observed"]}
    means.update({k: v.mean(axis=0) for k, v in result["predictions"].items()})
    for name, values in means.items():
        for target in targets:
            crossed = np.flatnonzero(values >= target)
            rows.append(dict(model=name, adopters=target,
                             hour=float(result["hours"][crossed[0]]) if len(crossed) else np.nan))
    return pd.DataFrame(rows)


def export_result(folder, result, run_manifest, node_ids, first_hours):
    folder.mkdir(parents=True, exist_ok=True)
    for key, filename in (("metrics", "metrics"), ("best", "selected_parameters"),
                          ("tuning", "parameter_search"), ("history", "training_history"),
                          ("one_step", "one_step_metrics"), ("calibration", "calibration"),
                          ("hourly", "one_step_hourly")):
        result[key].to_csv(folder / f"{filename}.csv", index=False)
    curve_table(result, run_manifest["config"]["fit_end"]).to_csv(folder / "curves.csv", index=False)
    milestone_table(result).to_csv(folder / "milestones.csv", index=False)
    pd.DataFrame(dict(node_id=node_ids, first_rt_hour=first_hours, seed=result["seeds"])).to_csv(folder / "sample_nodes.csv", index=False)
    np.savez_compressed(folder / "simulation_draws.npz", **{k.replace(" ", "_"): v for k, v in result["predictions"].items()})
    torch.save({k: v.state_dict() for k, v in result["models"].items()}, folder / "weights.pt")
    (folder / "manifest.json").write_text(json.dumps(run_manifest, indent=2) + "\n")
