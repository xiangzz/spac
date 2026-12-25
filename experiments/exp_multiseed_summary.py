"""Reaggregate historical RQ1 observations and run current numerical and timing grids.

The original RQ1 comparator used a separate reference execution. Its rows
cannot be relabelled as results from the current proof verifier.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import csv
from pathlib import Path
import json
import math
from typing import Dict, List

import numpy as np

from src.config import RESULTS_DIR
from experiments.exp3_quant import run_exp3
from experiments.exp4_overhead import run_exp4


DEFAULT_SEEDS = [42, 52, 62, 72, 82]
BYTE_FIELDS = ("delta_B_raw_bytes", "delta_B_protocol_bytes", "P_serialized_bytes")


RQ1 = Path(__file__).resolve().parents[1] / "results" / "rq1_path_compliance"


def archived_rq1(seed, experiment):
    """Return only observed rows for one published seed, with explicit sample counts."""
    with (RQ1 / f"multiseed_{experiment}_raw.csv").open(encoding="utf-8", newline="") as f:
        rows = [row for row in csv.DictReader(f) if int(row["seed"]) == seed]
    if experiment == "exp1":
        if len(rows) != 252 or any(int(r["num_samples"]) != 200 for r in rows):
            raise ValueError(f"Missing primary proxy observations for seed {seed}")
    elif experiment == "exp2":
        if len(rows) != 12 or any(float(r["valid_samples"]) + float(r["failed_samples"]) != 200 for r in rows):
            raise ValueError(f"Missing topology observations for seed {seed}")
    else:
        raise ValueError("Expected exp1 or exp2")
    return rows


def _write_csv(path: str, rows: List[dict], fieldnames: List[str]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fieldnames} for row in rows)


def _read_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _summarize(
    rows: List[dict],
    group_keys: List[str],
    metric_keys: List[str],
) -> List[dict]:
    groups: Dict[tuple, List[dict]] = {}
    for row in rows:
        key = tuple(row[k] for k in group_keys)
        groups.setdefault(key, []).append(row)

    out = []
    for key, items in groups.items():
        rec = {k: v for k, v in zip(group_keys, key)}
        n = len(items)
        rec["n_seeds"] = n
        for m in metric_keys:
            vals = np.array([float(x[m]) for x in items], dtype=np.float64)
            mean = float(vals.mean())
            std = float(vals.std(ddof=1)) if n > 1 else 0.0
            ci95 = 1.96 * std / math.sqrt(n) if n > 1 else 0.0
            rec[f"{m}_mean"] = f"{mean:.6f}"
            rec[f"{m}_std"] = f"{std:.6f}"
            rec[f"{m}_ci95"] = f"{ci95:.6f}"
        out.append(rec)
    return out


def run_multiseed_summary(seeds: List[int] = None):
    if seeds is None:
        seeds = DEFAULT_SEEDS

    os.makedirs(RESULTS_DIR, exist_ok=True)

    exp1_raw = []
    exp2_raw = []
    exp3_raw = []
    exp3_theory_raw = []
    exp4_raw = []

    for s in seeds:
        print(f"\n=== Seed {s} ===")

        print("  reading archived proxy observations (reference comparator) ...")
        exp1_rows = archived_rq1(s, "exp1")
        for r in exp1_rows:
            rr = dict(r)
            rr["seed"] = s
            rr["ASR_Baseline_A"] = float(rr["ASR_Baseline_A"])
            rr["FAR_Method_C"] = float(rr["FAR_Method_C"])
            rr["delta"] = float(rr["delta"])
            rr["num_samples"] = int(r["num_samples"])
            exp1_raw.append(rr)

        print("  reading archived topology observations (reference comparator) ...")
        exp2_rows = archived_rq1(s, "exp2")
        for r in exp2_rows:
            rr = dict(r)
            rr["seed"] = s
            rr["FAR_Method_C"] = float(rr["FAR_Method_C"])
            rr["valid_samples"] = float(rr["valid_samples"])
            rr["failed_samples"] = float(rr["failed_samples"])
            exp2_raw.append(rr)

        print("  running exp3_quant ...")
        exp3_rows = run_exp3(base_seed=s, num_samples=64, device_arg="cpu")
        exp3_summary = _read_json(os.path.join("results", "exp3_quant_summary.json"))
        for r in exp3_rows:
            rr = dict(r)
            rr["seed"] = s
            rr["QMatch"] = float(rr["QMatch"])
            rr["FRR"] = float(rr["FRR"])
            exp3_raw.append(rr)
        for r in exp3_summary["theory_rows"]:
            rr = dict(r)
            rr["seed"] = s
            rr["Bound_theory"] = float(rr["Bound_theory"])
            rr["delta_QMatch"] = float(rr["delta_QMatch"])
            rr["SA1_phase_deviation"] = float(rr["SA1_phase_deviation"])
            rr["SA2_channel_correlation"] = float(rr["SA2_channel_correlation"])
            exp3_theory_raw.append(rr)

        print("  running exp4_overhead ...")
        exp4_rows = run_exp4(base_seed=s)
        for r in exp4_rows:
            rr = dict(r)
            rr["seed"] = s
            rr["T_plain_ms"] = float(rr["T_plain_ms"])
            rr["T_auth_ms"] = float(rr["T_auth_ms"])
            rr["delta_T_ms"] = float(rr["delta_T_ms"])
            for field in BYTE_FIELDS:
                rr[field] = float(rr[field])
            exp4_raw.append(rr)

    # Raw CSV
    _write_csv(
        os.path.join(RESULTS_DIR, "multiseed_exp1_raw.csv"),
        exp1_raw,
        ["seed", "model", "N", "attack", "delta", "ASR_Baseline_A", "FAR_Method_C", "num_samples"],
    )
    _write_csv(
        os.path.join(RESULTS_DIR, "multiseed_exp2_raw.csv"),
        exp2_raw,
        ["seed", "N", "topology_profile", "attack_type", "FAR_Method_C", "valid_samples", "failed_samples"],
    )
    _write_csv(
        os.path.join(RESULTS_DIR, "multiseed_exp3_raw.csv"),
        exp3_raw,
        ["seed", "model", "N", "encoding", "QMatch", "FRR"],
    )
    _write_csv(
        os.path.join(RESULTS_DIR, "multiseed_exp3_theory_raw.csv"),
        exp3_theory_raw,
        [
            "seed",
            "model",
            "N",
            "encoding",
            "Bound_theory",
            "delta_QMatch",
            "SA1_phase_deviation",
            "SA2_channel_correlation",
        ],
    )
    _write_csv(
        os.path.join(RESULTS_DIR, "multiseed_exp4_raw.csv"),
        exp4_raw,
        ["seed", "model", "N", "T_plain_ms", "T_auth_ms", "delta_T_ms", *BYTE_FIELDS],
    )

    # Summary CSV
    exp1_summary = _summarize(
        exp1_raw,
        group_keys=["model", "N", "attack", "delta"],
        metric_keys=["ASR_Baseline_A", "FAR_Method_C"],
    )
    _write_csv(
        os.path.join(RESULTS_DIR, "multiseed_exp1_summary.csv"),
        exp1_summary,
        ["model", "N", "attack", "delta", "n_seeds",
         "ASR_Baseline_A_mean", "ASR_Baseline_A_std", "ASR_Baseline_A_ci95",
         "FAR_Method_C_mean", "FAR_Method_C_std", "FAR_Method_C_ci95"],
    )

    exp2_summary = _summarize(
        exp2_raw,
        group_keys=["N", "topology_profile", "attack_type"],
        metric_keys=["FAR_Method_C", "valid_samples", "failed_samples"],
    )
    _write_csv(
        os.path.join(RESULTS_DIR, "multiseed_exp2_summary.csv"),
        exp2_summary,
        ["N", "topology_profile", "attack_type", "n_seeds",
         "FAR_Method_C_mean", "FAR_Method_C_std", "FAR_Method_C_ci95",
         "valid_samples_mean", "valid_samples_std", "valid_samples_ci95",
         "failed_samples_mean", "failed_samples_std", "failed_samples_ci95"],
    )

    exp3_summary = _summarize(
        exp3_raw,
        group_keys=["model", "N", "encoding"],
        metric_keys=["QMatch", "FRR"],
    )
    _write_csv(
        os.path.join(RESULTS_DIR, "multiseed_exp3_summary.csv"),
        exp3_summary,
        ["model", "N", "encoding", "n_seeds",
         "QMatch_mean", "QMatch_std", "QMatch_ci95",
         "FRR_mean", "FRR_std", "FRR_ci95"],
    )

    exp3_theory_summary = _summarize(
        exp3_theory_raw,
        group_keys=["model", "N", "encoding"],
        metric_keys=["Bound_theory", "delta_QMatch", "SA1_phase_deviation", "SA2_channel_correlation"],
    )
    _write_csv(
        os.path.join(RESULTS_DIR, "multiseed_exp3_theory_summary.csv"),
        exp3_theory_summary,
        [
            "model",
            "N",
            "encoding",
            "n_seeds",
            "Bound_theory_mean",
            "Bound_theory_std",
            "Bound_theory_ci95",
            "delta_QMatch_mean",
            "delta_QMatch_std",
            "delta_QMatch_ci95",
            "SA1_phase_deviation_mean",
            "SA1_phase_deviation_std",
            "SA1_phase_deviation_ci95",
            "SA2_channel_correlation_mean",
            "SA2_channel_correlation_std",
            "SA2_channel_correlation_ci95",
        ],
    )

    exp4_summary = _summarize(
        exp4_raw,
        group_keys=["model", "N"],
        metric_keys=["T_plain_ms", "T_auth_ms", "delta_T_ms", *BYTE_FIELDS],
    )
    _write_csv(
        os.path.join(RESULTS_DIR, "multiseed_exp4_summary.csv"),
        exp4_summary,
        ["model", "N", "n_seeds",
         "T_plain_ms_mean", "T_plain_ms_std", "T_plain_ms_ci95",
         "T_auth_ms_mean", "T_auth_ms_std", "T_auth_ms_ci95",
         "delta_T_ms_mean", "delta_T_ms_std", "delta_T_ms_ci95",
         *(f"{field}_{stat}" for field in BYTE_FIELDS for stat in ("mean", "std", "ci95"))],
    )

    print("\nSaved multiseed raw and summary CSVs to results/.")


if __name__ == "__main__":
    print("=" * 72)
    print("Archived exp1/exp2 summaries + fresh exp3/exp4 measurements")
    print("=" * 72)
    run_multiseed_summary()
