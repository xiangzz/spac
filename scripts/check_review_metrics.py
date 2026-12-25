"""Recompute local diagnostics and paired label transitions from archived observations."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.exp3_stress_v2 import fixed_grid_reference

RQ3 = ROOT / "results/rq3_encoding_contract"
RQ4 = ROOT / "results/rq4_overhead_ops"
SEEDS = (42, 52, 62, 72, 82)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def boundary_groups():
    raw = rows(RQ3 / "boundary_observations.csv")
    summary = rows(RQ3 / "multiseed_exp3_near_boundary_summary.csv")
    groups = []
    assert len(raw) == 640
    for model in ("mlp", "resnet"):
        for seed in SEEDS:
            cell = [r for r in raw if r["model"] == model and int(r["seed"]) == seed]
            assert sorted(int(r["sample"]) for r in cell) == list(range(64))
            d = torch.tensor([float(r["distance"]) for r in cell], dtype=torch.float32)
            lo, hi = (float(torch.quantile(d, q)) for q in (0.33, 0.67))
            for r in cell:
                x = float(r["distance"])
                assert r["group"] == ("near" if x <= lo else "far" if x >= hi else "mid")
                assert int(r["draws"]) == 4 and 0 <= int(r["mismatches"]) <= 4
                assert int(r["preserved_drift_event"]) == int(
                    bool(int(r["code_preserved"])) and float(r["relative_drift"]) >= 0.05)
            record = dict(model=model, seed=seed, near_cutoff=lo, far_cutoff=hi)
            for group in ("near", "mid", "far"):
                part = [r for r in cell if r["group"] == group]
                record[group] = len(part)
                record[group + "_mismatches"] = sum(int(r["mismatches"]) for r in part)
            record["preserved_drift_events"] = sum(int(r["preserved_drift_event"]) for r in cell)
            groups.append(record)
        subset = [g for g in groups if g["model"] == model]
        print(model, "preserved drift events", sum(g["preserved_drift_events"] for g in subset))
        for group in ("near", "mid", "far"):
            rate = statistics.mean(g[group + "_mismatches"] / (4 * g[group]) for g in subset)
            old = next(r for r in summary if r["model"] == model and r["group"] == group)
            assert abs(rate - float(old["FRR_mean"])) < 1e-6
            print(group, f"{rate:.6f}")
    return groups


def fixed_grid():
    archive = json.loads((RQ3 / "exp3_stress_bounded_bundle.json").read_text(encoding="utf8"))
    assert archive["num_samples"] == 64 and archive["seed"] == 42
    result = []
    for r in archive["rows"]:
        if r["stress_config"] != "int8_reduced_range":
            continue
        eps = float(r["epsilon"])
        reference = fixed_grid_reference(10, eps, 0.5)
        if reference is not None:
            result.append(dict(model=r["model"], N=r["N"], epsilon=eps, coordinates=10,
                               step=0.5, samples=64, QMatch=r["QMatch"], reference=reference,
                               meets_reference=int(float(r["QMatch"]) >= reference)))
    assert len({(r["model"], r["N"], r["epsilon"]) for r in result}) == len(result) == 63
    return result


def transitions():
    requests = rows(RQ4 / "paired_contracts_20261225/requests.csv")
    vit = rows(RQ3 / "vit_validation_20261225/requests.csv")
    for name, depth, source, size in (("ResNet", 3, requests, 1000),
                                      ("ViT", 3, vit, 10000), ("ViT", 5, vit, 10000)):
        arms = {}
        for arm in ("plain", "s_W1"):
            part = [r for r in source if r.get("N", "3") == str(depth) and r["arm"] == arm]
            arms[arm] = {r["index"]: r for r in part}
            assert len(arms[arm]) == len(part) == size
        plain, codes = arms.values()
        assert plain.keys() == codes.keys()
        pairs = []
        for i, original in plain.items():
            current = codes[i]
            assert original["label"] == current["label"] and current["accepted"] == "1"
            pairs.append((original["label"], original["prediction"], current["prediction"]))
        totals = [sum(int(r[f + "_bytes"]) for f in ("input", "intermediate", "output")
                      for r in arm.values()) for arm in arms.values()]
        yield name, depth, pairs, 1 - totals[1] / totals[0]
    full = rows(RQ3 / "replication_20261225/w1_paired.csv")
    assert len({r["index"] for r in full}) == len(full) == 10000
    yield "ResNet", 3, [(r["label"], r["plain"], r["w1_s"]) for r in full], None


def directions(pairs):
    changed = [(y, a, b) for y, a, b in pairs if a != b]
    loss = sum(y == a for y, a, b in changed)
    gain = sum(y == b for y, a, b in changed)
    return loss, gain, len(changed) - loss - gain


def write_rows(name, data):
    with (RQ3 / name).open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true", help="write derived CSVs alongside the archive")
    args = parser.parse_args()
    groups = boundary_groups()
    for row in groups:
        print(row)
    grid = fixed_grid()
    for part in (grid, [r for r in grid if r["epsilon"] > 0]):
        print("Fixed-grid rows meeting reference:", sum(r["meets_reference"] for r in part), "/", len(part))
    changes = []
    for name, depth, pairs, saving in transitions():
        print(name, depth, len(pairs), directions(pairs), "tensor saving", saving)
        for label in ["all", *map(str, range(10))]:
            data = pairs if label == "all" else [p for p in pairs if p[0] == label]
            loss, gain, other = directions(data)
            changes.append(dict(model=name, depth=depth, cohort=len(pairs), label=label,
                                samples=len(data), correct_to_wrong=loss, wrong_to_correct=gain,
                                wrong_to_wrong=other))
    if args.export:
        write_rows("boundary_groups.csv", groups)
        write_rows("fixed_grid_reference.csv", grid)
        write_rows("w1_transitions.csv", changes)
