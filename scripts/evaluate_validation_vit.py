"""Paired, single-request ViT evaluation after validation selection and calibration.

Use the same timer as the residual-network measurements. On each test image
randomize the order of the eight depth/arm combinations. No choices about
weights, calibration, or route depth depend on test outcomes.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import benchmark_contracts as cost
from scripts.train_validation_vit import BEST, DEPTHS, MODEL, SEED, SplitVisionTransformer
from spac.tests.run_context import runtime

ARMS = ("plain", "s_W0", "s_W1", "s_W2")
WARMUP = 30
RELEASE = ROOT / "results/rq3_encoding_contract/vit_validation_20261225"


def summarize(rows):
    if {int(r["N"]) for r in rows} != set(DEPTHS):
        raise ValueError("Incomplete depth grid")
    result, reference = {}, None
    for n in DEPTHS:
        subset = [r for r in rows if int(r["N"]) == n]
        stats = cost.summarize(subset, arms=ARMS)
        plain = {int(r["index"]): (int(r["label"]), int(r["prediction"]))
                 for r in subset if r["arm"] == "plain"}
        if sorted(plain) != list(range(len(plain))) or (reference is not None and plain != reference):
            raise ValueError("Expected matching plain outputs on the complete ordered index set")
        reference = plain
        transitions = {"correct_to_wrong": 0, "wrong_to_correct": 0, "wrong_to_other_wrong": 0}
        for row in subset:
            label, initial = plain[int(row["index"])]
            prediction = int(row["prediction"])
            if int(row["label"]) != label:
                raise ValueError("Unpaired labels")
            if prediction != initial:
                if row["arm"] != "s_W1":
                    raise ValueError("FP32 forwarding changed a prediction")
                if initial == label:
                    transitions["correct_to_wrong"] += 1
                elif prediction == label:
                    transitions["wrong_to_correct"] += 1
                else:
                    transitions["wrong_to_other_wrong"] += 1
        result[str(n)] = {"arms": stats, "w1_changes": transitions}
    return result


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=RELEASE, help="folder with frozen weights and scales")
    parser.add_argument("--out", type=Path, required=True, help="fresh result folder")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new destination")
    torch.set_num_threads(2)
    selection = json.loads((args.selection / "selection.json").read_text(encoding="utf-8"))
    sha = cost.sha256_file(args.selection / BEST)
    if selection["model"] != MODEL or sha != selection["checkpoint_sha256"]:
        raise ValueError("Model or checkpoint differs from the frozen selection")
    model = SplitVisionTransformer(**MODEL)
    model.load_state_dict(torch.load(args.selection / BEST, map_location="cpu", weights_only=True))
    model.eval()
    prepared = {}
    sample = torch.zeros(1, 3, 32, 32)
    for n in DEPTHS:
        edge = selection["edges"][str(n)]
        shards = [s.eval() for s in model.split(n)]
        routes = cost.register(shards, sample, edge["steps"], arms=ARMS)
        if [list(s) for s in routes["s_W1"].edge_shapes[1:]] != edge["shapes"]:
            raise ValueError("Split differs from calibration")
        prepared[n] = shards, routes

    ds = cost.load_test_split()
    if len(ds) != 10000:
        raise ValueError("Expected the official CIFAR-10 test split")
    rng = random.Random(SEED)
    indices = list(range(len(ds)))
    rng.shuffle(indices)
    rows = []
    for trial in range(-WARMUP, len(indices)):
        index = indices[trial % len(indices)]
        image, label = ds[index]
        x = image.unsqueeze(0)
        order = [(n, arm) for n in DEPTHS for arm in ARMS]
        rng.shuffle(order)
        for position, (n, arm) in enumerate(order):
            shards, routes = prepared[n]
            record = cost.measure(arm, routes[arm], shards, x)
            if trial >= 0:
                rows.append({"trial": trial, "position": position, "index": index, "label": label, "N": n, **record})
        if trial >= 0 and (trial + 1) % 1000 == 0:
            print(f"Completed {trial + 1} test images across both depths", flush=True)

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(), "environment": runtime("cpu"),
        "checkpoint_sha256": sha, "seed": SEED, "warmup_per_arm": WARMUP, "images": len(ds),
        "order": "Shuffled test indices, shuffled (depth, arm) order per image",
        "scope": "One CPU request at a time, batch one, pre-registered routes. "
                 "Total includes session, chain, verification and label readout. Tensor bytes exclude framing and proof.",
        "depths": summarize(rows),
    }
    args.out.mkdir(parents=True)
    with (args.out / "requests.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} requests to {args.out}")


if __name__ == "__main__":
    main()
