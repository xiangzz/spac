"""Paired, serial CPU measurements on clean CIFAR-10 requests.

Use the trained three-hop split with a common FP32 input and a pre-enrolled
route. Plain performs FP32 packing/unpacking, with no digests or proof. The
authenticated arms use the released run_chain and verify functions unchanged.
Only tensor payloads are counted. No networking or JSON framing is simulated.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import secrets
import sys
from time import perf_counter_ns

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spac.protocol.chain import run_chain, verify
from spac.protocol.encoding import recv_tensor, wire_bytes, wire_digest
from spac.tests.b3_c5_w1gate import test_dataset as load_test_split
from spac.tests.b3_utils import (
    CKPT, build_real_session, load_split_model, sha256_file, stratified_test_indices,
)
from spac.tests.run_context import runtime
from spac.tests.session_utils import sid_from_nonce

PHASES = ("session", "chain", "verify", "readout", "total")
ARMS = ["plain"] + [f"{s}_{m}" for s in ("s", "f2") for m in ("W0", "W1", "W2")]
ARCHIVE = ROOT / "results/rq3_encoding_contract/replication_20261225"


def register(shards, sample, steps, arms=ARMS):
    # Compute invariant shapes, weight claims and keys once, outside requests.
    routes = {}
    for arm in arms[1:]:
        scheme, mode = arm.split("_")
        routes[arm] = build_real_session(scheme, shards, sample, ["W0"] + [mode] * len(shards), steps)
    routes["plain"] = routes["s_W0"]  # only use its codec and shape descriptors
    return routes


def new_session(route, x):
    cfg = route.edge_cfgs[0]
    pin = wire_digest(cfg, wire_bytes(cfg, x), route.edge_shapes[0])
    sid = sid_from_nonce(secrets.token_bytes(32), b"2099-01-01T00:00:00Z",
                         route.route_id, b"spac-b3-v1", pin)
    return replace(route, sid=sid, registered_input_digest=pin)


def plain_fp32(route, shards, x):
    acts = [x]
    payload = wire_bytes(route.edge_cfgs[0], x)
    for i, shard in enumerate(shards):
        x = shard(recv_tensor(route.edge_cfgs[i], payload, route.edge_shapes[i]))
        acts.append(x)
        payload = wire_bytes(route.edge_cfgs[i + 1], x)
    return acts, payload


def measure(arm, route, shards, x):
    t0 = perf_counter_ns()
    if arm == "plain":
        t1 = t0
        acts, payload = plain_fp32(route, shards, x)
        t2 = t3 = perf_counter_ns()
        accepted = None
    else:
        session = new_session(route, x)
        t1 = perf_counter_ns()
        proof, acts, payload = run_chain(session.scheme, session, shards, x)
        t2 = perf_counter_ns()
        accepted, reason = verify(proof, session, payload)
        t3 = perf_counter_ns()
        if not accepted:
            raise RuntimeError(f"{arm} rejected a clean input: {reason}")
    prediction = int(recv_tensor(route.edge_cfgs[-1], payload, route.edge_shapes[-1]).argmax())
    t4 = perf_counter_ns()
    # Count actual packed tensor lengths off the clock. Proof fields and strings
    # are in-memory structures here and are never counted as network traffic.
    sizes = [len(wire_bytes(cfg, act)) for cfg, act in zip(route.edge_cfgs, acts, strict=True)]
    if sizes[-1] != len(payload):
        raise ValueError("Delivered output differs in size")
    return {
        "arm": arm, "prediction": prediction, "accepted": None if accepted is None else int(accepted),
        "input_bytes": sizes[0], "intermediate_bytes": sum(sizes[1:-1]), "output_bytes": sizes[-1],
        "session_ns": t1 - t0, "chain_ns": t2 - t1, "verify_ns": t3 - t2,
        "readout_ns": t4 - t3, "total_ns": t4 - t0,
    }


def summarize(rows, arms=ARMS):
    if {row["arm"] for row in rows} != set(arms):
        raise ValueError("Unpaired or unexpected arms")
    plain = {r["index"]: int(r["prediction"]) for r in rows if r["arm"] == "plain"}
    result = {}
    for arm in arms:
        subset = [r for r in rows if r["arm"] == arm]
        if not plain or len(subset) != len(plain) or {r["index"] for r in subset} != set(plain):
            raise ValueError(f"Unpaired data for {arm}")
        if any(sum(int(r[f"{p}_ns"]) for p in PHASES[:-1]) != int(r["total_ns"]) for r in subset):
            raise ValueError("Phase times do not add up")
        sizes = {tuple(int(r[k + "_bytes"]) for k in ("input", "intermediate", "output")) for r in subset}
        if len(sizes) != 1:
            raise ValueError("Unexpected variable payload")
        ms = {p: np.array([int(r[p + "_ns"]) for r in subset]) / 1e6 for p in PHASES}
        result[arm] = {
            "n": len(subset),
            "accepted": None if arm == "plain" else sum(int(r["accepted"]) for r in subset),
            "correct": sum(int(r["prediction"]) == int(r["label"]) for r in subset),
            "changed_vs_plain": sum(int(r["prediction"]) != plain[r["index"]] for r in subset),
            "tensor_bytes_input_intermediate_output": list(sizes.pop()),
            "median_ms": {p: round(float(np.median(v)), 6) for p, v in ms.items()},
            "p95_total_ms": round(float(np.percentile(ms["total"], 95)), 6),
            "serial_per_second": round(1000 / float(np.mean(ms["total"])), 3),
        }
    return result


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new directory for observations and summary")
    parser.add_argument("--per-class", type=int, default=100, choices=range(1, 101), metavar="1..100")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=30, help="discarded requests per arm")
    args = parser.parse_args()
    if args.out.exists() or args.warmup < 0 or args.threads < 1:
        parser.error("Use a fresh output path, positive thread count and nonnegative warmup")
    torch.set_num_threads(args.threads)
    rng = random.Random(args.seed)
    calibration = json.loads((ARCHIVE / "s/b3_c5.json").read_text(encoding="utf-8"))
    sha = sha256_file(CKPT)
    if sha != calibration["asset"]["sha256"]:
        raise ValueError("Checkpoint and calibration differ")
    steps = calibration["calibration"]["steps"]
    _, shards, _, _ = load_split_model(3)
    ds = load_test_split()
    indices = stratified_test_indices(args.per_class)
    if len(set(indices)) != 10 * args.per_class:
        raise ValueError("Missing or duplicate samples")
    rng.shuffle(indices)
    routes = register(shards, ds[indices[0]][0].unsqueeze(0), steps)
    rows = []
    for trial in range(-args.warmup, len(indices)):
        idx = indices[trial % len(indices)]
        image, label = ds[idx]
        x = image.unsqueeze(0)
        order = ARMS.copy()
        rng.shuffle(order)
        for position, arm in enumerate(order):
            row = measure(arm, routes[arm], shards, x)
            if trial >= 0:
                rows.append({"trial": trial, "position": position, "index": idx, "label": label, **row})
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "environment": runtime("cpu"), "seed": args.seed, "per_class": args.per_class,
        "warmup_per_arm": args.warmup, "checkpoint_sha256": sha, "steps": steps,
        "scope": "CPU in-process, one request at a time, pre-enrolled route, input ready to label. "
                 "Payload lengths exclude proofs and framing. Plain has no session or verification.",
        "arms": summarize(rows),
    }
    args.out.mkdir(parents=True)
    with (args.out / "requests.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for key, entry in report["arms"].items():
        print(key, entry)


if __name__ == "__main__":
    main()
