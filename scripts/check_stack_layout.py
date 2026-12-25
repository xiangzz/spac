"""C7 numerical sensitivity on the first GPU hop, independent of proof acceptance."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.check_stack_calibration import RQ3, SOURCES
from spac.tests.b3_c5_numeric import codes_of
from spac.tests.b3_c7_mixedstack import mixed_stack
from spac.tests.b3_utils import CKPT, data_batches, load_split_model, sha256_file
from spac.tests.run_context import runtime


def capture(shards, samples, layout=torch.contiguous_format):
    # Keep the downstream CPU layout fixed even when the CUDA layout changes.
    edges = [[] for _ in shards]
    for sample in samples:
        x = sample.contiguous(memory_format=layout)
        for shard, edge in zip(shards, edges, strict=True):
            x = shard(x).contiguous()
            edge.append(x.clone())
    return [torch.cat(group) for group in edges]


def compare(reference, mixed, steps):
    result = []
    for i, (a, b, step) in enumerate(zip(reference, mixed, steps, strict=True), 1):
        differences = [int(np.count_nonzero(codes_of(x[None], step) != codes_of(y[None], step)))
                       for x, y in zip(a, b, strict=True)]
        result.append({"edge": i, "matches": differences.count(0), "changed_codes": sum(differences),
                       "changed_codes_per_input": differences})
    return result


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or torch.device(args.device).type != "cuda" or not torch.cuda.is_available():
        parser.error("Choose an available CUDA device and a new output file")
    torch.set_num_threads(2)
    sha = sha256_file(CKPT)
    records = {k: json.loads((RQ3 / src).read_text(encoding="utf-8")) for k, src in SOURCES.items()}
    if not all(record["asset"]["sha256"] == sha for record in records.values()):
        raise ValueError("Inconsistent checkpoints")
    samples = [x for x, _ in data_batches(list(range(1024, 1152)), batch=1)]
    ref = capture(load_split_model(3)[1], samples)
    before = torch.backends.cudnn.allow_tf32
    trials = []
    try:
        for name, fmt in (("contiguous", torch.contiguous_format), ("channels_last", torch.channels_last)):
            for allow in (False, True):
                torch.backends.cudnn.allow_tf32 = allow
                shards = mixed_stack(load_split_model(3)[1], args.device)
                shards[0].inner.to(memory_format=fmt)
                mixed = capture(shards, samples, fmt)
                measurements = {k: compare(ref, mixed, record["calibration"]["steps"])
                                for k, record in records.items()}
                row = {
                    "gpu_layout": name, "input_stride": list(samples[0].contiguous(memory_format=fmt).stride()),
                    "first_weight_stride": list(next(shards[0].parameters()).stride()),
                    "environment": runtime(args.device), "measurements": measurements,
                }
                trials.append(row)
                print(name, allow, {k: [edge["matches"] for edge in v] for k, v in measurements.items()})
    finally:
        torch.backends.cudnn.allow_tf32 = before
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(), "checkpoint_sha256": sha,
        "population": "CIFAR-10 train[1024:1152] in index order, batch one", "n": len(samples),
        "scope": "Independent forward passes. Vary first GPU hop layout and cuDNN TF32 permission. "
                 "Use contiguous CPU handoffs and a common CPU FP32 reference. No forwarding decisions.",
        "calibration_sources": SOURCES, "trials": trials,
    }
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
