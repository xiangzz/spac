"""Hold both C7 forward passes fixed while changing only the archived scales."""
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

from spac.tests.b3_c5_numeric import codes_of
from spac.tests.b3_c7_mixedstack import capture_acts, mixed_stack
from spac.tests.b3_utils import CKPT, load_split_model, sha256_file
from spac.tests.run_context import runtime

RQ3 = ROOT / "results/rq3_encoding_contract"
SOURCES = {
    "original": "mixed_stack_b3_c7/b3_c7_results.json",
    "replication": "replication_20261225/s/b3_c7.json",
}


def compare(ref, mixed, steps):
    counts = []
    for x, y, step in zip(ref, mixed, steps, strict=True):
        if x.shape != y.shape:
            raise ValueError("Reference and mixed tensors differ in shape")
        matches = sum(
            np.array_equal(codes_of(a.unsqueeze(0), step), codes_of(b.unsqueeze(0), step))
            for a, b in zip(x, y, strict=True)
        )
        counts.append(matches)
    return counts


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", required=True, type=Path, help="new JSON file")
    args = parser.parse_args()
    if torch.device(args.device).type != "cuda" or not torch.cuda.is_available():
        parser.error("C7 requires CUDA")
    if args.out.exists():
        parser.error("Choose a new output file")
    torch.set_num_threads(2)
    indices = list(range(1024, 1152))
    sha = sha256_file(CKPT)
    records = {key: json.loads((RQ3 / filename).read_text(encoding="utf-8"))
               for key, filename in SOURCES.items()}
    if any(v["asset"]["sha256"] != sha for v in records.values()):
        raise ValueError("Expected the same trained model for both calibrations")
    mixed = capture_acts(mixed_stack(load_split_model(3)[1], args.device), indices)
    ref = capture_acts(load_split_model(3)[1], indices)
    rows = {}
    for key, record in records.items():
        steps = record["calibration"]["steps"]
        rows[key] = {"source": SOURCES[key], "steps": steps, "matches": compare(ref, mixed, steps)}
    result = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "environment": runtime(args.device), "checkpoint_sha256": sha,
        "input": "CIFAR-10 train[1024:1152], batch 1", "n": len(indices),
        "metric": "C7 exact whole-tensor code matches, shared captures on this host",
        "calibrations": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(result, indent=2) + "\n")
    print(rows)


if __name__ == "__main__":
    main()
