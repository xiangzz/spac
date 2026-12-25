"""Measure the current primary proof generator with five paired CPU seeds."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
import sys

import torch
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.exp4_overhead import MODEL_ORDER, run_exp4
from spac.tests.run_context import runtime
from src.config import TOPOLOGY_DEPTHS

SEEDS = (42, 52, 62, 72, 82)
TIMES = ("T_plain_ms", "T_auth_ms", "delta_T_ms", "T_verify_ms")
BYTES = ("delta_B_raw_bytes", "delta_B_protocol_bytes", "P_serialized_bytes",
         "y_bytes", "z_bytes", "proof_items_bytes")


def summarize(rows, samples):
    """Aggregate requests within seed first. The sampling unit for intervals is the seed."""
    groups = defaultdict(list)
    for row in rows:
        key = row["model"], int(row["N"]), int(row["seed"])
        groups[key].append(row)
        if abs(float(row["T_auth_ms"]) - float(row["T_plain_ms"]) - float(row["delta_T_ms"])) > 1.1e-6:
            raise ValueError("Unpaired latency delta")
        raw, meta, proof, output, state, records = (int(row[k]) for k in BYTES)
        if raw != 128 * key[1] or meta != state + records or proof != meta + output:
            raise ValueError("Inconsistent byte units")
    seed_rows, summary = [], []
    for model in MODEL_ORDER:
        for n in TOPOLOGY_DEPTHS:
            cell = []
            for seed in SEEDS:
                group = groups.pop((model, n, seed))
                if sorted(int(r["run_index"]) for r in group) != list(range(samples)):
                    raise ValueError("Incomplete timing grid")
                if any(r["first"] != ("auth" if int(r["run_index"]) % 2 else "plain") for r in group):
                    raise ValueError("Unexpected order")
                measures = {k: statistics.fmean(float(r[k]) for r in group) for k in TIMES + BYTES}
                cell.append(measures)
                seed_rows.append({"seed": seed, "model": model, "N": n, "num_samples": samples,
                                  **{k: round(v, 9) for k, v in measures.items()}})
            record = {"model": model, "N": n, "n_seeds": len(cell), "num_samples": samples}
            for k in TIMES + BYTES:
                values = [r[k] for r in cell]
                if k in BYTES and len(set(values)) != 1:
                    raise ValueError(f"Inconsistent {k} across seeds")
                record[k + "_mean"] = round(statistics.fmean(values), 9)
                if k in TIMES:
                    sd = statistics.stdev(values)
                    record[k + "_std"] = round(sd, 9)
                    record[k + "_ci95"] = round(float(t.ppf(0.975, len(cell)-1)) * sd / math.sqrt(len(cell)), 9)
            summary.append(record)
    if groups:
        raise ValueError("Unexpected extra timing configurations")
    return seed_rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="fresh results directory")
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=30)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new destination")
    torch.set_num_threads(2)
    raw = []
    for seed in SEEDS:
        run_exp4(seed, args.samples, args.warmup, "cpu", request_log=raw)
    means, summary = summarize(raw, args.samples)
    args.out.mkdir(parents=True)
    for name, group in (("requests", raw), ("by_seed", means), ("summary", summary)):
        with (args.out / f"{name}.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(group[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(group)
    config = {
        "generated_utc": datetime.now(timezone.utc).isoformat(), "environment": runtime("cpu"),
        "seeds": SEEDS, "samples_per_seed_cell": args.samples, "warmup_per_seed_cell": args.warmup,
        "requests": len(raw), "verified_and_equal_to_plain": len(raw),
        "model_source": "Seeded weights, synthetic inputs, batch one, evaluation mode",
        "protocol": "src recursive state, INT8 digest of floating activations",
        "timer": "Alternating plain/authenticated order. Session setup excluded, verify timed separately.",
        "interval": "Two-sided 95% Student t over five seed means, df=4",
    }
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(raw)} paired measurements in {args.out}")


if __name__ == "__main__":
    main()
