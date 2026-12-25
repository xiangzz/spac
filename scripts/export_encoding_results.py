"""Export the S/F2 numerical replication into a fresh directory, never over an archive."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ("b3_c5", "b3_c5_w1gate_full", "b3_c7", "b3_c8")


def collect(logs, scheme):
    records = {}
    for run in RUNS:
        path = logs / scheme / f"{run}_results.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        if (record.get("scheme") != scheme or record.get("fails") or record.get("smoke")
                or record.get("missing_arms") or not record.get("environment")):
            raise ValueError(f"Invalid or incomplete run: {path}")
        records[run] = record
    if len({r["asset"]["sha256"] for r in records.values()}) != 1:
        raise ValueError("Inconsistent checkpoints")
    w1 = records["b3_c5_w1gate_full"]
    c5 = records["b3_c5"]
    if (w1["configuration"]["calibration_steps"] != c5["calibration"]["steps"]
            or w1["configuration"]["scheme"] != scheme
            or w1["configuration"]["calibration_source"] != f"official {c5['run_id']}"):
        raise ValueError("W1 calibration differs from C5")
    if w1["population_mode"] != "full-10000" or not w1["gate"]["pass"]:
        raise ValueError("Expected a complete W1 run with successful verification")
    if any(records[k]["status"] != "EXECUTED" for k in ("b3_c7", "b3_c8")):
        raise ValueError("C7 and C8 must both have run in full")
    for run, field, count in (("b3_c7", "legal_frr", 2), ("b3_c8", "forwarding_frr", 6)):
        rows = records[run][field]
        if (len(rows) != count or len({(r.get("population"), r["arm"]) for r in rows}) != count
                or any(r["completed_n"] != 300 or r["requested_n"] != 300
                       or r["accepted"] != 300 for r in rows)):
            raise ValueError(f"{run}: missing full forwarding arms")
    stamp = w1["generated_utc"]
    raw = logs / scheme / "b3_c5_w1gate" / f"per-input-{stamp}.jsonl"
    predictions = [json.loads(line) for line in raw.read_text(encoding="utf-8").splitlines()]
    if [r["test_idx"] for r in predictions] != list(range(10000)):
        raise ValueError("Expected the complete CIFAR-10 test split in index order")
    a = w1["w1_deployed"]
    if (a["verify_total"] != len(predictions) or a["verify_accepted"] != len(predictions)
            or sum(r["pred_plain"] != r["pred_w1_deployed"] for r in predictions) != a["flips_vs_plain"]
            or sum(r["verify_accepted"] for r in predictions) != a["verify_accepted"]
            or sum(r["pred_plain"] == r["label"] for r in predictions) / len(predictions) != w1["plain_reference"]["acc"]
            or sum(r["pred_w1_deployed"] == r["label"] for r in predictions) / len(predictions) != a["acc"]):
        raise ValueError("Inconsistent readings")
    return records, predictions


def export(logs, out):
    results = {s: collect(logs, s) for s in ("s", "f2")}
    if results["s"][0]["b3_c5"]["asset"]["sha256"] != results["f2"][0]["b3_c5"]["asset"]["sha256"]:
        raise ValueError("Unpaired checkpoints")
    if results["s"][0]["b3_c5"]["calibration"]["steps"] != results["f2"][0]["b3_c5"]["calibration"]["steps"]:
        raise ValueError("Unpaired C5 calibration steps")
    pairs = []
    for x, y in zip(results["s"][1], results["f2"][1]):
        if any(x[key] != y[key] for key in ("test_idx", "label", "pred_plain")):
            raise ValueError("Unpaired predictions")
        pairs.append([x["test_idx"], x["label"], x["pred_plain"], x["pred_w1_deployed"],
                      y["pred_w1_deployed"], int(x["verify_accepted"]), int(y["verify_accepted"])])
    out.mkdir(parents=True, exist_ok=False)
    for scheme, (records, _) in results.items():
        (out / scheme).mkdir()
        for run, record in records.items():
            (out / scheme / f"{run}.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    with (out / "w1_paired.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(["index", "label", "plain", "w1_s", "w1_f2", "accepted_s", "accepted_f2"])
        writer.writerows(pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, default=ROOT / "refine-logs")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    export(args.logs, args.out)
