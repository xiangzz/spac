"""Targeted multi-seed runner and aggregator for the M5 real-chain results."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from src.config import RESULTS_DIR
from experiments.m5_real_chain import REAL_MULTI_HOST_STATUS_NOTES
from src.utils.artifacts import append_manifest, write_versioned_csv, write_versioned_json


DEFAULT_SEEDS = [42, 52, 62, 72, 82]
DEFAULT_RUN_SPECS = (
    ("R023", "mlp", "int8_pc", 32),
    ("R024", "mlp", "fp16", 32),
    ("R025", "small_cnn", "int8_pc", 8),
    ("R026", "mlp", "int8_pc", 32),
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_seed = subparsers.add_parser("run-seed", help="run one full M5 real-chain seed and materialize a seed rollup")
    run_seed.add_argument("--seed", type=int, required=True)
    run_seed.add_argument("--artifact-prefix", type=str, default="m5_4070")
    run_seed.add_argument("--data-root", type=str, default="data/cifar10")
    run_seed.add_argument("--warmup-runs", type=int, default=2)
    run_seed.add_argument("--channel-axis", type=int, default=1)
    run_seed.add_argument(
        "--worker",
        action="append",
        default=[],
        help="worker spec host:port:label[:device]; provide exactly three entries",
    )

    aggregate = subparsers.add_parser("aggregate", help="aggregate M5 seed rollups into multiseed tables")
    aggregate.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    aggregate.add_argument("--artifact-prefix", type=str, default="m5_4070")
    aggregate.add_argument("--summary-prefix", type=str, default="m5_4070_multiseed")

    return parser.parse_args()


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_json(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _run_script(script_name: str, *script_args: object) -> None:
    command = [sys.executable, str(ROOT / "experiments" / script_name)]
    command.extend(str(arg) for arg in script_args)
    completed = subprocess.run(
        command,
        cwd=str(ROOT),
        check=True,
        capture_output=True,
        text=True,
    )
    if completed.stdout:
        print(completed.stdout, end="")
    if completed.stderr:
        print(completed.stderr, file=sys.stderr, end="")


def _rollup_path(*, artifact_prefix: str, seed: int) -> Path:
    return Path(RESULTS_DIR) / f"{artifact_prefix}_seed{seed}_real_chain_rollup.csv"


def _bundle_path(*, artifact_prefix: str, seed: int) -> Path:
    return Path(RESULTS_DIR) / f"{artifact_prefix}_seed{seed}_real_chain_bundle.json"


def _parse_float(value: object) -> float:
    return float(value)


def _summarize_metric(values: list[float]) -> tuple[float, float, float]:
    array = np.array(values, dtype=np.float64)
    mean = float(array.mean())
    std = float(array.std(ddof=1)) if len(array) > 1 else 0.0
    ci95 = 1.96 * std / math.sqrt(len(array)) if len(array) > 1 else 0.0
    return round(mean, 6), round(std, 6), round(ci95, 6)


def run_one_seed(
    *,
    seed: int,
    artifact_prefix: str,
    data_root: str,
    warmup_runs: int,
    channel_axis: int,
    workers: list[str],
) -> tuple[Path, Path]:
    if len(workers) != 3:
        raise ValueError("Provide exactly three --worker specs for M5 real-chain multi-seed runs")

    summary_paths: list[str] = []
    for run_id, model_type, encoding, num_samples in DEFAULT_RUN_SPECS:
        output_prefix = f"{artifact_prefix}_seed{seed}_{run_id.lower()}_real"
        print(
            f"[m5-multiseed] seed={seed} run_id={run_id} model={model_type} "
            f"encoding={encoding} num_samples={num_samples}"
        )
        command_args: list[object] = [
            "run",
            "--seed", seed,
            "--run-id", run_id,
            "--model-type", model_type,
            "--encoding", encoding,
            "--num-samples", num_samples,
            "--warmup-runs", warmup_runs,
            "--data-root", data_root,
            "--channel-axis", channel_axis,
            "--output-prefix", output_prefix,
        ]
        for worker in workers:
            command_args.extend(["--worker", worker])
        _run_script("m5_real_chain.py", *command_args)
        summary_paths.append((Path(RESULTS_DIR) / f"{output_prefix}_summary.csv").as_posix())

    report_prefix = f"{artifact_prefix}_seed{seed}_real_chain_rollup"
    _run_script(
        "m5_real_chain.py",
        "report",
        "--summary-glob", str(Path("results") / f"{artifact_prefix}_seed{seed}_r0*_real_summary.csv"),
        "--output-prefix", report_prefix,
        "--expected-run-id", "R023",
        "--expected-run-id", "R024",
        "--expected-run-id", "R025",
        "--expected-run-id", "R026",
    )

    bundle_payload = {
        "seed": seed,
        "artifact_prefix": artifact_prefix,
        "rollup_file": _rollup_path(artifact_prefix=artifact_prefix, seed=seed).as_posix(),
        "summary_files": summary_paths,
        "worker_chain_note": "real cross-host chain on the currently available 4070TiS -> 4090D -> davinci-mini-cpu path",
    }
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    bundle_versioned, bundle_latest = write_versioned_json(
        _bundle_path(artifact_prefix=artifact_prefix, seed=seed),
        bundle_payload,
        timestamp=timestamp,
    )

    manifest_ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    append_manifest(
        [
            (manifest_ts, "/experiment-bridge", bundle_versioned.as_posix(), "results", f"M5 seed {seed} real-chain bundle JSON"),
            (manifest_ts, "/experiment-bridge", bundle_latest.as_posix(), "results", "latest copy"),
        ]
    )
    return _rollup_path(artifact_prefix=artifact_prefix, seed=seed), bundle_latest


def aggregate_seed_rollups(*, seeds: list[int], artifact_prefix: str, summary_prefix: str) -> tuple[Path, Path, Path]:
    raw_rows: list[dict[str, object]] = []
    source_files: list[str] = []

    for seed in seeds:
        rollup_path = _rollup_path(artifact_prefix=artifact_prefix, seed=seed)
        if not rollup_path.exists():
            raise FileNotFoundError(f"Missing M5 seed rollup: {rollup_path.as_posix()}")
        rows = _read_csv(rollup_path)
        source_files.append(rollup_path.as_posix())
        for row in rows:
            raw_rows.append(
                {
                    "seed": seed,
                    "run_id": row["run_id"],
                    "purpose": row["purpose"],
                    "model": row["model"],
                    "encoding": row["encoding"],
                    "worker_chain": row["worker_chain"],
                    "num_samples": int(float(row["num_samples"])),
                    "accept_rate": _parse_float(row["accept_rate"]),
                    "QMatch": _parse_float(row["QMatch"]),
                    "FRR": _parse_float(row["FRR"]),
                    "delta_T_ms": _parse_float(row["delta_T_ms"]),
                    "delta_B_protocol_bytes": _parse_float(row["delta_B_protocol_bytes"]),
                    "delta_B_end_to_end_bytes": _parse_float(row["delta_B_end_to_end_bytes"]),
                    "network_stack_overhead_bytes": _parse_float(row["network_stack_overhead_bytes"]),
                    "P_serialized_bytes": _parse_float(row["P_serialized_bytes"]),
                    "status_note": row["status_note"],
                    "source_notes": row["source_notes"],
                }
            )

    group_keys = ["run_id", "purpose", "model", "encoding", "worker_chain", "status_note"]
    metric_keys = [
        "num_samples",
        "accept_rate",
        "QMatch",
        "FRR",
        "delta_T_ms",
        "delta_B_protocol_bytes",
        "delta_B_end_to_end_bytes",
        "network_stack_overhead_bytes",
        "P_serialized_bytes",
    ]
    groups: dict[tuple[object, ...], list[dict[str, object]]] = {}
    for row in raw_rows:
        groups.setdefault(tuple(row[key] for key in group_keys), []).append(row)

    summary_rows: list[dict[str, object]] = []
    for key, items in groups.items():
        out_row = {field: value for field, value in zip(group_keys, key)}
        out_row["n_seeds"] = len(items)
        out_row["source_notes"] = items[0]["source_notes"]
        for metric in metric_keys:
            mean, std, ci95 = _summarize_metric([float(item[metric]) for item in items])
            out_row[f"{metric}_mean"] = mean
            out_row[f"{metric}_std"] = std
            out_row[f"{metric}_ci95"] = ci95
        summary_rows.append(out_row)

    summary_rows.sort(key=lambda row: (str(row["run_id"]), str(row["model"]), str(row["encoding"])))

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    raw_versioned, raw_latest = write_versioned_csv(
        Path(RESULTS_DIR) / f"{summary_prefix}_raw.csv",
        raw_rows,
        fieldnames=list(raw_rows[0].keys()),
        timestamp=timestamp,
    )
    summary_versioned, summary_latest = write_versioned_csv(
        Path(RESULTS_DIR) / f"{summary_prefix}_summary.csv",
        summary_rows,
        fieldnames=list(summary_rows[0].keys()),
        timestamp=timestamp,
    )
    bundle_versioned, bundle_latest = write_versioned_json(
        Path(RESULTS_DIR) / f"{summary_prefix}_bundle.json",
        {
            "seeds": seeds,
            "artifact_prefix": artifact_prefix,
            "source_files": source_files,
            "raw_rows": raw_rows,
            "summary_rows": summary_rows,
            "status_notes": REAL_MULTI_HOST_STATUS_NOTES,
        },
        timestamp=timestamp,
    )

    manifest_ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    append_manifest(
        [
            (manifest_ts, "/experiment-bridge", raw_versioned.as_posix(), "results", "M5 multiseed raw table"),
            (manifest_ts, "/experiment-bridge", raw_latest.as_posix(), "results", "latest copy"),
            (manifest_ts, "/experiment-bridge", summary_versioned.as_posix(), "results", "M5 multiseed summary table"),
            (manifest_ts, "/experiment-bridge", summary_latest.as_posix(), "results", "latest copy"),
            (manifest_ts, "/experiment-bridge", bundle_versioned.as_posix(), "results", "M5 multiseed bundle JSON"),
            (manifest_ts, "/experiment-bridge", bundle_latest.as_posix(), "results", "latest copy"),
        ]
    )
    return raw_latest, summary_latest, bundle_latest


def main() -> None:
    args = _parse_args()
    if args.command == "run-seed":
        rollup_path, bundle_path = run_one_seed(
            seed=args.seed,
            artifact_prefix=args.artifact_prefix,
            data_root=args.data_root,
            warmup_runs=args.warmup_runs,
            channel_axis=args.channel_axis,
            workers=args.worker,
        )
        print(f"saved {rollup_path.as_posix()}")
        print(f"saved {bundle_path.as_posix()}")
        return
    if args.command == "aggregate":
        paths = aggregate_seed_rollups(
            seeds=args.seeds,
            artifact_prefix=args.artifact_prefix,
            summary_prefix=args.summary_prefix,
        )
        print(f"saved {paths[0].as_posix()}")
        print(f"saved {paths[1].as_posix()}")
        print(f"saved {paths[2].as_posix()}")
        return
    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
