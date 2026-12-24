"""Milestone M0 smoke test for Method C on an MLP N=3 chain."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from src.config import generate_key
from src.models.mlp import create_mlp_shards
from src.protocol.chain import proof_size_breakdown, run_authenticated_inference, run_plain_inference, verify_proof
from src.protocol.node import build_registry, create_node_chain
from src.protocol.session import create_session
from src.utils.artifacts import append_manifest, write_versioned_csv, write_versioned_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup-runs", type=int, default=3)
    parser.add_argument("--num-runs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--input-dim", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--output-dim", type=int, default=10)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--num-shards", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quant-mode", type=str, default="int8")
    parser.add_argument("--route-id", type=str, default="route_m0")
    parser.add_argument("--model-version", type=str, default="m0-v1")
    parser.add_argument("--device-label", type=str, default="current-host")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed + 1)

    shards = create_mlp_shards(
        args.input_dim,
        args.hidden_dim,
        args.output_dim,
        args.num_layers,
        args.num_shards,
        seed=args.seed,
    )
    keys = [generate_key(seed=args.seed + idx) for idx in range(args.num_shards)]
    nodes = create_node_chain(shards, keys, route_id=args.route_id, quantization=args.quant_mode)
    registry = build_registry(nodes)

    per_run_rows: list[dict[str, object]] = []
    accepts: list[bool] = []
    delta_times_ms: list[float] = []
    proof_sizes: list[int] = []

    total_runs = args.warmup_runs + args.num_runs
    for run_idx in range(total_runs):
        x = torch.randn(args.batch_size, args.input_dim, generator=generator)
        session = create_session(args.route_id, args.model_version, x)

        plain_start = time.perf_counter_ns()
        plain_output = run_plain_inference(nodes, x)
        plain_elapsed_ms = (time.perf_counter_ns() - plain_start) / 1_000_000.0

        auth_start = time.perf_counter_ns()
        proof = run_authenticated_inference(nodes, x, session)
        auth_elapsed_ms = (time.perf_counter_ns() - auth_start) / 1_000_000.0

        verification = verify_proof(proof, registry, session, x)
        proof_breakdown = proof_size_breakdown(proof)
        accept = verification.accepted and torch.allclose(proof.output, plain_output)

        if run_idx < args.warmup_runs:
            continue

        measured_run_idx = run_idx - args.warmup_runs

        accepts.append(accept)
        delta_times_ms.append(auth_elapsed_ms - plain_elapsed_ms)
        proof_sizes.append(proof_breakdown["total_bytes"])
        per_run_rows.append(
            {
                "run_index": measured_run_idx,
                "accepted": accept,
                "verify_reason": verification.reason,
                "plain_ms": round(plain_elapsed_ms, 6),
                "auth_ms": round(auth_elapsed_ms, 6),
                "delta_ms": round(auth_elapsed_ms - plain_elapsed_ms, 6),
                "proof_total_bytes": proof_breakdown["total_bytes"],
                "proof_y_bytes": proof_breakdown["y_bytes"],
                "proof_z_bytes": proof_breakdown["z_bytes"],
                "proof_items_bytes": proof_breakdown["proof_items_bytes"],
            }
        )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary = {
        "milestone": "M0",
        "system": "Method C",
        "route_id": args.route_id,
        "model_version": args.model_version,
        "device_label": args.device_label,
        "quant_mode": args.quant_mode,
        "seed": args.seed,
        "warmup_runs": args.warmup_runs,
        "num_runs": args.num_runs,
        "batch_size": args.batch_size,
        "accepted_runs": int(sum(accepts)),
        "accept_rate": float(sum(accepts) / len(accepts)),
        "delta_t_ms_mean": statistics.mean(delta_times_ms),
        "delta_t_ms_std": statistics.pstdev(delta_times_ms) if len(delta_times_ms) > 1 else 0.0,
        "proof_bytes_mean": statistics.mean(proof_sizes),
        "proof_bytes_std": statistics.pstdev(proof_sizes) if len(proof_sizes) > 1 else 0.0,
        "all_runs_accepted": all(accepts),
        "runs": per_run_rows,
    }

    summary_versioned, summary_latest = write_versioned_json(
        Path("results") / "m0_method_c_smoke.json",
        summary,
        timestamp=timestamp,
    )
    csv_versioned, csv_latest = write_versioned_csv(
        Path("results") / "m0_method_c_smoke_runs.csv",
        per_run_rows,
        fieldnames=list(per_run_rows[0].keys()),
        timestamp=timestamp,
    )

    manifest_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    append_manifest(
        [
            (
                manifest_timestamp,
                "/experiment-bridge",
                summary_versioned.as_posix(),
                "implementation",
                "M0 Method C 烟雾测试时间戳 JSON 结果，包含 honest accept、verify 与 ΔT/证明大小统计",
            ),
            (
                manifest_timestamp,
                "/experiment-bridge",
                summary_latest.as_posix(),
                "implementation",
                "latest copy",
            ),
            (
                manifest_timestamp,
                "/experiment-bridge",
                csv_versioned.as_posix(),
                "implementation",
                "M0 Method C 每次运行的逐条统计 CSV",
            ),
            (
                manifest_timestamp,
                "/experiment-bridge",
                csv_latest.as_posix(),
                "implementation",
                "latest copy",
            ),
        ]
    )

    print(f"accept_rate={summary['accept_rate']:.3f}")
    print(f"delta_t_ms_mean={summary['delta_t_ms_mean']:.6f}")
    print(f"proof_bytes_mean={summary['proof_bytes_mean']:.1f}")
    print(f"summary_json={summary_latest.as_posix()}")


if __name__ == "__main__":
    main()
