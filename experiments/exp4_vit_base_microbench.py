"""Experiment 4 supplement: ViT-Base-shaped block-level overhead microbenchmark."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import math
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from src.config import generate_key
from experiments.m1_runners import resolve_experiment_device
from src.models.vit import create_vit_shards
from src.protocol.chain import proof_size_breakdown, run_authenticated_inference, run_plain_inference, verify_proof
from src.protocol.encoding import encode_activation, resolve_quant_config
from src.protocol.node import AuthenticatedNode, build_registry, create_node_chain
from src.protocol.session import create_session
from src.utils.artifacts import append_manifest, write_versioned_csv, write_versioned_json


DEFAULT_SEEDS = [42, 52, 62, 72, 82]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--num-shards", type=int, default=5)
    parser.add_argument("--num-samples", type=int, default=2)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--dim", type=int, default=768)
    parser.add_argument("--heads", type=int, default=12)
    parser.add_argument("--layers", type=int, default=12)
    parser.add_argument("--mlp-dim", type=int, default=3072)
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--quant-mode", type=str, default="int8")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--output-prefix", type=str, default="exp4_vit_base_microbench")
    return parser.parse_args()


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _make_input(seed: int, image_size: int, device: torch.device) -> torch.Tensor:
    generator = torch.Generator(device=device.type).manual_seed(seed) if device.type == "cuda" else torch.Generator().manual_seed(seed)
    return torch.randn(1, 3, image_size, image_size, generator=generator, device=device)


def _measure_activation_encoding(nodes, x_input: torch.Tensor, quant_mode: str) -> tuple[float, float, int, str]:
    activation = x_input
    per_hop_ms: list[float] = []
    boundary_sizes: list[int] = []
    boundary_shapes: list[str] = []
    quantization = resolve_quant_config(quant_mode)
    for node in nodes:
        with torch.no_grad():
            activation = node.model_shard(activation)
        started = time.perf_counter_ns()
        payload = encode_activation(activation, mode=quantization)
        elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000.0
        per_hop_ms.append(elapsed_ms)
        boundary_sizes.append(len(payload))
        boundary_shapes.append("x".join(str(dim) for dim in activation.shape))
    return (
        float(sum(per_hop_ms)),
        float(statistics.fmean(per_hop_ms)) if per_hop_ms else 0.0,
        max(boundary_sizes) if boundary_sizes else 0,
        boundary_shapes[0] if boundary_shapes else "",
    )


def _run_for_seed(args: argparse.Namespace, seed: int, device: torch.device) -> tuple[list[dict[str, object]], dict[str, object]]:
    route_id = f"route_exp4_vitbase_{args.num_shards}"
    model_version = f"exp4-vitbase-{seed}"
    nodes = create_node_chain(
        create_vit_shards(
            args.image_size,
            args.patch_size,
            3,
            args.dim,
            args.heads,
            args.layers,
            args.mlp_dim,
            args.num_classes,
            args.num_shards,
            seed=seed,
        ),
        [generate_key(seed=seed + idx) for idx in range(1, args.num_shards + 1)],
        route_id=route_id,
        quantization=args.quant_mode,
    )
    nodes = [
        AuthenticatedNode(
            index=node.index,
            device_id=node.device_id,
            model_shard=node.model_shard.to(device).eval(),
            key=node.key,
            route_id=route_id,
            quantization=args.quantization if hasattr(args, "quantization") else args.quant_mode,
        )
        for node in nodes
    ]
    registry = build_registry(nodes)

    for warmup_idx in range(args.warmup_runs):
        x_input = _make_input(seed + 1000 + warmup_idx, args.image_size, device)
        session = create_session(route_id, model_version, x_input)
        _ = run_plain_inference(nodes, x_input)
        _ = run_authenticated_inference(nodes, x_input, session)
        _ = _measure_activation_encoding(nodes, x_input, args.quant_mode)

    raw_rows: list[dict[str, object]] = []
    plain_times_ms: list[float] = []
    auth_times_ms: list[float] = []
    delta_times_ms: list[float] = []
    encode_total_ms: list[float] = []
    encode_mean_ms: list[float] = []
    boundary_bytes: list[int] = []
    protocol_sizes: list[int] = []
    proof_bytes: list[int] = []
    representative_shape = ""

    for sample_idx in range(args.num_samples):
        x_input = _make_input(seed + 2000 + sample_idx, args.image_size, device)
        session = create_session(route_id, model_version, x_input)

        _sync_device(device)
        plain_started = time.perf_counter_ns()
        plain_output = run_plain_inference(nodes, x_input)
        _sync_device(device)
        plain_ms = (time.perf_counter_ns() - plain_started) / 1_000_000.0

        _sync_device(device)
        auth_started = time.perf_counter_ns()
        proof = run_authenticated_inference(nodes, x_input, session)
        _sync_device(device)
        auth_ms = (time.perf_counter_ns() - auth_started) / 1_000_000.0

        verdict = verify_proof(proof, registry, session, x_input)
        if not verdict.accepted or not torch.allclose(proof.output, plain_output, atol=1e-4, rtol=1e-4):
            raise RuntimeError(f"ViT-base microbench failed at seed={seed}: {verdict.reason}")

        enc_total, enc_mean, max_boundary_bytes, sample_shape = _measure_activation_encoding(nodes, x_input, args.quant_mode)
        if not representative_shape:
            representative_shape = sample_shape
        breakdown = proof_size_breakdown(proof)
        protocol_bytes = breakdown["z_bytes"] + breakdown["proof_items_bytes"]

        plain_times_ms.append(plain_ms)
        auth_times_ms.append(auth_ms)
        delta_times_ms.append(auth_ms - plain_ms)
        encode_total_ms.append(enc_total)
        encode_mean_ms.append(enc_mean)
        boundary_bytes.append(max_boundary_bytes)
        protocol_sizes.append(protocol_bytes)
        proof_bytes.append(breakdown["total_bytes"])

        raw_rows.append(
            {
                "seed": seed,
                "model": "vit_base_shaped",
                "N": args.num_shards,
                "sample_idx": sample_idx,
                "T_plain_ms": round(plain_ms, 6),
                "T_auth_ms": round(auth_ms, 6),
                "delta_T_ms": round(auth_ms - plain_ms, 6),
                "throughput_sessions_s": round(1000.0 / auth_ms, 6),
                "encode_total_ms": round(enc_total, 6),
                "encode_mean_per_hop_ms": round(enc_mean, 6),
                "max_boundary_bytes": max_boundary_bytes,
                "delta_B_protocol_bytes": protocol_bytes,
                "P_serialized_bytes": breakdown["total_bytes"],
                "representative_boundary_shape": sample_shape,
            }
        )

    seed_summary = {
        "seed": seed,
        "model": "vit_base_shaped",
        "N": args.num_shards,
        "num_samples": args.num_samples,
        "T_plain_ms": round(statistics.fmean(plain_times_ms), 6),
        "T_auth_ms": round(statistics.fmean(auth_times_ms), 6),
        "delta_T_ms": round(statistics.fmean(delta_times_ms), 6),
        "throughput_sessions_s": round(statistics.fmean([1000.0 / value for value in auth_times_ms]), 6),
        "encode_total_ms": round(statistics.fmean(encode_total_ms), 6),
        "encode_mean_per_hop_ms": round(statistics.fmean(encode_mean_ms), 6),
        "max_boundary_bytes": round(statistics.fmean([float(value) for value in boundary_bytes]), 2),
        "delta_B_protocol_bytes": round(statistics.fmean([float(value) for value in protocol_sizes]), 2),
        "P_serialized_bytes": round(statistics.fmean([float(value) for value in proof_bytes]), 2),
        "representative_boundary_shape": representative_shape,
        "config_note": (
            f"image={args.image_size}, patch={args.patch_size}, dim={args.dim}, "
            f"heads={args.heads}, layers={args.layers}, mlp_dim={args.mlp_dim}"
        ),
    }
    return raw_rows, seed_summary


def _summarize(seed_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    metric_keys = [
        "T_plain_ms",
        "T_auth_ms",
        "delta_T_ms",
        "throughput_sessions_s",
        "encode_total_ms",
        "encode_mean_per_hop_ms",
        "max_boundary_bytes",
        "delta_B_protocol_bytes",
        "P_serialized_bytes",
        "num_samples",
    ]
    grouped: dict[tuple[object, object], list[dict[str, object]]] = {}
    for row in seed_rows:
        grouped.setdefault((row["model"], row["N"]), []).append(row)

    summary_rows: list[dict[str, object]] = []
    for (model, depth), items in grouped.items():
        out_row: dict[str, object] = {
            "model": model,
            "N": depth,
            "n_seeds": len(items),
            "representative_boundary_shape": items[0]["representative_boundary_shape"],
            "config_note": items[0]["config_note"],
        }
        for metric in metric_keys:
            values = np.asarray([float(item[metric]) for item in items], dtype=np.float64)
            mean = float(values.mean())
            std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            ci95 = 1.96 * std / math.sqrt(len(values)) if len(values) > 1 else 0.0
            out_row[f"{metric}_mean"] = round(mean, 6)
            out_row[f"{metric}_std"] = round(std, 6)
            out_row[f"{metric}_ci95"] = round(ci95, 6)
        summary_rows.append(out_row)
    return summary_rows


def main() -> None:
    args = _parse_args()
    device = resolve_experiment_device(args.device)

    print("=" * 72)
    print("Experiment 4 Supplement: ViT-Base-Shaped Overhead Microbenchmark")
    print("=" * 72)
    print(
        f"device={device} seeds={args.seeds} N={args.num_shards} "
        f"num_samples={args.num_samples}"
    )

    raw_rows: list[dict[str, object]] = []
    seed_rows: list[dict[str, object]] = []
    for seed in args.seeds:
        print(f"  seed={seed}")
        seed_raw, seed_summary = _run_for_seed(args, seed, device)
        raw_rows.extend(seed_raw)
        seed_rows.append(seed_summary)

    summary_rows = _summarize(seed_rows)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    raw_versioned, raw_latest = write_versioned_csv(
        Path("results") / f"{args.output_prefix}_raw.csv",
        raw_rows,
        fieldnames=list(raw_rows[0].keys()),
        timestamp=timestamp,
    )
    seed_versioned, seed_latest = write_versioned_csv(
        Path("results") / f"{args.output_prefix}_seed_summary.csv",
        seed_rows,
        fieldnames=list(seed_rows[0].keys()),
        timestamp=timestamp,
    )
    summary_versioned, summary_latest = write_versioned_csv(
        Path("results") / f"{args.output_prefix}_summary.csv",
        summary_rows,
        fieldnames=list(summary_rows[0].keys()),
        timestamp=timestamp,
    )
    bundle_versioned, bundle_latest = write_versioned_json(
        Path("results") / f"{args.output_prefix}_bundle.json",
        {
            "experiment": "exp4_vit_base_microbench",
            "raw_rows": raw_rows,
            "seed_summary_rows": seed_rows,
            "summary_rows": summary_rows,
        },
        timestamp=timestamp,
    )

    manifest_ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    append_manifest(
        [
            (manifest_ts, "/run-experiment", raw_versioned.as_posix(), "results", "exp4 ViT-base raw rows"),
            (manifest_ts, "/run-experiment", raw_latest.as_posix(), "results", "latest copy"),
            (manifest_ts, "/run-experiment", seed_versioned.as_posix(), "results", "exp4 ViT-base per-seed summary"),
            (manifest_ts, "/run-experiment", seed_latest.as_posix(), "results", "latest copy"),
            (manifest_ts, "/run-experiment", summary_versioned.as_posix(), "results", "exp4 ViT-base official summary"),
            (manifest_ts, "/run-experiment", summary_latest.as_posix(), "results", "latest copy"),
            (manifest_ts, "/run-experiment", bundle_versioned.as_posix(), "results", "exp4 ViT-base bundle"),
            (manifest_ts, "/run-experiment", bundle_latest.as_posix(), "results", "latest copy"),
        ]
    )

    print(f"\nSaved {summary_latest.as_posix()}")
    for row in summary_rows:
        print(
            f"N={row['N']} "
            f"delta_T={row['delta_T_ms_mean']}ms "
            f"encode_total={row['encode_total_ms_mean']}ms "
            f"throughput={row['throughput_sessions_s_mean']} sessions/s"
        )


if __name__ == "__main__":
    main()
