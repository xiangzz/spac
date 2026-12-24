"""Direct component-level latency microbenchmark for the M5 protocol path."""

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

import numpy as np
import torch

from src.config import SEED, generate_key
from experiments.m5_real_chain import (
    _build_fixture_nodes,
    _build_input_samples,
    _quant_config_from_encoding,
    build_m5_route_id,
)
from src.protocol.crypto import hmac_sha256_hex, sha256_hex
from src.protocol.encoding import encode_activation
from src.protocol.node import advance_chain_state, build_hop_message
from src.protocol.session import create_session
from src.utils.artifacts import append_manifest, write_versioned_csv, write_versioned_json


DEFAULT_BENCHMARKS = (
    ("R023", "mlp", "int8_pc", 32, "stable INT8/per-channel cross-host path"),
    ("R024", "mlp", "fp16", 32, "FP16 comparison path"),
    ("R025", "small_cnn", "int8_pc", 8, "small-CNN extension path"),
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--warmup-iters", type=int, default=20)
    parser.add_argument("--benchmark-iters", type=int, default=100)
    parser.add_argument("--channel-axis", type=int, default=1)
    parser.add_argument("--data-root", type=str, default="data/cifar10")
    parser.add_argument("--output-prefix", type=str, default="m5_component_latency")
    return parser.parse_args()


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.array(values, dtype=np.float64), q))


def _time_ns(fn) -> tuple[object, int]:
    start = time.perf_counter_ns()
    result = fn()
    return result, time.perf_counter_ns() - start


def _benchmark_config(
    *,
    run_id: str,
    model_type: str,
    encoding: str,
    num_samples: int,
    notes: str,
    seed: int,
    channel_axis: int,
    data_root: str,
    warmup_iters: int,
    benchmark_iters: int,
) -> list[dict[str, object]]:
    quantization = _quant_config_from_encoding(encoding, channel_axis)
    route_id = build_m5_route_id(run_id, model_type, encoding, channel_axis)
    model_version = f"m5-component-{run_id.lower()}-{model_type}-v1"
    nodes = _build_fixture_nodes(
        model_type=model_type,
        num_shards=3,
        seed=seed,
        route_id=route_id,
        quantization=quantization,
        worker_labels=["4070TiS", "4090D", "davinci-mini-cpu"],
        device=torch.device("cpu"),
    )
    keys = [generate_key(seed=seed + idx) for idx in range(1, 4)]
    input_samples = _build_input_samples(model_type, num_samples=max(num_samples, 1), seed=seed, data_root=data_root)
    x_input = input_samples[0]
    session = create_session(route_id, model_version, x_input)

    activations: list[torch.Tensor] = [x_input]
    with torch.no_grad():
        activation = x_input
        for node in nodes:
            activation = node.model_shard(activation)
            activations.append(activation.detach().cpu().clone())

    timed_rows: list[dict[str, object]] = []
    for hop_index, (node, key) in enumerate(zip(nodes, keys), start=1):
        activation_in = activations[hop_index - 1]
        activation_out = activations[hop_index]
        u_override = session.input_hash if hop_index == 1 else None
        z_prev = session.z0 if hop_index == 1 else sha256_hex(f"warm_z_prev_{hop_index}")

        encode_only_ms: list[float] = []
        digest_ms: list[float] = []
        message_ms: list[float] = []
        hmac_ms: list[float] = []
        chain_ms: list[float] = []
        total_ms: list[float] = []

        total_iters = warmup_iters + benchmark_iters
        for iter_index in range(total_iters):
            sample_total_ns = 0

            if hop_index == 1:
                u_i = u_override
            else:
                encoded_in, encode_in_ns = _time_ns(lambda: encode_activation(activation_in, mode=quantization))
                u_i, hash_in_ns = _time_ns(lambda: sha256_hex(encoded_in))
                if iter_index >= warmup_iters:
                    encode_only_ms.append(encode_in_ns / 1_000_000.0)
                    digest_ms.append(hash_in_ns / 1_000_000.0)
                    sample_total_ns += encode_in_ns + hash_in_ns

            encoded_out, encode_out_ns = _time_ns(lambda: encode_activation(activation_out, mode=quantization))
            v_i, hash_out_ns = _time_ns(lambda: sha256_hex(encoded_out))
            _, message_ns = _time_ns(
                lambda: build_hop_message(
                    sid=session.sid,
                    route_id=session.route_id,
                    index=hop_index,
                    device_id=node.device_id,
                    measurement=node.measurement,
                    u=u_i,
                    v=v_i,
                    z_prev=z_prev,
                )
            )
            message = build_hop_message(
                sid=session.sid,
                route_id=session.route_id,
                index=hop_index,
                device_id=node.device_id,
                measurement=node.measurement,
                u=u_i,
                v=v_i,
                z_prev=z_prev,
            )
            _, hmac_ns = _time_ns(lambda: hmac_sha256_hex(key, message))
            tag = hmac_sha256_hex(key, message)
            _, chain_state_ns = _time_ns(lambda: advance_chain_state(z_prev, tag))

            if iter_index >= warmup_iters:
                encode_only_ms.append(encode_out_ns / 1_000_000.0)
                digest_ms.append(hash_out_ns / 1_000_000.0)
                message_ms.append(message_ns / 1_000_000.0)
                hmac_ms.append(hmac_ns / 1_000_000.0)
                chain_ms.append(chain_state_ns / 1_000_000.0)
                sample_total_ns += encode_out_ns + hash_out_ns + message_ns + hmac_ns + chain_state_ns
                total_ms.append(sample_total_ns / 1_000_000.0)

        timed_rows.append(
            {
                "run_id": run_id,
                "model": model_type,
                "encoding": "int8_per_channel" if encoding == "int8_pc" else encoding,
                "hop_index": hop_index,
                "activation_shape_in": str(list(activation_in.shape)),
                "activation_shape_out": str(list(activation_out.shape)),
                "benchmark_iters": benchmark_iters,
                "encode_only_median_ms": round(statistics.median(encode_only_ms), 6),
                "encode_only_p95_ms": round(_percentile(encode_only_ms, 95), 6),
                "digest_median_ms": round(statistics.median(digest_ms), 6),
                "digest_p95_ms": round(_percentile(digest_ms, 95), 6),
                "message_build_median_ms": round(statistics.median(message_ms), 6),
                "message_build_p95_ms": round(_percentile(message_ms, 95), 6),
                "hmac_median_ms": round(statistics.median(hmac_ms), 6),
                "hmac_p95_ms": round(_percentile(hmac_ms, 95), 6),
                "chain_state_median_ms": round(statistics.median(chain_ms), 6),
                "chain_state_p95_ms": round(_percentile(chain_ms, 95), 6),
                "protocol_total_median_ms": round(statistics.median(total_ms), 6),
                "protocol_total_p95_ms": round(_percentile(total_ms, 95), 6),
                "notes": notes,
            }
        )
    return timed_rows


def main() -> None:
    args = _parse_args()
    summary_rows: list[dict[str, object]] = []
    for run_id, model_type, encoding, num_samples, notes in DEFAULT_BENCHMARKS:
        summary_rows.extend(
            _benchmark_config(
                run_id=run_id,
                model_type=model_type,
                encoding=encoding,
                num_samples=num_samples,
                notes=notes,
                seed=args.seed,
                channel_axis=args.channel_axis,
                data_root=args.data_root,
                warmup_iters=args.warmup_iters,
                benchmark_iters=args.benchmark_iters,
            )
        )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_versioned, summary_latest = write_versioned_csv(
        Path("results") / f"{args.output_prefix}_summary.csv",
        summary_rows,
        fieldnames=list(summary_rows[0].keys()),
        timestamp=timestamp,
    )
    json_versioned, json_latest = write_versioned_json(
        Path("results") / f"{args.output_prefix}_summary.json",
        {
            "seed": args.seed,
            "warmup_iters": args.warmup_iters,
            "benchmark_iters": args.benchmark_iters,
            "summary_rows": summary_rows,
        },
        timestamp=timestamp,
    )

    manifest_ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    append_manifest(
        [
            (manifest_ts, "/experiment-bridge", summary_versioned.as_posix(), "results", "M5 component-latency summary table"),
            (manifest_ts, "/experiment-bridge", summary_latest.as_posix(), "results", "latest copy"),
            (manifest_ts, "/experiment-bridge", json_versioned.as_posix(), "results", "M5 component-latency JSON summary"),
            (manifest_ts, "/experiment-bridge", json_latest.as_posix(), "results", "latest copy"),
        ]
    )

    for row in summary_rows:
        print(
            f"{row['run_id']} hop={row['hop_index']}: "
            f"encode={row['encode_only_median_ms']}ms, "
            f"hmac={row['hmac_median_ms']}ms, "
            f"chain={row['chain_state_median_ms']}ms, "
            f"total={row['protocol_total_median_ms']}ms"
        )


if __name__ == "__main__":
    main()
