"""Shared runners for M3 / Block 5 activation-injection experiments."""

from __future__ import annotations

from datetime import datetime
import statistics
from pathlib import Path
from typing import Callable

from src.attacks.activation_injection import run_activation_injection_attack
from src.baselines.baseline_e import build_cra_registry, create_cra_node_chain, run_cra_inference, verify_cra_proof
from src.config import generate_key
from experiments.m1_runners import build_cifar10_inputs, build_random_vector_inputs
from src.protocol.chain import verify_proof
from src.protocol.node import build_registry, create_node_chain
from src.protocol.session import create_session
from src.utils.artifacts import write_versioned_csv, write_versioned_json, append_manifest


ShardFactory = Callable[..., list]


def run_baseline_e_sanity(
    *,
    model_name: str,
    model_slug: str,
    num_samples: int,
    seed: int,
    depth: int,
    model_version: str,
    input_samples: list,
    create_shards_fn: ShardFactory,
    latest_json_path: str | Path,
    latest_csv_path: str | Path,
    data_source: str,
) -> dict[str, object]:
    if num_samples <= 0:
        raise ValueError("num_samples must be positive")

    route_id = f"route_m3_{model_slug}_{depth}"
    shards = create_shards_fn(num_shards=depth, seed=seed)
    keys = [generate_key(seed=seed + idx) for idx in range(depth)]
    baseline_nodes = create_cra_node_chain(shards, keys, route_id)
    baseline_registry = build_cra_registry(baseline_nodes)

    rows = []
    accepts = 0
    for sample_idx, x_input in enumerate(input_samples[:num_samples]):
        session = create_session(route_id, model_version, x_input)
        bundle = run_cra_inference(baseline_nodes, x_input, session)
        verdict = verify_cra_proof(bundle, baseline_registry, session)
        accepts += int(verdict.accepted)
        rows.append(
            {
                "model": model_slug,
                "N": depth,
                "sample_index": sample_idx,
                "accepted": verdict.accepted,
                "reason": verdict.reason,
            }
        )

    summary = {
        "milestone": "M3",
        "block": "Block 5",
        "run_id": "R014",
        "model": model_name,
        "data_source": data_source,
        "num_samples": num_samples,
        "route_id": route_id,
        "accept_rate": accepts / num_samples if num_samples else 0.0,
        "accepted_runs": accepts,
        "all_runs_accepted": accepts == num_samples,
    }

    json_versioned, json_latest = write_versioned_json(latest_json_path, summary)
    csv_versioned, csv_latest = write_versioned_csv(
        latest_csv_path,
        rows,
        fieldnames=list(rows[0].keys()),
    )
    manifest_ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    append_manifest(
        [
            (
                manifest_ts,
                "/experiment-bridge",
                json_versioned.as_posix(),
                "implementation",
                f"M3 R014 {model_name} CRA baseline sanity JSON",
            ),
            (
                manifest_ts,
                "/experiment-bridge",
                json_latest.as_posix(),
                "implementation",
                "latest copy",
            ),
            (
                manifest_ts,
                "/experiment-bridge",
                csv_versioned.as_posix(),
                "implementation",
                f"M3 R014 {model_name} CRA baseline sanity CSV",
            ),
            (
                manifest_ts,
                "/experiment-bridge",
                csv_latest.as_posix(),
                "implementation",
                "latest copy",
            ),
        ]
    )
    return summary


def run_activation_injection_experiment(
    *,
    model_name: str,
    model_slug: str,
    num_samples: int,
    seed: int,
    topologies: list[int],
    target_hops: list[int],
    strengths: list[float],
    quant_mode: str,
    model_version: str,
    input_samples: list,
    create_shards_fn: ShardFactory,
    latest_json_path: str | Path,
    latest_csv_path: str | Path,
    data_source: str,
    run_id: str,
) -> dict[str, object]:
    if num_samples <= 0:
        raise ValueError("num_samples must be positive")
    if not input_samples:
        raise ValueError("input_samples must not be empty")

    rows: list[dict[str, object]] = []
    summary: dict[str, object] = {
        "milestone": "M3",
        "block": "Block 5",
        "run_id": run_id,
        "model": model_name,
        "data_source": data_source,
        "quant_mode": quant_mode,
        "num_samples": num_samples,
        "strengths": strengths,
        "target_hops": target_hops,
        "topologies": {},
    }

    for depth in topologies:
        route_id = f"route_m3_{model_slug}_{depth}"
        shards = create_shards_fn(num_shards=depth, seed=seed)
        keys = [generate_key(seed=seed + idx) for idx in range(depth)]
        method_nodes = create_node_chain(shards, keys, route_id, quantization=quant_mode)
        baseline_nodes = create_cra_node_chain(shards, keys, route_id)
        method_registry = build_registry(method_nodes)
        baseline_registry = build_cra_registry(baseline_nodes)
        effective_hops = [hop for hop in target_hops if 1 <= hop <= depth]

        topology_summary = {}
        for target_hop in effective_hops:
            hop_summary = {}
            for strength in strengths:
                # Historical *_air fields count verifier acceptance only.
                # The separate mean shift is not a joint event count.
                method_accepts = 0
                baseline_accepts = 0
                injection_norms = []
                output_shifts = []
                alternate_gaps = []

                for sample_idx in range(num_samples):
                    x_input = input_samples[sample_idx]
                    alternate_input = input_samples[(sample_idx + 1) % len(input_samples)]
                    session = create_session(route_id, model_version, x_input)
                    attack = run_activation_injection_attack(
                        method_nodes,
                        baseline_nodes,
                        x_input,
                        alternate_input,
                        session,
                        target_hop=target_hop,
                        strength=strength,
                    )
                    method_verdict = verify_proof(attack.method_bundle, method_registry, session, x_input)
                    baseline_verdict = verify_cra_proof(attack.baseline_bundle, baseline_registry, session)
                    method_accepts += int(method_verdict.accepted)
                    baseline_accepts += int(baseline_verdict.accepted)
                    injection_norms.append(attack.injection_l2)
                    output_shifts.append(attack.output_shift_l2)
                    alternate_gaps.append(attack.alternate_gap_l2)

                hop_summary[str(strength)] = {
                    "baseline_e_air": baseline_accepts / num_samples,
                    "method_c_air": method_accepts / num_samples,
                    "injection_l2_mean": statistics.mean(injection_norms),
                    "output_shift_l2_mean": statistics.mean(output_shifts),
                    "alternate_gap_l2_mean": statistics.mean(alternate_gaps),
                }
                rows.append(
                    {
                        "model": model_slug,
                        "N": depth,
                        "target_hop": target_hop,
                        "strength": strength,
                        "baseline_e_air": round(baseline_accepts / num_samples, 6),
                        "method_c_air": round(method_accepts / num_samples, 6),
                        "injection_l2_mean": round(statistics.mean(injection_norms), 6),
                        "output_shift_l2_mean": round(statistics.mean(output_shifts), 6),
                        "alternate_gap_l2_mean": round(statistics.mean(alternate_gaps), 6),
                        "num_samples": num_samples,
                    }
                )
            topology_summary[str(target_hop)] = hop_summary
        summary["topologies"][str(depth)] = topology_summary

    json_versioned, json_latest = write_versioned_json(latest_json_path, summary)
    csv_versioned, csv_latest = write_versioned_csv(
        latest_csv_path,
        rows,
        fieldnames=list(rows[0].keys()),
    )
    manifest_ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    append_manifest(
        [
            (manifest_ts, "/experiment-bridge", json_versioned.as_posix(), "implementation", f"M3 {run_id} {model_name} activation-injection JSON"),
            (manifest_ts, "/experiment-bridge", json_latest.as_posix(), "implementation", "latest copy"),
            (manifest_ts, "/experiment-bridge", csv_versioned.as_posix(), "implementation", f"M3 {run_id} {model_name} activation-injection CSV"),
            (manifest_ts, "/experiment-bridge", csv_latest.as_posix(), "implementation", "latest copy"),
        ]
    )
    return summary


__all__ = [
    "build_cifar10_inputs",
    "build_random_vector_inputs",
    "run_activation_injection_experiment",
    "run_baseline_e_sanity",
]
