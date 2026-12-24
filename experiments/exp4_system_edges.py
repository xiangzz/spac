"""Experiment 4 supplement: concurrent sessions, node-failure retry, and reordered-route behavior."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime
from pathlib import Path
import math
import statistics
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from src.config import MLP_HIDDEN_DIM, MLP_INPUT_DIM, MLP_NUM_LAYERS, MLP_OUTPUT_DIM, SEED, generate_key
from experiments.m1_runners import build_random_vector_inputs, resolve_experiment_device
from src.models.mlp import create_mlp_shards
from src.protocol.chain import ProofBundle, verify_proof
from src.protocol.encoding import QuantizationConfig, resolve_quant_config
from src.protocol.node import AuthenticatedNode, RegistryEntry
from src.protocol.session import create_session
from src.protocol.transport import RemoteNodeClient, RemoteShardWorker, RemoteWorkerSpec, WorkerServerHandle, start_worker_server
from src.utils.artifacts import append_manifest, write_versioned_csv, write_versioned_json


DEFAULT_SEEDS = [42, 52, 62, 72, 82]
DEFAULT_CONCURRENCY_LEVELS = [1, 2, 4]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--num-shards", type=int, default=5)
    parser.add_argument("--concurrency-levels", type=int, nargs="+", default=DEFAULT_CONCURRENCY_LEVELS)
    parser.add_argument("--concurrency-sessions", type=int, default=8)
    parser.add_argument("--failure-trials", type=int, default=4)
    parser.add_argument("--reorder-trials", type=int, default=8)
    parser.add_argument("--warmup-runs", type=int, default=2)
    parser.add_argument("--quant-mode", type=str, default="int8")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--output-prefix", type=str, default="exp4_system_edges")
    return parser.parse_args()


def _build_worker_nodes(
    *,
    num_shards: int,
    seed: int,
    route_id: str,
    quantization: QuantizationConfig,
    device: torch.device,
) -> list[AuthenticatedNode]:
    shards = create_mlp_shards(
        MLP_INPUT_DIM,
        MLP_HIDDEN_DIM,
        MLP_OUTPUT_DIM,
        max(MLP_NUM_LAYERS, num_shards),
        num_shards,
        seed=seed,
    )
    keys = [generate_key(seed=seed + idx) for idx in range(1, num_shards + 1)]
    nodes: list[AuthenticatedNode] = []
    for index, (shard, key) in enumerate(zip(shards, keys), start=1):
        nodes.append(
            AuthenticatedNode(
                index=index,
                device_id=f"edge_worker_{index}",
                model_shard=shard.to(device).eval(),
                key=key,
                route_id=route_id,
                quantization=quantization,
            )
        )
    return nodes


def _launch_workers(nodes: list[AuthenticatedNode], device: torch.device) -> tuple[list[RemoteWorkerSpec], list[WorkerServerHandle], list[RegistryEntry]]:
    specs: list[RemoteWorkerSpec] = []
    handles: list[WorkerServerHandle] = []
    registry = [node.registry_entry for node in nodes]
    for node in nodes:
        handle = start_worker_server(
            RemoteShardWorker(node, worker_label=node.device_id, device=device),
            host="127.0.0.1",
            port=0,
        )
        handles.append(handle)
        specs.append(
            RemoteWorkerSpec(
                host=handle.host,
                port=handle.port,
                worker_label=node.device_id,
                worker_device=str(device),
            )
        )
    return specs, handles, registry


def _close_handles(handles: list[WorkerServerHandle]) -> None:
    for handle in handles:
        try:
            handle.close()
        except Exception:
            pass


def _run_remote_authenticated_session(
    clients: list[RemoteNodeClient],
    registry: list[RegistryEntry],
    x_input: torch.Tensor,
    session,
    quantization: QuantizationConfig,
) -> tuple[bool, str, float]:
    activation = x_input
    z_prev = session.z0
    proof_items = []
    started = time.perf_counter_ns()
    for hop_index, client in enumerate(clients):
        result = client.auth_forward(
            activation,
            session,
            z_prev,
            input_digest_override=session.input_hash if hop_index == 0 else None,
        )
        activation = result.activation
        z_prev = str(result.z_next)
        proof_items.append(result.proof_item)
    elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000.0
    bundle = ProofBundle(
        session_id=session.sid,
        route_id=session.route_id,
        model_version=session.model_version,
        expires_at=session.expires_at,
        output=activation,
        chain_state=z_prev,
        proof_items=tuple(proof_items),
        quantization=quantization,
    )
    verdict = verify_proof(bundle, registry, session, x_input)
    return verdict.accepted, verdict.reason, elapsed_ms


def _safe_p95(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), 95))


def _run_concurrency_for_seed(
    *,
    seed: int,
    num_shards: int,
    concurrency_levels: list[int],
    concurrency_sessions: int,
    warmup_runs: int,
    device: torch.device,
    quantization: QuantizationConfig,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    route_id = f"route_exp4_system_edges_concurrency_{seed}_{num_shards}"
    model_version = f"exp4-system-concurrency-{seed}"
    nodes = _build_worker_nodes(num_shards=num_shards, seed=seed, route_id=route_id, quantization=quantization, device=device)
    specs, handles, registry = _launch_workers(nodes, device)
    clients = [RemoteNodeClient(spec) for spec in specs]
    try:
        warmups = build_random_vector_inputs(warmup_runs, MLP_INPUT_DIM, seed + 9000, device=torch.device("cpu"))
        for x_input in warmups:
            session = create_session(route_id, model_version, x_input)
            _run_remote_authenticated_session(clients, registry, x_input, session, quantization)

        raw_rows: list[dict[str, object]] = []
        per_seed_rows: list[dict[str, object]] = []
        all_inputs = build_random_vector_inputs(
            max(concurrency_levels) * concurrency_sessions,
            MLP_INPUT_DIM,
            seed + 10000,
            device=torch.device("cpu"),
        )

        for concurrency in concurrency_levels:
            latencies: list[float] = []
            reasons: list[str] = []
            accepts = 0
            consumed = 0
            started = time.perf_counter_ns()

            for batch_start in range(0, concurrency_sessions * concurrency, concurrency):
                threads: list[threading.Thread] = []
                batch_results: list[dict[str, object]] = []
                batch_inputs = all_inputs[batch_start : batch_start + concurrency]

                for local_index, x_input in enumerate(batch_inputs):
                    sample_idx = consumed + local_index

                    def _worker(sample_index: int, sample_input: torch.Tensor) -> None:
                        session = create_session(route_id, model_version, sample_input)
                        accepted, reason, latency_ms = _run_remote_authenticated_session(
                            clients,
                            registry,
                            sample_input,
                            session,
                            quantization,
                        )
                        batch_results.append(
                            {
                                "sample_idx": sample_index,
                                "accepted": int(accepted),
                                "reason": reason,
                                "latency_ms": latency_ms,
                            }
                        )

                    thread = threading.Thread(target=_worker, args=(sample_idx, x_input), daemon=True)
                    threads.append(thread)
                    thread.start()

                for thread in threads:
                    thread.join()

                for result in sorted(batch_results, key=lambda item: int(item["sample_idx"])):
                    accepts += int(result["accepted"])
                    latencies.append(float(result["latency_ms"]))
                    reasons.append(str(result["reason"]))
                    raw_rows.append(
                        {
                            "seed": seed,
                            "experiment": "concurrent_sessions",
                            "concurrency": concurrency,
                            "sample_idx": int(result["sample_idx"]),
                            "accepted": int(result["accepted"]),
                            "latency_ms": round(float(result["latency_ms"]), 6),
                            "failure_detected": "",
                            "retry_accepted": "",
                            "reorder_rejected": "",
                            "reason": str(result["reason"]),
                        }
                    )
                consumed += len(batch_inputs)

            wall_ms = (time.perf_counter_ns() - started) / 1_000_000.0
            throughput = (1000.0 * consumed / wall_ms) if wall_ms > 0 else 0.0
            per_seed_rows.append(
                {
                    "seed": seed,
                    "experiment": "concurrent_sessions",
                    "concurrency": concurrency,
                    "num_trials": consumed,
                    "accept_rate": accepts / consumed if consumed else None,
                    "mean_latency_ms": statistics.fmean(latencies) if latencies else None,
                    "p95_latency_ms": _safe_p95(latencies) if latencies else None,
                    "throughput_sessions_s": throughput,
                    "failure_detect_rate": None,
                    "retry_accept_rate": None,
                    "reorder_reject_rate": None,
                    "notes": "independent authenticated sessions share one localhost worker chain",
                }
            )
        return raw_rows, per_seed_rows
    finally:
        _close_handles(handles)


def _run_failure_retry_for_seed(
    *,
    seed: int,
    num_shards: int,
    failure_trials: int,
    device: torch.device,
    quantization: QuantizationConfig,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    raw_rows: list[dict[str, object]] = []
    route_id = f"route_exp4_system_edges_failure_{seed}_{num_shards}"
    model_version = f"exp4-system-failure-{seed}"
    trial_inputs = build_random_vector_inputs(failure_trials, MLP_INPUT_DIM, seed + 20000, device=torch.device("cpu"))
    failure_detects = 0
    retry_accepts = 0

    for sample_idx, x_input in enumerate(trial_inputs):
        nodes = _build_worker_nodes(num_shards=num_shards, seed=seed, route_id=route_id, quantization=quantization, device=device)
        specs, handles, registry = _launch_workers(nodes, device)
        try:
            failed_index = max(1, num_shards // 2)
            handles[failed_index - 1].close()
            session = create_session(route_id, model_version, x_input)
            clients = [RemoteNodeClient(spec) for spec in specs]
            failed = 0
            fail_reason = "unexpected success"
            try:
                _run_remote_authenticated_session(clients, registry, x_input, session, quantization)
            except Exception as exc:
                failed = 1
                fail_reason = str(exc)
            failure_detects += failed

            replacement_handle = start_worker_server(
                RemoteShardWorker(nodes[failed_index - 1], worker_label=nodes[failed_index - 1].device_id, device=device),
                host="127.0.0.1",
                port=0,
            )
            handles[failed_index - 1] = replacement_handle
            specs[failed_index - 1] = replace(
                specs[failed_index - 1],
                host=replacement_handle.host,
                port=replacement_handle.port,
            )
            retry_clients = [RemoteNodeClient(spec) for spec in specs]
            retry_session = create_session(route_id, model_version, x_input)
            accepted, retry_reason, _ = _run_remote_authenticated_session(
                retry_clients,
                registry,
                x_input,
                retry_session,
                quantization,
            )
            retry_accepts += int(accepted)
            raw_rows.append(
                {
                    "seed": seed,
                    "experiment": "failure_then_retry",
                    "concurrency": "",
                    "sample_idx": sample_idx,
                    "accepted": "",
                    "latency_ms": "",
                    "failure_detected": failed,
                    "retry_accepted": int(accepted),
                    "reorder_rejected": "",
                    "reason": f"failure={fail_reason}; retry={retry_reason}",
                }
            )
        finally:
            _close_handles(handles)

    per_seed_row = {
        "seed": seed,
        "experiment": "failure_then_retry",
        "concurrency": "",
        "num_trials": failure_trials,
        "accept_rate": None,
        "mean_latency_ms": None,
        "p95_latency_ms": None,
        "throughput_sessions_s": None,
        "failure_detect_rate": failure_detects / failure_trials if failure_trials else None,
        "retry_accept_rate": retry_accepts / failure_trials if failure_trials else None,
        "reorder_reject_rate": None,
        "notes": "one worker is terminated before execution; retry reruns the full session after worker restart",
    }
    return raw_rows, per_seed_row


def _run_reorder_for_seed(
    *,
    seed: int,
    num_shards: int,
    reorder_trials: int,
    warmup_runs: int,
    device: torch.device,
    quantization: QuantizationConfig,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    route_id = f"route_exp4_system_edges_reorder_{seed}_{num_shards}"
    model_version = f"exp4-system-reorder-{seed}"
    nodes = _build_worker_nodes(num_shards=num_shards, seed=seed, route_id=route_id, quantization=quantization, device=device)
    specs, handles, registry = _launch_workers(nodes, device)
    try:
        clients = [RemoteNodeClient(spec) for spec in specs]
        reordered_clients = list(clients)
        if num_shards >= 3:
            reordered_clients[1], reordered_clients[2] = reordered_clients[2], reordered_clients[1]

        warmups = build_random_vector_inputs(warmup_runs, MLP_INPUT_DIM, seed + 30000, device=torch.device("cpu"))
        for x_input in warmups:
            session = create_session(route_id, model_version, x_input)
            try:
                _run_remote_authenticated_session(reordered_clients, registry, x_input, session, quantization)
            except Exception:
                pass

        raw_rows: list[dict[str, object]] = []
        rejected = 0
        trial_inputs = build_random_vector_inputs(reorder_trials, MLP_INPUT_DIM, seed + 31000, device=torch.device("cpu"))
        for sample_idx, x_input in enumerate(trial_inputs):
            session = create_session(route_id, model_version, x_input)
            accepted, reason, _ = _run_remote_authenticated_session(reordered_clients, registry, x_input, session, quantization)
            rejected += int(not accepted)
            raw_rows.append(
                {
                    "seed": seed,
                    "experiment": "reordered_route",
                    "concurrency": "",
                    "sample_idx": sample_idx,
                    "accepted": int(accepted),
                    "latency_ms": "",
                    "failure_detected": "",
                    "retry_accepted": "",
                    "reorder_rejected": int(not accepted),
                    "reason": reason,
                }
            )

        per_seed_row = {
            "seed": seed,
            "experiment": "reordered_route",
            "concurrency": "",
            "num_trials": reorder_trials,
            "accept_rate": None,
            "mean_latency_ms": None,
            "p95_latency_ms": None,
            "throughput_sessions_s": None,
            "failure_detect_rate": None,
            "retry_accept_rate": None,
            "reorder_reject_rate": rejected / reorder_trials if reorder_trials else None,
            "notes": "physical worker order is permuted while the verifier still expects the registered logical route",
        }
        return raw_rows, per_seed_row
    finally:
        _close_handles(handles)


def _summarize_seed_rows(seed_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    group_keys = ["experiment", "concurrency"]
    metric_keys = [
        "accept_rate",
        "mean_latency_ms",
        "p95_latency_ms",
        "throughput_sessions_s",
        "failure_detect_rate",
        "retry_accept_rate",
        "reorder_reject_rate",
        "num_trials",
    ]

    grouped: dict[tuple[object, ...], list[dict[str, object]]] = {}
    for row in seed_rows:
        grouped.setdefault(tuple(row[key] for key in group_keys), []).append(row)

    summary_rows: list[dict[str, object]] = []
    for group_key, items in grouped.items():
        out_row = {key: value for key, value in zip(group_keys, group_key)}
        out_row["n_seeds"] = len(items)
        notes = sorted({str(item["notes"]) for item in items if item.get("notes")})
        out_row["notes"] = " | ".join(notes)
        for metric in metric_keys:
            values = [item[metric] for item in items if item.get(metric) is not None]
            if not values:
                out_row[f"{metric}_mean"] = ""
                out_row[f"{metric}_std"] = ""
                out_row[f"{metric}_ci95"] = ""
                continue
            array = np.asarray(values, dtype=np.float64)
            mean = float(array.mean())
            std = float(array.std(ddof=1)) if len(array) > 1 else 0.0
            ci95 = 1.96 * std / math.sqrt(len(array)) if len(array) > 1 else 0.0
            out_row[f"{metric}_mean"] = round(mean, 6)
            out_row[f"{metric}_std"] = round(std, 6)
            out_row[f"{metric}_ci95"] = round(ci95, 6)
        summary_rows.append(out_row)

    summary_rows.sort(key=lambda row: (str(row["experiment"]), str(row["concurrency"])))
    return summary_rows


def main() -> None:
    args = _parse_args()
    device = resolve_experiment_device(args.device)
    quantization = resolve_quant_config(args.quant_mode)

    print("=" * 72)
    print("Experiment 4 Supplement: System Edge Behaviors")
    print("=" * 72)
    print(
        f"device={device} num_shards={args.num_shards} "
        f"concurrency_levels={args.concurrency_levels} "
        f"seeds={args.seeds}"
    )

    raw_rows: list[dict[str, object]] = []
    per_seed_rows: list[dict[str, object]] = []

    for seed in args.seeds:
        print(f"  seed={seed} concurrent sessions")
        concurrent_raw, concurrent_seed_rows = _run_concurrency_for_seed(
            seed=seed,
            num_shards=args.num_shards,
            concurrency_levels=args.concurrency_levels,
            concurrency_sessions=args.concurrency_sessions,
            warmup_runs=args.warmup_runs,
            device=device,
            quantization=quantization,
        )
        raw_rows.extend(concurrent_raw)
        per_seed_rows.extend(concurrent_seed_rows)

        print(f"  seed={seed} failure then retry")
        failure_raw, failure_seed_row = _run_failure_retry_for_seed(
            seed=seed,
            num_shards=args.num_shards,
            failure_trials=args.failure_trials,
            device=device,
            quantization=quantization,
        )
        raw_rows.extend(failure_raw)
        per_seed_rows.append(failure_seed_row)

        print(f"  seed={seed} reordered route")
        reorder_raw, reorder_seed_row = _run_reorder_for_seed(
            seed=seed,
            num_shards=args.num_shards,
            reorder_trials=args.reorder_trials,
            warmup_runs=args.warmup_runs,
            device=device,
            quantization=quantization,
        )
        raw_rows.extend(reorder_raw)
        per_seed_rows.append(reorder_seed_row)

    summary_rows = _summarize_seed_rows(per_seed_rows)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    raw_versioned, raw_latest = write_versioned_csv(
        Path("results") / f"{args.output_prefix}_raw.csv",
        raw_rows,
        fieldnames=[
            "seed",
            "experiment",
            "concurrency",
            "sample_idx",
            "accepted",
            "latency_ms",
            "failure_detected",
            "retry_accepted",
            "reorder_rejected",
            "reason",
        ],
        timestamp=timestamp,
    )
    per_seed_versioned, per_seed_latest = write_versioned_csv(
        Path("results") / f"{args.output_prefix}_seed_summary.csv",
        per_seed_rows,
        fieldnames=[
            "seed",
            "experiment",
            "concurrency",
            "num_trials",
            "accept_rate",
            "mean_latency_ms",
            "p95_latency_ms",
            "throughput_sessions_s",
            "failure_detect_rate",
            "retry_accept_rate",
            "reorder_reject_rate",
            "notes",
        ],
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
            "experiment": "exp4_system_edges",
            "seeds": args.seeds,
            "num_shards": args.num_shards,
            "concurrency_levels": args.concurrency_levels,
            "concurrency_sessions": args.concurrency_sessions,
            "failure_trials": args.failure_trials,
            "reorder_trials": args.reorder_trials,
            "device": str(device),
            "raw_rows": raw_rows,
            "seed_summary_rows": per_seed_rows,
            "summary_rows": summary_rows,
        },
        timestamp=timestamp,
    )

    manifest_ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    append_manifest(
        [
            (manifest_ts, "/run-experiment", raw_versioned.as_posix(), "results", "exp4 system-edge raw rows"),
            (manifest_ts, "/run-experiment", raw_latest.as_posix(), "results", "latest copy"),
            (manifest_ts, "/run-experiment", per_seed_versioned.as_posix(), "results", "exp4 system-edge per-seed summary"),
            (manifest_ts, "/run-experiment", per_seed_latest.as_posix(), "results", "latest copy"),
            (manifest_ts, "/run-experiment", summary_versioned.as_posix(), "results", "exp4 system-edge official summary"),
            (manifest_ts, "/run-experiment", summary_latest.as_posix(), "results", "latest copy"),
            (manifest_ts, "/run-experiment", bundle_versioned.as_posix(), "results", "exp4 system-edge bundle"),
            (manifest_ts, "/run-experiment", bundle_latest.as_posix(), "results", "latest copy"),
        ]
    )

    print(f"\nSaved {summary_latest.as_posix()}")
    for row in summary_rows:
        print(
            f"{row['experiment']} concurrency={row['concurrency']} "
            f"n_seeds={row['n_seeds']} "
            f"accept={row['accept_rate_mean']} "
            f"retry={row['retry_accept_rate_mean']} "
            f"reorder_reject={row['reorder_reject_rate_mean']}"
        )


if __name__ == "__main__":
    main()
