"""M5 real heterogeneous chain runner and worker entrypoint."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

try:  # Optional Ascend extension for future NPU worker runs.
    import torch_npu  # type: ignore  # noqa: F401
except Exception:
    torch_npu = None  # type: ignore

from src.config import (
    EXP_NUM_SAMPLES,
    MLP_HIDDEN_DIM,
    MLP_INPUT_DIM,
    MLP_NUM_LAYERS,
    MLP_OUTPUT_DIM,
    SEED,
    SMALL_CNN_CHANNELS,
    SMALL_CNN_INPUT_CHANNELS,
    SMALL_CNN_NUM_CLASSES,
    generate_key,
)
from src.models.mlp import create_mlp_shards
from src.models.small_cnn import create_small_cnn_shards
from src.protocol.chain import ProofBundle, proof_size_breakdown, verify_proof
from src.protocol.encoding import QuantizationConfig, encode_activation, resolve_quant_config
from src.protocol.node import AuthenticatedNode, RegistryEntry
from src.protocol.session import create_session
from src.protocol.transport import (
    RemoteNodeClient,
    RemoteShardWorker,
    RemoteWorkerSpec,
    WorkerServerHandle,
    start_worker_server,
)


DEFAULT_WORKER_LABELS = ("4070TiS", "4090D", "DaVinci Mini")
REAL_MULTI_HOST_RUN_ORDER = ("R022", "R023", "R024", "R025", "R026")
REAL_MULTI_HOST_PURPOSES = {
    "R022": "sanity",
    "R023": "int8_quantization",
    "R024": "fp16_comparison",
    "R025": "small_cnn_extension",
    "R026": "overhead_accounting",
}
REAL_MULTI_HOST_STATUS_NOTES = {
    "R022": "sanity gate only; timing is too noisy here for paper-facing overhead claims",
    "R023": "stable INT8/per-channel path on the current real cross-host chain",
    "R024": "FP16 is also stable on the current chain, so there is no observed INT8 stability advantage here",
    "R025": "small-CNN visual path closes end to end on the current real cross-host chain",
    "R026": "best current real-chain overhead figure on the available nodes",
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="run one M5 config against real or localhost workers")
    _add_common_run_args(run_parser)
    run_parser.add_argument("--run-id", type=str, required=True)
    run_parser.add_argument("--model-type", type=str, choices=["mlp", "small_cnn"], default="mlp")
    run_parser.add_argument("--encoding", type=str, choices=["int8_pc", "fp16"], default="int8_pc")
    run_parser.add_argument("--output-prefix", type=str, default="")
    run_parser.add_argument(
        "--worker",
        action="append",
        default=[],
        help="worker spec host:port:label[:device]; use three entries when not using --localhost-demo",
    )

    suite_parser = subparsers.add_parser("suite", help="run the localhost M5 preflight suite for R022-R026")
    _add_common_run_args(suite_parser)
    suite_parser.add_argument("--output-prefix", type=str, default="m5_real_chain")

    report_parser = subparsers.add_parser("report", help="aggregate saved real-chain summaries into a compact M5 rollup")
    report_parser.add_argument("--summary-glob", type=str, default="results/m5_real_chain_r0*_real_summary.csv")
    report_parser.add_argument("--output-prefix", type=str, default="m5_real_chain_real_rollup")
    report_parser.add_argument("--expected-run-id", action="append", default=None)
    report_parser.add_argument("--blocking-note", action="append", default=[])

    worker_parser = subparsers.add_parser("worker", help="start one shard worker for a fixed config")
    worker_parser.add_argument("--host", type=str, default="0.0.0.0")
    worker_parser.add_argument("--port", type=int, required=True)
    worker_parser.add_argument("--worker-label", type=str, required=True)
    worker_parser.add_argument("--device", type=str, default="cpu", choices=["auto", "cpu", "cuda", "npu"])
    worker_parser.add_argument("--model-type", type=str, choices=["mlp", "small_cnn"], required=True)
    worker_parser.add_argument("--encoding", type=str, choices=["int8_pc", "fp16"], required=True)
    worker_parser.add_argument("--route-id", type=str, required=True)
    worker_parser.add_argument("--seed", type=int, default=SEED)
    worker_parser.add_argument("--num-shards", type=int, default=3)
    worker_parser.add_argument("--shard-index", type=int, required=True)
    worker_parser.add_argument("--channel-axis", type=int, default=1)
    return parser.parse_args()


def _add_common_run_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--num-samples", type=int, default=min(8, EXP_NUM_SAMPLES))
    parser.add_argument("--warmup-runs", type=int, default=2)
    parser.add_argument("--localhost-demo", action="store_true")
    parser.add_argument("--device", type=str, default="cpu", choices=["auto", "cpu", "cuda", "npu"])
    parser.add_argument("--data-root", type=str, default="data/cifar10")
    parser.add_argument("--channel-axis", type=int, default=1)


def _quant_config_from_encoding(encoding: str, channel_axis: int) -> QuantizationConfig:
    if encoding == "int8_pc":
        return resolve_quant_config("int8_pc", channel_axis=channel_axis)
    if encoding == "fp16":
        return resolve_quant_config("fp16", channel_axis=channel_axis)
    raise ValueError(f"Unsupported encoding for M5: {encoding}")


def _quant_label(config: QuantizationConfig) -> str:
    if config.mode == "int8" and config.granularity == "per_channel":
        return "int8_per_channel"
    return config.mode


def build_m5_route_id(run_id: str, model_type: str, encoding: str, channel_axis: int) -> str:
    quantization = _quant_config_from_encoding(encoding, channel_axis)
    return f"route_m5_{run_id.lower()}_{model_type}_{_quant_label(quantization)}"


def resolve_experiment_device(device_arg: str = "auto") -> torch.device:
    npu_available = hasattr(torch, "npu") and torch.npu.is_available()
    if device_arg == "auto":
        if npu_available:
            return torch.device("npu")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        return torch.device("cuda")
    if device_arg == "npu":
        if not npu_available:
            raise RuntimeError("NPU requested but not available")
        return torch.device("npu")
    return torch.device("cpu")


def build_random_vector_inputs(
    num_samples: int,
    input_dim: int,
    seed: int,
    device: torch.device | str | None = None,
) -> list[torch.Tensor]:
    resolved_device = device if isinstance(device, torch.device) else resolve_experiment_device(device or "cpu")
    if resolved_device.type in {"cuda", "npu"}:
        generator = torch.Generator(device=resolved_device.type).manual_seed(seed)
    else:
        generator = torch.Generator().manual_seed(seed)
    return [torch.randn(1, input_dim, generator=generator, device=resolved_device) for _ in range(num_samples)]


def _build_shards(model_type: str, num_shards: int, seed: int, device: torch.device) -> list[torch.nn.Module]:
    if model_type == "mlp":
        shards = create_mlp_shards(
            MLP_INPUT_DIM,
            MLP_HIDDEN_DIM,
            MLP_OUTPUT_DIM,
            max(MLP_NUM_LAYERS, num_shards),
            num_shards,
            seed=seed,
        )
    elif model_type == "small_cnn":
        shards = create_small_cnn_shards(
            num_classes=SMALL_CNN_NUM_CLASSES,
            in_channels=SMALL_CNN_INPUT_CHANNELS,
            channels=SMALL_CNN_CHANNELS,
            num_shards=num_shards,
            seed=seed,
        )
    else:
        raise ValueError(f"Unsupported model type: {model_type}")
    return [shard.to(device).eval() for shard in shards]


def _build_fixture_nodes(
    *,
    model_type: str,
    num_shards: int,
    seed: int,
    route_id: str,
    quantization: QuantizationConfig,
    worker_labels: list[str],
    device: torch.device,
) -> list[AuthenticatedNode]:
    shards = _build_shards(model_type, num_shards, seed, device)
    keys = [generate_key(seed=seed + idx) for idx in range(1, num_shards + 1)]
    return [
        AuthenticatedNode(
            index=index,
            device_id=worker_label,
            model_shard=shard,
            key=key,
            route_id=route_id,
            quantization=quantization,
        )
        for index, (worker_label, shard, key) in enumerate(zip(worker_labels, shards, keys), start=1)
    ]


def _build_worker_node(
    *,
    model_type: str,
    num_shards: int,
    seed: int,
    route_id: str,
    quantization: QuantizationConfig,
    worker_label: str,
    shard_index: int,
    device: torch.device,
) -> AuthenticatedNode:
    build_device = torch.device("cpu") if device.type == "npu" else device
    nodes = _build_fixture_nodes(
        model_type=model_type,
        num_shards=num_shards,
        seed=seed,
        route_id=route_id,
        quantization=quantization,
        worker_labels=[f"worker_{idx}" for idx in range(1, num_shards + 1)],
        device=build_device,
    )
    node = nodes[shard_index - 1]
    return AuthenticatedNode(
        index=node.index,
        device_id=worker_label,
        model_shard=node.model_shard,
        key=node.key,
        route_id=route_id,
        quantization=quantization,
    )


def _build_input_samples(
    model_type: str,
    *,
    num_samples: int,
    seed: int,
    data_root: str,
) -> list[torch.Tensor]:
    if model_type == "mlp":
        return build_random_vector_inputs(num_samples, MLP_INPUT_DIM, seed, device=torch.device("cpu"))
    if model_type == "small_cnn":
        from experiments.m1_runners import build_cifar10_inputs

        return build_cifar10_inputs(num_samples, seed, root=data_root)
    raise ValueError(f"Unsupported model type: {model_type}")


def _parse_worker_specs(raw_specs: list[str]) -> list[RemoteWorkerSpec]:
    specs: list[RemoteWorkerSpec] = []
    for raw in raw_specs:
        parts = raw.split(":")
        if len(parts) < 3:
            raise ValueError(f"Invalid worker spec '{raw}'. Expected host:port:label[:device].")
        host, port_text, label = parts[:3]
        worker_device = parts[3] if len(parts) >= 4 else "unknown"
        specs.append(
            RemoteWorkerSpec(
                host=host,
                port=int(port_text),
                worker_label=label,
                worker_device=worker_device,
            )
        )
    return specs


def _run_plain_chain(clients: list[RemoteNodeClient], x_input: torch.Tensor) -> tuple[torch.Tensor, list[dict[str, object]]]:
    activation = x_input
    hop_rows: list[dict[str, object]] = []
    chain_start = time.perf_counter_ns()
    for client in clients:
        result = client.plain_forward(activation)
        activation = result.activation
        hop_rows.append(
            {
                "worker_label": result.worker_label,
                "worker_device": result.worker_device,
                "request_bytes": result.stats.request_bytes,
                "response_bytes": result.stats.response_bytes,
                "roundtrip_ms": result.stats.roundtrip_ms,
                "compute_ms": result.stats.compute_ms,
            }
        )
    total_ms = (time.perf_counter_ns() - chain_start) / 1_000_000.0
    if hop_rows:
        hop_rows[-1]["chain_total_ms"] = total_ms
    return activation, hop_rows


def _run_authenticated_chain(
    clients: list[RemoteNodeClient],
    x_input: torch.Tensor,
    session,
    quantization: QuantizationConfig,
) -> tuple[ProofBundle, list[dict[str, object]]]:
    activation = x_input
    z_prev = session.z0
    proof_items = []
    hop_rows: list[dict[str, object]] = []
    chain_start = time.perf_counter_ns()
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
        hop_rows.append(
            {
                "worker_label": result.worker_label,
                "worker_device": result.worker_device,
                "request_bytes": result.stats.request_bytes,
                "response_bytes": result.stats.response_bytes,
                "roundtrip_ms": result.stats.roundtrip_ms,
                "compute_ms": result.stats.compute_ms,
            }
        )
    total_ms = (time.perf_counter_ns() - chain_start) / 1_000_000.0
    if hop_rows:
        hop_rows[-1]["chain_total_ms"] = total_ms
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
    return bundle, hop_rows


def _mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def _worker_chain_label(specs: list[RemoteWorkerSpec]) -> str:
    return " -> ".join(spec.worker_label for spec in specs)


def run_single_config(
    *,
    run_id: str,
    model_type: str,
    encoding: str,
    seed: int,
    num_samples: int,
    warmup_runs: int,
    data_root: str,
    worker_specs: list[RemoteWorkerSpec],
    channel_axis: int,
    notes: str,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    quantization = _quant_config_from_encoding(encoding, channel_axis)
    route_id = build_m5_route_id(run_id, model_type, encoding, channel_axis)
    model_version = f"m5-{run_id.lower()}-{model_type}-v1"
    worker_labels = [spec.worker_label for spec in worker_specs]
    clients = [
        RemoteNodeClient(spec, timeout_s=300.0 if spec.worker_device == "npu" else 30.0)
        for spec in worker_specs
    ]

    registry: list[RegistryEntry] = []
    for index, (client, expected_label) in enumerate(zip(clients, worker_labels), start=1):
        ping = client.ping()
        if str(ping["worker_label"]) != expected_label:
            raise RuntimeError(
                f"worker label mismatch for {client.spec.host}:{client.spec.port}: "
                f"expected {expected_label}, got {ping['worker_label']}"
            )
        if str(ping["route_id"]) != route_id:
            raise RuntimeError(
                f"route mismatch for {client.spec.host}:{client.spec.port}: "
                f"expected {route_id}, got {ping['route_id']}"
            )
        registry.append(
            RegistryEntry(
                index=index,
                device_id=expected_label,
                key=generate_key(seed=seed + index),
                measurement=str(ping["measurement"]),
            )
        )

    input_samples = _build_input_samples(model_type, num_samples=num_samples + warmup_runs, seed=seed, data_root=data_root)

    for warmup_index in range(warmup_runs):
        x_input = input_samples[warmup_index]
        session = create_session(route_id, model_version, x_input)
        _run_plain_chain(clients, x_input)
        _run_authenticated_chain(clients, x_input, session, quantization)

    sample_rows: list[dict[str, object]] = []
    accepts: list[int] = []
    qmatches: list[int] = []
    frrs: list[int] = []
    plain_times_ms: list[float] = []
    auth_times_ms: list[float] = []
    delta_times_ms: list[float] = []
    delta_b_protocol: list[float] = []
    delta_b_end_to_end: list[float] = []
    network_stack_overhead: list[float] = []
    p_serialized: list[float] = []

    for sample_index in range(num_samples):
        x_input = input_samples[warmup_runs + sample_index]
        session = create_session(route_id, model_version, x_input)

        plain_output, plain_hops = _run_plain_chain(clients, x_input)
        proof, auth_hops = _run_authenticated_chain(clients, x_input, session, quantization)
        verdict = verify_proof(proof, registry, session, x_input)
        qmatch = encode_activation(proof.output, mode=quantization) == encode_activation(plain_output, mode=quantization)
        accept = int(verdict.accepted)
        frr_indicator = 1 - accept  # QMatch is a separate reference comparison.

        breakdown = proof_size_breakdown(proof)
        plain_total_ms = float(plain_hops[-1]["chain_total_ms"]) if plain_hops else 0.0
        auth_total_ms = float(auth_hops[-1]["chain_total_ms"]) if auth_hops else 0.0
        plain_bytes = sum(int(hop["request_bytes"]) + int(hop["response_bytes"]) for hop in plain_hops)
        auth_bytes = sum(int(hop["request_bytes"]) + int(hop["response_bytes"]) for hop in auth_hops)
        protocol_bytes = breakdown["z_bytes"] + breakdown["proof_items_bytes"]
        end_to_end_delta = auth_bytes - plain_bytes

        accepts.append(accept)
        qmatches.append(int(qmatch))
        frrs.append(frr_indicator)
        plain_times_ms.append(plain_total_ms)
        auth_times_ms.append(auth_total_ms)
        delta_times_ms.append(auth_total_ms - plain_total_ms)
        delta_b_protocol.append(float(protocol_bytes))
        delta_b_end_to_end.append(float(end_to_end_delta))
        network_stack_overhead.append(float(end_to_end_delta - protocol_bytes))
        p_serialized.append(float(breakdown["total_bytes"]))

        sample_rows.append(
            {
                "run_id": run_id,
                "sample_index": sample_index,
                "model": model_type,
                "encoding": _quant_label(quantization),
                "accept": accept,
                "qmatch": int(qmatch),
                "frr": frr_indicator,
                "T_plain_ms": round(plain_total_ms, 6),
                "T_auth_ms": round(auth_total_ms, 6),
                "delta_T_ms": round(auth_total_ms - plain_total_ms, 6),
                "delta_B_protocol_bytes": protocol_bytes,
                "delta_B_end_to_end_bytes": end_to_end_delta,
                "network_stack_overhead_bytes": end_to_end_delta - protocol_bytes,
                "P_serialized_bytes": breakdown["total_bytes"],
                "worker_chain": _worker_chain_label(worker_specs),
                "notes": notes,
            }
        )

    summary_row = {
        "run_id": run_id,
        "model": model_type,
        "encoding": _quant_label(quantization),
        "num_samples": num_samples,
        "accept_rate": round(_mean([float(value) for value in accepts]), 6),
        "QMatch": round(_mean([float(value) for value in qmatches]), 6),
        "FRR": round(_mean([float(value) for value in frrs]), 6),
        "T_plain_ms": round(_mean(plain_times_ms), 6),
        "T_auth_ms": round(_mean(auth_times_ms), 6),
        "delta_T_ms": round(_mean(delta_times_ms), 6),
        "delta_B_protocol_bytes": round(_mean(delta_b_protocol), 2),
        "delta_B_end_to_end_bytes": round(_mean(delta_b_end_to_end), 2),
        "network_stack_overhead_bytes": round(_mean(network_stack_overhead), 2),
        "P_serialized_bytes": round(_mean(p_serialized), 2),
        "worker_chain": _worker_chain_label(worker_specs),
        "notes": notes,
    }
    return summary_row, sample_rows


def _write_outputs(
    *,
    output_prefix: str,
    summary_rows: list[dict[str, object]],
    sample_rows: list[dict[str, object]],
) -> tuple[Path, Path, Path]:
    from src.utils.artifacts import append_manifest, write_versioned_csv, write_versioned_json

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_versioned, summary_latest = write_versioned_csv(
        Path("results") / f"{output_prefix}_summary.csv",
        summary_rows,
        fieldnames=list(summary_rows[0].keys()),
        timestamp=timestamp,
    )
    sample_versioned, sample_latest = write_versioned_csv(
        Path("results") / f"{output_prefix}_samples.csv",
        sample_rows,
        fieldnames=list(sample_rows[0].keys()),
        timestamp=timestamp,
    )
    json_versioned, json_latest = write_versioned_json(
        Path("results") / f"{output_prefix}_summary.json",
        {"summary_rows": summary_rows, "sample_rows": sample_rows},
        timestamp=timestamp,
    )

    manifest_ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    append_manifest(
        [
            (manifest_ts, "/experiment-bridge", summary_versioned.as_posix(), "results", "M5 real-chain summary table"),
            (manifest_ts, "/experiment-bridge", summary_latest.as_posix(), "results", "latest copy"),
            (manifest_ts, "/experiment-bridge", sample_versioned.as_posix(), "results", "M5 real-chain per-sample rows"),
            (manifest_ts, "/experiment-bridge", sample_latest.as_posix(), "results", "latest copy"),
            (manifest_ts, "/experiment-bridge", json_versioned.as_posix(), "results", "M5 real-chain JSON summary"),
            (manifest_ts, "/experiment-bridge", json_latest.as_posix(), "results", "latest copy"),
        ]
    )
    return summary_latest, sample_latest, json_latest


def _coerce_summary_value(key: str, value: str) -> object:
    if key in {"num_samples"}:
        return int(float(value))
    if key in {
        "accept_rate",
        "QMatch",
        "FRR",
        "T_plain_ms",
        "T_auth_ms",
        "delta_T_ms",
        "delta_B_protocol_bytes",
        "delta_B_end_to_end_bytes",
        "network_stack_overhead_bytes",
        "P_serialized_bytes",
    }:
        return float(value)
    return value


def _load_saved_summary_rows(summary_paths: list[Path]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for summary_path in summary_paths:
        with summary_path.open("r", encoding="utf-8", newline="") as handle:
            csv_rows = list(csv.DictReader(handle))
        if len(csv_rows) != 1:
            raise ValueError(f"Expected exactly one summary row in {summary_path.as_posix()}, found {len(csv_rows)}")
        rows.append({key: _coerce_summary_value(key, value) for key, value in csv_rows[0].items()})
    return rows


def build_real_rollup_rows(summary_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    order = {run_id: index for index, run_id in enumerate(REAL_MULTI_HOST_RUN_ORDER)}
    ordered_rows = sorted(
        summary_rows,
        key=lambda row: (order.get(str(row["run_id"]), len(order)), str(row["run_id"])),
    )
    rollup_rows: list[dict[str, object]] = []
    for row in ordered_rows:
        run_id = str(row["run_id"])
        rollup_rows.append(
            {
                "run_id": run_id,
                "purpose": REAL_MULTI_HOST_PURPOSES.get(run_id, "ad_hoc"),
                "model": row["model"],
                "encoding": row["encoding"],
                "num_samples": row["num_samples"],
                "accept_rate": row["accept_rate"],
                "QMatch": row["QMatch"],
                "FRR": row["FRR"],
                "delta_T_ms": row["delta_T_ms"],
                "delta_B_protocol_bytes": row["delta_B_protocol_bytes"],
                "delta_B_end_to_end_bytes": row["delta_B_end_to_end_bytes"],
                "network_stack_overhead_bytes": row["network_stack_overhead_bytes"],
                "P_serialized_bytes": row["P_serialized_bytes"],
                "worker_chain": row["worker_chain"],
                "status_note": REAL_MULTI_HOST_STATUS_NOTES.get(run_id, ""),
                "source_notes": row["notes"],
            }
        )
    return rollup_rows


def _write_report_outputs(
    *,
    output_prefix: str,
    report_rows: list[dict[str, object]],
    raw_summary_rows: list[dict[str, object]],
    source_files: list[str],
    blocking_notes: list[str],
) -> tuple[Path, Path]:
    from src.utils.artifacts import append_manifest, write_versioned_csv, write_versioned_json

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_versioned, csv_latest = write_versioned_csv(
        Path("results") / f"{output_prefix}.csv",
        report_rows,
        fieldnames=list(report_rows[0].keys()),
        timestamp=timestamp,
    )
    json_versioned, json_latest = write_versioned_json(
        Path("results") / f"{output_prefix}.json",
        {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "source_files": source_files,
            "blocking_notes": blocking_notes,
            "report_rows": report_rows,
            "raw_summary_rows": raw_summary_rows,
        },
        timestamp=timestamp,
    )

    manifest_ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    append_manifest(
        [
            (manifest_ts, "/experiment-bridge", csv_versioned.as_posix(), "results", "M5 real-chain rollup table"),
            (manifest_ts, "/experiment-bridge", csv_latest.as_posix(), "results", "latest copy"),
            (manifest_ts, "/experiment-bridge", json_versioned.as_posix(), "results", "M5 real-chain rollup JSON"),
            (manifest_ts, "/experiment-bridge", json_latest.as_posix(), "results", "latest copy"),
        ]
    )
    return csv_latest, json_latest


def generate_real_rollup_report(
    *,
    summary_glob: str,
    output_prefix: str,
    expected_run_ids: list[str],
    blocking_notes: list[str],
) -> tuple[list[dict[str, object]], tuple[Path, Path]]:
    summary_paths = sorted(Path().glob(summary_glob))
    if not summary_paths:
        raise FileNotFoundError(f"No summary files matched '{summary_glob}'")

    summary_rows = _load_saved_summary_rows(summary_paths)
    observed_run_ids = [str(row["run_id"]) for row in summary_rows]
    duplicate_run_ids = {run_id for run_id in observed_run_ids if observed_run_ids.count(run_id) > 1}
    if duplicate_run_ids:
        raise RuntimeError(f"Duplicate run IDs found in report inputs: {sorted(duplicate_run_ids)}")

    missing_run_ids = [run_id for run_id in expected_run_ids if run_id not in observed_run_ids]
    if missing_run_ids:
        raise RuntimeError(f"Missing expected run IDs for M5 rollup: {missing_run_ids}")

    report_rows = build_real_rollup_rows(summary_rows)
    output_paths = _write_report_outputs(
        output_prefix=output_prefix,
        report_rows=report_rows,
        raw_summary_rows=summary_rows,
        source_files=[path.as_posix() for path in summary_paths],
        blocking_notes=blocking_notes,
    )
    return report_rows, output_paths


def _launch_localhost_workers(
    *,
    model_type: str,
    encoding: str,
    seed: int,
    route_id: str,
    channel_axis: int,
    device_arg: str,
) -> tuple[list[RemoteWorkerSpec], list[WorkerServerHandle]]:
    device = resolve_experiment_device(device_arg)
    quantization = _quant_config_from_encoding(encoding, channel_axis)
    nodes = _build_fixture_nodes(
        model_type=model_type,
        num_shards=len(DEFAULT_WORKER_LABELS),
        seed=seed,
        route_id=route_id,
        quantization=quantization,
        worker_labels=list(DEFAULT_WORKER_LABELS),
        device=device,
    )
    handles: list[WorkerServerHandle] = []
    specs: list[RemoteWorkerSpec] = []
    for worker_label, node in zip(DEFAULT_WORKER_LABELS, nodes):
        handle = start_worker_server(
            RemoteShardWorker(node, worker_label=worker_label, device=device),
            host="127.0.0.1",
            port=0,
        )
        handles.append(handle)
        specs.append(
            RemoteWorkerSpec(
                host=handle.host,
                port=handle.port,
                worker_label=worker_label,
                worker_device=str(device),
            )
        )
    return specs, handles


def run_localhost_suite(
    *,
    seed: int,
    num_samples: int,
    warmup_runs: int,
    data_root: str,
    channel_axis: int,
    device_arg: str,
    output_prefix: str,
) -> tuple[list[dict[str, object]], list[dict[str, object]], tuple[Path, Path, Path]]:
    run_plan = [
        {
            "run_id": "R022",
            "model_type": "mlp",
            "encoding": "int8_pc",
            "num_samples": min(4, num_samples),
            "notes": "localhost transport preflight for the real-chain sanity gate; not a final cross-hardware result",
        },
        {
            "run_id": "R023",
            "model_type": "mlp",
            "encoding": "int8_pc",
            "num_samples": num_samples,
            "notes": "localhost preflight for the prioritized INT8/per-channel M5 quantization path",
        },
        {
            "run_id": "R024",
            "model_type": "mlp",
            "encoding": "fp16",
            "num_samples": num_samples,
            "notes": "localhost preflight for the FP16 comparison path; real heterogeneous verdict still requires remote hardware",
        },
        {
            "run_id": "R025",
            "model_type": "small_cnn",
            "encoding": "int8_pc",
            "num_samples": min(4, num_samples),
            "notes": "localhost preflight for the small CNN extension before DaVinci Mini deployment",
        },
    ]

    summary_rows: list[dict[str, object]] = []
    sample_rows: list[dict[str, object]] = []

    for run_spec in run_plan:
        route_id = build_m5_route_id(
            str(run_spec["run_id"]),
            str(run_spec["model_type"]),
            str(run_spec["encoding"]),
            channel_axis,
        )
        worker_specs, handles = _launch_localhost_workers(
            model_type=str(run_spec["model_type"]),
            encoding=str(run_spec["encoding"]),
            seed=seed,
            route_id=route_id,
            channel_axis=channel_axis,
            device_arg=device_arg,
        )
        try:
            summary_row, run_sample_rows = run_single_config(
                run_id=str(run_spec["run_id"]),
                model_type=str(run_spec["model_type"]),
                encoding=str(run_spec["encoding"]),
                seed=seed,
                num_samples=int(run_spec["num_samples"]),
                warmup_runs=warmup_runs,
                data_root=data_root,
                worker_specs=worker_specs,
                channel_axis=channel_axis,
                notes=str(run_spec["notes"]),
            )
        finally:
            for handle in handles:
                handle.close()
        summary_rows.append(summary_row)
        sample_rows.extend(run_sample_rows)

    r023_summary = next(row for row in summary_rows if row["run_id"] == "R023")
    summary_rows.append(
        {
            "run_id": "R026",
            "model": "mlp",
            "encoding": r023_summary["encoding"],
            "num_samples": r023_summary["num_samples"],
            "accept_rate": r023_summary["accept_rate"],
            "QMatch": r023_summary["QMatch"],
            "FRR": r023_summary["FRR"],
            "T_plain_ms": r023_summary["T_plain_ms"],
            "T_auth_ms": r023_summary["T_auth_ms"],
            "delta_T_ms": r023_summary["delta_T_ms"],
            "delta_B_protocol_bytes": r023_summary["delta_B_protocol_bytes"],
            "delta_B_end_to_end_bytes": r023_summary["delta_B_end_to_end_bytes"],
            "network_stack_overhead_bytes": r023_summary["network_stack_overhead_bytes"],
            "P_serialized_bytes": r023_summary["P_serialized_bytes"],
            "worker_chain": r023_summary["worker_chain"],
            "notes": (
                "derived from the R023 stable INT8/per-channel localhost preflight; "
                "final network-stack overhead numbers still require 4070TiS + 4090D + DaVinci Mini"
            ),
        }
    )

    output_paths = _write_outputs(output_prefix=output_prefix, summary_rows=summary_rows, sample_rows=sample_rows)
    return summary_rows, sample_rows, output_paths


def _run_remote_single_from_args(args: argparse.Namespace) -> tuple[dict[str, object], list[dict[str, object]], tuple[Path, Path, Path]]:
    if args.localhost_demo:
        route_id = build_m5_route_id(args.run_id, args.model_type, args.encoding, args.channel_axis)
        worker_specs, handles = _launch_localhost_workers(
            model_type=args.model_type,
            encoding=args.encoding,
            seed=args.seed,
            route_id=route_id,
            channel_axis=args.channel_axis,
            device_arg=args.device,
        )
        notes = "localhost transport preflight; replace with real workers for the final M5 hardware result"
    else:
        if len(args.worker) != 3:
            raise ValueError("Provide exactly three --worker specs when not using --localhost-demo")
        worker_specs = _parse_worker_specs(args.worker)
        handles = []
        notes = (
            "remote worker execution; verify that the worker startup config matches this run's "
            "model, route, and quantization settings"
        )

    try:
        summary_row, sample_rows = run_single_config(
            run_id=args.run_id,
            model_type=args.model_type,
            encoding=args.encoding,
            seed=args.seed,
            num_samples=args.num_samples,
            warmup_runs=args.warmup_runs,
            data_root=args.data_root,
            worker_specs=worker_specs,
            channel_axis=args.channel_axis,
            notes=notes,
        )
    finally:
        for handle in handles:
            handle.close()

    output_prefix = args.output_prefix or f"m5_real_chain_{args.run_id.lower()}"
    output_paths = _write_outputs(output_prefix=output_prefix, summary_rows=[summary_row], sample_rows=sample_rows)
    return summary_row, sample_rows, output_paths


def _serve_worker(args: argparse.Namespace) -> None:
    device = resolve_experiment_device(args.device)
    quantization = _quant_config_from_encoding(args.encoding, args.channel_axis)
    node = _build_worker_node(
        model_type=args.model_type,
        num_shards=args.num_shards,
        seed=args.seed,
        route_id=args.route_id,
        quantization=quantization,
        worker_label=args.worker_label,
        shard_index=args.shard_index,
        device=device,
    )
    handle = start_worker_server(
        RemoteShardWorker(node, worker_label=args.worker_label, device=device),
        host=args.host,
        port=args.port,
    )
    print(
        f"M5 worker ready at {handle.host}:{handle.port} "
        f"label={args.worker_label} model={args.model_type} encoding={args.encoding} device={device}"
    )
    try:
        handle.thread.join()
    except KeyboardInterrupt:
        handle.close()


def main() -> None:
    args = _parse_args()
    if args.command == "worker":
        _serve_worker(args)
        return
    if args.command == "report":
        expected_run_ids = args.expected_run_id or list(REAL_MULTI_HOST_RUN_ORDER)
        report_rows, output_paths = generate_real_rollup_report(
            summary_glob=args.summary_glob,
            output_prefix=args.output_prefix,
            expected_run_ids=expected_run_ids,
            blocking_notes=args.blocking_note,
        )
        for row in report_rows:
            print(
                f"{row['run_id']}: purpose={row['purpose']}, model={row['model']}, "
                f"encoding={row['encoding']}, QMatch={row['QMatch']}, FRR={row['FRR']}"
            )
        print(f"Saved {output_paths[0].as_posix()}")
        return
    if args.command == "run":
        summary_row, _, output_paths = _run_remote_single_from_args(args)
        print(summary_row)
        print(f"Saved {output_paths[0].as_posix()}")
        return
    if args.command == "suite":
        summary_rows, _, output_paths = run_localhost_suite(
            seed=args.seed,
            num_samples=args.num_samples,
            warmup_runs=args.warmup_runs,
            data_root=args.data_root,
            channel_axis=args.channel_axis,
            device_arg=args.device,
            output_prefix=args.output_prefix,
        )
        print("=" * 72)
        print("M5 localhost preflight complete")
        print("=" * 72)
        for row in summary_rows:
            print(
                f"{row['run_id']}: model={row['model']}, encoding={row['encoding']}, "
                f"accept_rate={row['accept_rate']}, QMatch={row['QMatch']}, FRR={row['FRR']}"
            )
        print(f"Saved {output_paths[0].as_posix()}")
        return
    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
