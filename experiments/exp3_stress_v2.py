"""Experiment 3 stress test v2: bounded perturbation matching Theorem 2's assumption.

Uses clipped noise: |perturbation| <= epsilon deterministically,
so the Theorem 2 precondition is strictly satisfied.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from src.config import (
    EXP_NUM_SAMPLES,
    MLP_HIDDEN_DIM, MLP_INPUT_DIM, MLP_NUM_LAYERS, MLP_OUTPUT_DIM,
    RESNET_INPUT_CHANNELS, RESNET_NUM_CLASSES,
    SEED, TOPOLOGY_DEPTHS,
    TRANSFORMER_DIM, TRANSFORMER_HEADS, TRANSFORMER_LAYERS,
    TRANSFORMER_NUM_CLASSES, TRANSFORMER_SEQ_LEN,
    generate_key,
)
from src.models.mlp import create_mlp_shards
from src.models.resnet import create_resnet_shards
from src.models.transformer import create_transformer_shards
from src.protocol.encoding import encode_activation, QuantizationConfig
from src.protocol.chain import run_plain_inference
from src.protocol.node import create_node_chain, build_registry
from src.protocol.session import create_session
from src.utils.artifacts import append_manifest, write_versioned_csv, write_versioned_json

MODEL_ORDER = ("mlp", "resnet", "transformer")

STRESS_CONFIGS = [
    ("int4_per_tensor", {"mode": "int8", "num_bits": 4, "granularity": "per_tensor"}),
    ("int8_per_tensor", {"mode": "int8", "num_bits": 8, "granularity": "per_tensor"}),
    ("int8_reduced_range", {"mode": "int8", "num_bits": 8, "granularity": "per_tensor", "scale": 0.5}),
]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--num-samples", type=int, default=EXP_NUM_SAMPLES)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    return parser.parse_args()


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        return torch.device("cuda")
    return torch.device("cpu")


def _make_generator(seed: int, device: torch.device) -> torch.Generator:
    if device.type == "cuda":
        return torch.Generator(device="cuda").manual_seed(seed)
    return torch.Generator().manual_seed(seed)


def _build_shards(model_type: str, num_shards: int, seed: int, device: torch.device):
    if model_type == "mlp":
        shards = create_mlp_shards(
            MLP_INPUT_DIM, MLP_HIDDEN_DIM, MLP_OUTPUT_DIM,
            max(MLP_NUM_LAYERS, num_shards), num_shards, seed=seed,
        )
    elif model_type == "resnet":
        shards = create_resnet_shards(RESNET_NUM_CLASSES, RESNET_INPUT_CHANNELS, num_shards, seed=seed)
    elif model_type == "transformer":
        shards = create_transformer_shards(
            TRANSFORMER_DIM, TRANSFORMER_HEADS, max(TRANSFORMER_LAYERS, num_shards),
            TRANSFORMER_SEQ_LEN, TRANSFORMER_NUM_CLASSES, num_shards, seed=seed,
        )
    else:
        raise ValueError(f"Unsupported model type: {model_type}")
    return [shard.to(device).eval() for shard in shards]


def _make_input(model_type: str, generator: torch.Generator, device: torch.device) -> torch.Tensor:
    if model_type == "mlp":
        return torch.randn(1, MLP_INPUT_DIM, generator=generator, device=device)
    if model_type == "resnet":
        return torch.randn(1, RESNET_INPUT_CHANNELS, 32, 32, generator=generator, device=device)
    if model_type == "transformer":
        return torch.randn(1, TRANSFORMER_SEQ_LEN, TRANSFORMER_DIM, generator=generator, device=device)
    raise ValueError(f"Unsupported model type: {model_type}")


def _bounded_perturbation(tensor: torch.Tensor, epsilon: float) -> torch.Tensor:
    """Add clipped uniform noise: |delta| <= epsilon deterministically.
    
    This strictly satisfies Theorem 2's precondition: |error_j| <= epsilon for all j.
    """
    noise = torch.empty_like(tensor).uniform_(-epsilon, epsilon)
    return tensor + noise


def _quantize_with_config(tensor: torch.Tensor, config: QuantizationConfig) -> bytes:
    arr = tensor.detach().cpu().numpy().astype(np.float32)
    if config.mode in ("int8",):
        if config.granularity == "per_tensor":
            max_abs = float(np.max(np.abs(arr))) if arr.size else 0.0
            scale = config.scale if config.scale is not None else (max_abs / ((2 ** (config.num_bits - 1)) - 1) if max_abs > 0 else 1.0)
            levels = 2 ** (config.num_bits - 1) - 1
            quantized = np.clip(np.round(arr / scale), -levels - 1, levels).astype(np.int8 if config.num_bits <= 8 else np.int16)
            return quantized.tobytes(order="C")
        else:
            return encode_activation(tensor, mode=config)
    return encode_activation(tensor, mode=config.mode)


def _cell_width_for_config(tensor: torch.Tensor, config: QuantizationConfig) -> float:
    arr = tensor.detach().cpu().numpy().astype(np.float32)
    if arr.size == 0:
        return 1.0
    max_abs = float(np.max(np.abs(arr))) if arr.size else 0.0
    scale = config.scale if config.scale is not None else (max_abs / ((2 ** (config.num_bits - 1)) - 1) if max_abs > 0 else 1.0)
    return 2.0 * scale


def _theory_bound_stress(reference_output: torch.Tensor, epsilon: float, config: QuantizationConfig) -> float:
    if epsilon <= 0.0:
        return 1.0
    delta = _cell_width_for_config(reference_output, config)
    if delta <= 0.0:
        return 0.0
    hazard = min(1.0, (2.0 * epsilon) / delta)
    M = reference_output.numel()
    return max(0.0, (1.0 - hazard) ** M)


def _run_single_stress_config(
    model_type: str,
    num_shards: int,
    config_label: str,
    config_kwargs: dict,
    epsilon_values: list[float],
    base_seed: int,
    num_samples: int,
    device: torch.device,
) -> list[dict[str, str]]:
    seed_offset = MODEL_ORDER.index(model_type) * 10_000 + num_shards * 100
    generator = _make_generator(base_seed + seed_offset, device)
    quant_config = QuantizationConfig(**config_kwargs)

    route_id = f"route_stress2_{model_type}_{num_shards}_{config_label}"
    model_version = f"stress2-{model_type}-v1"

    shards = _build_shards(model_type, num_shards, base_seed + seed_offset, device)
    keys = [generate_key(seed=base_seed + seed_offset + idx) for idx in range(1, num_shards + 1)]
    ref_quant = "int8_pc"
    nodes = create_node_chain(shards, keys, route_id=route_id, quantization=ref_quant)

    rows: list[dict[str, str]] = []
    for epsilon in epsilon_values:
        qmatch_count = 0
        bound_values: list[float] = []
        violation_count = 0

        for _ in range(num_samples):
            x_input = _make_input(model_type, generator, device)
            session = create_session(route_id, model_version, x_input)
            reference_output = run_plain_inference(nodes, x_input)

            if epsilon > 0.0:
                perturbed_output = _bounded_perturbation(reference_output, epsilon)
            else:
                perturbed_output = reference_output

            ref_encoded_stress = _quantize_with_config(reference_output, quant_config)
            perturbed_encoded_stress = _quantize_with_config(perturbed_output, quant_config)
            qmatch = (perturbed_encoded_stress == ref_encoded_stress)
            if qmatch:
                qmatch_count += 1

            bound = _theory_bound_stress(reference_output, epsilon, quant_config)
            bound_values.append(bound)

            qm_float = 1.0 if qmatch else 0.0
            if qm_float < bound - 0.001:
                violation_count += 1

        qmatch_rate = qmatch_count / num_samples
        bound_mean = statistics.fmean(bound_values) if bound_values else 0.0
        delta_qmatch = qmatch_rate - bound_mean

        rows.append({
            "model": model_type,
            "N": str(num_shards),
            "stress_config": config_label,
            "num_bits": str(config_kwargs.get("num_bits", 8)),
            "granularity": config_kwargs.get("granularity", "per_channel"),
            "epsilon": f"{epsilon:.6f}",
            "perturbation": "uniform_bounded",
            "QMatch": f"{qmatch_rate:.6f}",
            "Bound_theory": f"{bound_mean:.6f}",
            "delta_QMatch": f"{delta_qmatch:.6f}",
            "violations": str(violation_count),
        })
        print(
            f"    eps={epsilon:.4f}: QMatch={qmatch_rate:.4f}, "
            f"Bound={bound_mean:.6f}, delta={delta_qmatch:.6f}, violations={violation_count}"
        )

    return rows


def run_exp3_stress_v2(
    base_seed: int = SEED,
    num_samples: int = EXP_NUM_SAMPLES,
    device_arg: str = "auto",
) -> list[dict[str, str]]:
    device = _resolve_device(device_arg)
    all_rows: list[dict[str, str]] = []
    epsilon_values = [0.0, 0.001, 0.005, 0.01, 0.05, 0.1, 0.2, 0.5]

    print("=" * 72)
    print("Experiment 3 Stress Test v2: Bounded Perturbation (Theorem 2 compliant)")
    print("=" * 72)
    print(f"Device: {device}, perturbation: uniform in [-eps, +eps]")

    for model_type in MODEL_ORDER:
        for num_shards in TOPOLOGY_DEPTHS:
            for config_label, config_kwargs in STRESS_CONFIGS:
                print(f"  model={model_type}, N={num_shards}, config={config_label}")
                rows = _run_single_stress_config(
                    model_type, num_shards, config_label, config_kwargs,
                    epsilon_values, base_seed, num_samples, device,
                )
                all_rows.extend(rows)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    fieldnames = [
        "model", "N", "stress_config", "num_bits", "granularity",
        "epsilon", "perturbation", "QMatch", "Bound_theory", "delta_QMatch", "violations",
    ]
    versioned, latest = write_versioned_csv(
        Path("results") / "exp3_stress_bounded.csv",
        all_rows,
        fieldnames=fieldnames,
        timestamp=timestamp,
    )
    bundle_versioned, bundle_latest = write_versioned_json(
        Path("results") / "exp3_stress_bounded_bundle.json",
        {
            "milestone": "M2_stress_v2",
            "experiment": "exp3_stress_bounded",
            "perturbation": "uniform_bounded",
            "note": "Uses clipped uniform noise: |delta| <= epsilon, strictly matching Theorem 2 precondition",
            "seed": base_seed,
            "num_samples": num_samples,
            "device": str(device),
            "rows": all_rows,
        },
        timestamp=timestamp,
    )

    manifest_ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    append_manifest([
        (manifest_ts, "/experiment-bridge", versioned.as_posix(), "results",
         "M2 exp3 stress test v2: bounded perturbation, Theorem 2 compliant"),
        (manifest_ts, "/experiment-bridge", latest.as_posix(), "results", "latest copy"),
        (manifest_ts, "/experiment-bridge", bundle_versioned.as_posix(), "results", "M2 exp3 stress bounded bundle"),
        (manifest_ts, "/experiment-bridge", bundle_latest.as_posix(), "results", "latest copy"),
    ])

    print(f"\nSaved {latest.as_posix()}")
    print(f"Saved {bundle_latest.as_posix()}")
    return all_rows


if __name__ == "__main__":
    args = _parse_args()
    run_exp3_stress_v2(base_seed=args.seed, num_samples=args.num_samples, device_arg=args.device)
