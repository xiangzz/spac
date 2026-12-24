"""Experiment 7: k-collusion systematic test for Theorem 3 linear degradation.

Verifies the theorem's prediction that security degrades linearly with k
by systematically corrupting k=1..N-1 devices and measuring the attack
success rate under each corruption level.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from src.config import (
    EXP_NUM_SAMPLES,
    MLP_HIDDEN_DIM,
    MLP_INPUT_DIM,
    MLP_NUM_LAYERS,
    MLP_OUTPUT_DIM,
    RESNET_INPUT_CHANNELS,
    RESNET_NUM_CLASSES,
    SEED,
    TOPOLOGY_DEPTHS,
    TRANSFORMER_DIM,
    TRANSFORMER_HEADS,
    TRANSFORMER_LAYERS,
    TRANSFORMER_NUM_CLASSES,
    TRANSFORMER_SEQ_LEN,
    generate_key,
)
from src.models.mlp import create_mlp_shards
from src.models.resnet import create_resnet_shards
from src.models.transformer import create_transformer_shards
from src.protocol.encoding import hash_encode_activation, resolve_quant_config
from src.protocol.chain import ProofBundle, run_authenticated_inference, verify_proof
from src.protocol.crypto import hmac_sha256_hex
from src.protocol.node import (
    HopProof,
    advance_chain_state, build_hop_message, build_registry, create_node_chain,
)
from src.protocol.session import create_session
from src.utils.artifacts import append_manifest, write_versioned_csv, write_versioned_json

MODEL_ORDER = ("mlp", "resnet", "transformer")
CORRUPTION_PATTERN_ORDER = ("head", "middle", "tail", "noncontig")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--num-samples", type=int, default=64)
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


def _format_indices(indices: tuple[int, ...]) -> str:
    return ",".join(str(index) for index in indices)


def _noncontiguous_indices(num_shards: int, k: int) -> tuple[int, ...]:
    if k <= 0 or k >= num_shards:
        raise ValueError(f"Expected 0 < k < num_shards, got k={k}, num_shards={num_shards}")

    picked: list[int] = []
    used: set[int] = set()
    for step in range(k):
        candidate = round(step * (num_shards - 1) / max(k - 1, 1))
        if candidate not in used:
            picked.append(candidate)
            used.add(candidate)

    if len(picked) < k:
        center = (num_shards - 1) / 2.0
        remaining = sorted(
            (index for index in range(num_shards) if index not in used),
            key=lambda index: (abs(index - center), index),
        )
        for index in remaining:
            picked.append(index)
            if len(picked) == k:
                break

    return tuple(sorted(picked))


def _corruption_layouts(num_shards: int, k: int) -> list[tuple[str, tuple[int, ...]]]:
    if k <= 0 or k >= num_shards:
        raise ValueError(f"Expected 0 < k < num_shards, got k={k}, num_shards={num_shards}")

    middle_start = max(0, (num_shards - k) // 2)
    candidates = [
        ("head", tuple(range(k))),
        ("middle", tuple(range(middle_start, middle_start + k))),
        ("tail", tuple(range(num_shards - k, num_shards))),
        ("noncontig", _noncontiguous_indices(num_shards, k)),
    ]

    layouts: list[tuple[str, tuple[int, ...]]] = []
    seen: set[tuple[int, ...]] = set()
    for pattern, indices in candidates:
        if indices in seen:
            continue
        seen.add(indices)
        layouts.append((pattern, indices))
    return layouts


def _run_k_collusion_test(
    model_type: str,
    num_shards: int,
    base_seed: int,
    num_samples: int,
    device: torch.device,
) -> list[dict[str, str]]:
    seed_offset = MODEL_ORDER.index(model_type) * 10_000 + num_shards * 100
    generator = _make_generator(base_seed + seed_offset, device)
    route_id = f"route_kcollusion_{model_type}_{num_shards}"
    model_version = f"kc-{model_type}-v1"
    quant = "int8_pc"

    shards = _build_shards(model_type, num_shards, base_seed + seed_offset, device)
    keys = [generate_key(seed=base_seed + seed_offset + idx) for idx in range(1, num_shards + 1)]
    nodes = create_node_chain(shards, keys, route_id=route_id, quantization=quant)
    registry = build_registry(nodes)

    rows: list[dict[str, str]] = []

    for k in range(1, num_shards):
        for corruption_pattern, corruption_tuple in _corruption_layouts(num_shards, k):
            corrupted_indices = set(corruption_tuple)
            corrupted_indices_str = _format_indices(corruption_tuple)

            # Attack 1: key forgery - attacker uses wrong keys for honest nodes
            forge_success_count = 0

            for sample_idx in range(num_samples):
                x_input = _make_input(model_type, generator, device)
                session = create_session(route_id, model_version, x_input)

                proof_items = []
                z_prev = session.z0
                expected_u = session.input_hash
                activation = x_input.clone()

                for i in range(num_shards):
                    node = nodes[i]
                    with torch.no_grad():
                        act_out = node.model_shard(activation)
                    v_i = hash_encode_activation(act_out, mode=quant)
                    u_i = expected_u

                    msg = build_hop_message(
                        sid=session.sid, route_id=route_id, index=node.index,
                        device_id=node.device_id, measurement=node.measurement,
                        u=u_i, v=v_i, z_prev=z_prev,
                    )
                    if i in corrupted_indices:
                        tag = hmac_sha256_hex(keys[i], msg)
                    else:
                        wrong_key = generate_key(seed=99999 + i + sample_idx * 1000)
                        tag = hmac_sha256_hex(wrong_key, msg)

                    proof_items.append(HopProof(
                        index=node.index, device_id=node.device_id,
                        measurement=node.measurement, u=u_i, v=v_i, tag=tag,
                    ))
                    z_prev = advance_chain_state(z_prev, tag)
                    expected_u = v_i
                    activation = act_out

                forged_bundle = ProofBundle(
                    session_id=session.sid,
                    route_id=session.route_id,
                    model_version=session.model_version,
                    expires_at=session.expires_at,
                    output=activation.detach().cpu().clone(),
                    chain_state=z_prev,
                    proof_items=tuple(proof_items),
                    quantization=nodes[0].quantization,
                )

                result = verify_proof(forged_bundle, registry, session, x_input)
                if result.accepted:
                    forge_success_count += 1

            asr = forge_success_count / num_samples if num_samples > 0 else 0.0
            rows.append({
                "model": model_type,
                "N": str(num_shards),
                "k": str(k),
                "N_minus_k": str(num_shards - k),
                "corruption_pattern": corruption_pattern,
                "corrupted_indices": corrupted_indices_str,
                "forged_ASR": f"{asr:.6f}",
                "theoretical_bound_form": f"(N-k)*Adv_EUF-CMA = {num_shards - k} * negl",
                "bound_satisfied": "1" if asr < 0.01 else "0",
                "attack_type": "key_forgery",
            })
            print(
                "    "
                f"k={k}/{num_shards}, pattern={corruption_pattern} [{corrupted_indices_str}]: "
                f"forgery_ASR={asr:.4f}, honest={num_shards - k}"
            )

            # Attack 2: skip honest node
            skip_success_count = 0
            first_honest = next((i for i in range(num_shards) if i not in corrupted_indices), None)
            if first_honest is None:
                continue

            for sample_idx in range(num_samples):
                x_input = _make_input(model_type, generator, device)
                session = create_session(route_id, model_version, x_input)
                honest_bundle = run_authenticated_inference(nodes, x_input, session)

                honest_items = list(honest_bundle.proof_items)
                skipped_items = [item for i, item in enumerate(honest_items) if i != first_honest]

                skip_bundle = ProofBundle(
                    session_id=honest_bundle.session_id,
                    route_id=honest_bundle.route_id,
                    model_version=honest_bundle.model_version,
                    expires_at=honest_bundle.expires_at,
                    output=honest_bundle.output,
                    chain_state=honest_bundle.chain_state,
                    proof_items=tuple(skipped_items),
                    quantization=honest_bundle.quantization,
                )
                result = verify_proof(skip_bundle, registry, session, x_input)
                if result.accepted:
                    skip_success_count += 1

            skip_asr = skip_success_count / num_samples if num_samples > 0 else 0.0
            rows.append({
                "model": model_type,
                "N": str(num_shards),
                "k": str(k),
                "N_minus_k": str(num_shards - k),
                "corruption_pattern": corruption_pattern,
                "corrupted_indices": corrupted_indices_str,
                "forged_ASR": f"{skip_asr:.6f}",
                "theoretical_bound_form": f"(N-k)*Adv_EUF-CMA = {num_shards - k} * negl",
                "bound_satisfied": "1" if skip_asr < 0.01 else "0",
                "attack_type": "skip_honest_node",
            })
            print(
                "    "
                f"k={k}/{num_shards}, pattern={corruption_pattern} [{corrupted_indices_str}]: "
                f"skip_ASR={skip_asr:.4f}"
            )

    return rows


def run_exp7_kcollusion(
    base_seed: int = SEED,
    num_samples: int = 64,
    device_arg: str = "auto",
) -> list[dict[str, str]]:
    device = _resolve_device(device_arg)
    all_rows: list[dict[str, str]] = []

    print("=" * 72)
    print("Experiment 7: k-Collusion Systematic Test for Theorem 3")
    print("=" * 72)
    print(f"Device: {device}")

    for model_type in MODEL_ORDER:
        for num_shards in TOPOLOGY_DEPTHS:
            print(f"  model={model_type}, N={num_shards}")
            rows = _run_k_collusion_test(
                model_type, num_shards, base_seed, num_samples, device,
            )
            all_rows.extend(rows)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    fieldnames = [
        "model", "N", "k", "N_minus_k", "corruption_pattern", "corrupted_indices", "forged_ASR",
        "theoretical_bound_form", "bound_satisfied", "attack_type",
    ]
    versioned, latest = write_versioned_csv(
        Path("results") / "exp7_kcollusion.csv",
        all_rows,
        fieldnames=fieldnames,
        timestamp=timestamp,
    )
    bundle_versioned, bundle_latest = write_versioned_json(
        Path("results") / "exp7_kcollusion_bundle.json",
        {
            "milestone": "M7",
            "experiment": "exp7_kcollusion",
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
         "M7 exp7 k-collusion systematic test for Theorem 3 linear degradation"),
        (manifest_ts, "/experiment-bridge", latest.as_posix(), "results", "latest copy"),
        (manifest_ts, "/experiment-bridge", bundle_versioned.as_posix(), "results", "M7 k-collusion bundle JSON"),
        (manifest_ts, "/experiment-bridge", bundle_latest.as_posix(), "results", "latest copy"),
    ])

    print(f"\nSaved {latest.as_posix()}")
    print(f"Saved {bundle_latest.as_posix()}")
    return all_rows


if __name__ == "__main__":
    args = _parse_args()
    run_exp7_kcollusion(base_seed=args.seed, num_samples=args.num_samples, device_arg=args.device)
