"""Minimal SPAC smoke test on a deterministic spiking MLP payload."""

from __future__ import annotations

import argparse
from dataclasses import replace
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
from src.models.snn_mlp import create_snn_mlp_shards
from src.protocol.chain import ProofBundle, proof_size_breakdown, run_authenticated_inference, run_plain_inference, verify_proof
from src.protocol.encoding import encode_activation
from src.protocol.node import build_registry, create_node_chain
from src.protocol.session import create_session
from src.utils.artifacts import write_versioned_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-runs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--input-dim", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--output-dim", type=int, default=10)
    parser.add_argument("--num-shards", type=int, default=3)
    parser.add_argument("--timesteps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quant-mode", type=str, default="int8")
    parser.add_argument("--route-id", type=str, default="route_snn_m0")
    parser.add_argument("--model-version", type=str, default="snn-m0-v1")
    return parser.parse_args()


def _tamper_output_bit(bundle: ProofBundle) -> ProofBundle:
    tampered = bundle.output.clone()
    flat = tampered.reshape(-1)
    flat[0] = 1.0 - flat[0]
    return replace(bundle, output=tampered)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed + 1)

    shards = create_snn_mlp_shards(
        args.input_dim,
        args.hidden_dim,
        args.output_dim,
        args.num_shards,
        timesteps=args.timesteps,
        seed=args.seed,
    )
    keys = [generate_key(seed=args.seed + idx) for idx in range(args.num_shards)]
    nodes = create_node_chain(shards, keys, route_id=args.route_id, quantization=args.quant_mode)
    registry = build_registry(nodes)

    rows: list[dict[str, object]] = []
    proof_sizes: list[int] = []
    auth_ms: list[float] = []
    honest_accepts = 0
    tamper_accepts = 0
    repeat_matches = 0

    for run_idx in range(args.num_runs):
        x = torch.randn(args.batch_size, args.input_dim, generator=generator)
        session_now = 1_700_000_000.0 + run_idx
        session = create_session(
            args.route_id,
            args.model_version,
            x,
            now=session_now,
            nonce=run_idx.to_bytes(16, "big"),
        )

        plain_a = run_plain_inference(nodes, x)
        plain_b = run_plain_inference(nodes, x)
        repeat_match = encode_activation(plain_a, mode=args.quant_mode) == encode_activation(plain_b, mode=args.quant_mode)

        start_ns = time.perf_counter_ns()
        proof = run_authenticated_inference(nodes, x, session)
        auth_elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        verification = verify_proof(proof, registry, session, x, now=session_now)

        tampered = _tamper_output_bit(proof)
        tamper_verification = verify_proof(tampered, registry, session, x, now=session_now)

        proof_breakdown = proof_size_breakdown(proof)
        honest_accept = verification.accepted
        tamper_accept = tamper_verification.accepted
        output_is_binary = bool(torch.all((proof.output == 0) | (proof.output == 1)).item())

        honest_accepts += int(honest_accept)
        tamper_accepts += int(tamper_accept)
        repeat_matches += int(repeat_match)
        proof_sizes.append(proof_breakdown["total_bytes"])
        auth_ms.append(auth_elapsed_ms)
        rows.append(
            {
                "run_index": run_idx,
                "honest_accept": honest_accept,
                "honest_reason": verification.reason,
                "repeat_spike_encoding_match": repeat_match,
                "tamper_accept": tamper_accept,
                "tamper_reason": tamper_verification.reason,
                "output_is_binary": output_is_binary,
                "auth_ms": round(auth_elapsed_ms, 6),
                "proof_total_bytes": proof_breakdown["total_bytes"],
            }
        )

    summary = {
        "experiment": "m0_snn_method_c_smoke",
        "route_id": args.route_id,
        "model_version": args.model_version,
        "seed": args.seed,
        "num_runs": args.num_runs,
        "num_shards": args.num_shards,
        "timesteps": args.timesteps,
        "quant_mode": args.quant_mode,
        "honest_accept_rate": honest_accepts / args.num_runs,
        "repeat_spike_encoding_match_rate": repeat_matches / args.num_runs,
        "tamper_accept_rate": tamper_accepts / args.num_runs,
        "auth_ms_mean": statistics.mean(auth_ms),
        "auth_ms_std": statistics.pstdev(auth_ms) if len(auth_ms) > 1 else 0.0,
        "proof_bytes_mean": statistics.mean(proof_sizes),
        "proof_bytes_std": statistics.pstdev(proof_sizes) if len(proof_sizes) > 1 else 0.0,
        "runs": rows,
    }

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    _, latest = write_versioned_json(
        Path("results") / "m0_snn_method_c_smoke.json",
        summary,
        timestamp=timestamp,
    )

    print(f"honest_accept_rate={summary['honest_accept_rate']:.3f}")
    print(f"repeat_spike_encoding_match_rate={summary['repeat_spike_encoding_match_rate']:.3f}")
    print(f"tamper_accept_rate={summary['tamper_accept_rate']:.3f}")
    print(f"auth_ms_mean={summary['auth_ms_mean']:.6f}")
    print(f"proof_bytes_mean={summary['proof_bytes_mean']:.1f}")
    print(f"summary_json={latest.as_posix()}")


if __name__ == "__main__":
    main()
