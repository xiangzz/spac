"""Sanity checks for the M4 measurement-binding ablation."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from src.attacks.topology import attack_inject_params, create_unauthorized_shard_like
from src.baselines.no_measurement import verify_proof_wo_measurement
from src.config import generate_key
from src.models.mlp import create_mlp_shards
from src.protocol.chain import run_authenticated_inference, verify_proof
from src.protocol.node import build_registry, create_node_chain
from src.protocol.session import create_session


def _build_fixture():
    shards = create_mlp_shards(64, 128, 10, 6, 3, seed=42)
    keys = [generate_key(seed=i) for i in range(3)]
    nodes = create_node_chain(shards, keys, "route_m4_measurement_test", quantization="int8")
    registry = build_registry(nodes)
    return nodes, registry


def test_no_measurement_accepts_honest_execution() -> None:
    nodes, registry = _build_fixture()
    x_input = torch.randn(1, 64)
    session = create_session("route_m4_measurement_test", "m4-mlp-v1", x_input)
    proof = run_authenticated_inference(nodes, x_input, session)
    verdict = verify_proof_wo_measurement(proof, registry, session, x_input)
    assert verdict.accepted, verdict.reason
    print("PASS: test_no_measurement_accepts_honest_execution")


def test_no_measurement_accepts_inject_params_attack() -> None:
    nodes, registry = _build_fixture()
    x_input = torch.randn(1, 64)
    session = create_session("route_m4_measurement_test", "m4-mlp-v1", x_input)
    fake_shard = create_unauthorized_shard_like(nodes[1].model_shard)
    attack = attack_inject_params(nodes, x_input, session, inject_index=2, fake_shard=fake_shard)
    assert attack.executable and attack.bundle is not None
    ablation_verdict = verify_proof_wo_measurement(attack.bundle, registry, session, x_input)
    method_verdict = verify_proof(attack.bundle, registry, session, x_input)
    assert ablation_verdict.accepted, ablation_verdict.reason
    assert not method_verdict.accepted and "measurement mismatch" in method_verdict.reason
    print("PASS: test_no_measurement_accepts_inject_params_attack")


if __name__ == "__main__":
    test_no_measurement_accepts_honest_execution()
    test_no_measurement_accepts_inject_params_attack()
    print("\nAll M4 measurement-ablation tests passed!")
