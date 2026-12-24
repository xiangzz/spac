"""Sanity checks for the M3 CRA baseline and activation-injection path."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from src.attacks.activation_injection import run_activation_injection_attack
from src.baselines.baseline_e import build_cra_registry, create_cra_node_chain, run_cra_inference, verify_cra_proof
from src.config import RESNET_INPUT_CHANNELS, RESNET_NUM_CLASSES, generate_key
from src.models.mlp import create_mlp_shards
from src.models.resnet import create_resnet_shards
from src.protocol.chain import verify_proof
from src.protocol.node import build_registry, create_node_chain
from src.protocol.session import create_session


def test_baseline_e_honest_execution_accepts() -> None:
    shards = create_mlp_shards(64, 128, 10, 6, 3, seed=42)
    keys = [generate_key(seed=i) for i in range(3)]
    nodes = create_cra_node_chain(shards, keys, "route_m3_cra_test")
    registry = build_cra_registry(nodes)
    x_input = torch.randn(1, 64)
    session = create_session("route_m3_cra_test", "m3-mlp-v1", x_input)
    proof = run_cra_inference(nodes, x_input, session)
    verdict = verify_cra_proof(proof, registry, session)
    assert verdict.accepted, verdict.reason
    print("PASS: test_baseline_e_honest_execution_accepts")


def test_activation_injection_rejected_by_method_c_but_accepted_by_baseline_e() -> None:
    shards = create_mlp_shards(64, 128, 10, 6, 3, seed=42)
    keys = [generate_key(seed=i) for i in range(3)]
    route_id = "route_m3_attack_test"
    method_nodes = create_node_chain(shards, keys, route_id, quantization="int8")
    baseline_nodes = create_cra_node_chain(shards, keys, route_id)
    method_registry = build_registry(method_nodes)
    baseline_registry = build_cra_registry(baseline_nodes)

    x_input = torch.randn(1, 64)
    alternate_input = torch.randn(1, 64)
    session = create_session(route_id, "m3-mlp-v1", x_input)
    attack = run_activation_injection_attack(
        method_nodes,
        baseline_nodes,
        x_input,
        alternate_input,
        session,
        target_hop=2,
        strength=0.2,
    )

    method_verdict = verify_proof(attack.method_bundle, method_registry, session, x_input)
    baseline_verdict = verify_cra_proof(attack.baseline_bundle, baseline_registry, session)
    assert not method_verdict.accepted and "activation chain mismatch" in method_verdict.reason
    assert baseline_verdict.accepted, baseline_verdict.reason
    assert attack.output_shift_l2 > 0.0
    print("PASS: test_activation_injection_rejected_by_method_c_but_accepted_by_baseline_e")


def test_resnet_activation_injection_path_runs() -> None:
    shards = create_resnet_shards(RESNET_NUM_CLASSES, RESNET_INPUT_CHANNELS, 5, seed=42)
    keys = [generate_key(seed=i) for i in range(5)]
    route_id = "route_m3_resnet_test"
    method_nodes = create_node_chain(shards, keys, route_id, quantization="int8")
    baseline_nodes = create_cra_node_chain(shards, keys, route_id)
    method_registry = build_registry(method_nodes)
    baseline_registry = build_cra_registry(baseline_nodes)

    x_input = torch.randn(1, 3, 32, 32)
    alternate_input = torch.randn(1, 3, 32, 32)
    session = create_session(route_id, "m3-resnet-v1", x_input)
    attack = run_activation_injection_attack(
        method_nodes,
        baseline_nodes,
        x_input,
        alternate_input,
        session,
        target_hop=3,
        strength=0.1,
    )

    method_verdict = verify_proof(attack.method_bundle, method_registry, session, x_input)
    baseline_verdict = verify_cra_proof(attack.baseline_bundle, baseline_registry, session)
    assert not method_verdict.accepted
    assert baseline_verdict.accepted
    print("PASS: test_resnet_activation_injection_path_runs")


if __name__ == "__main__":
    test_baseline_e_honest_execution_accepts()
    test_activation_injection_rejected_by_method_c_but_accepted_by_baseline_e()
    test_resnet_activation_injection_path_runs()
    print("\nAll M3 tests passed!")
