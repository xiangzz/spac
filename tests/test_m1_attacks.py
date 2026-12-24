"""Sanity checks for the rebuilt M1 attack paths."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from src.attacks.proxy_model import run_proxy_attack_suite
from src.attacks.topology import attack_inject_params, create_unauthorized_shard_like
from src.baselines.baseline_a import verify_baseline_a
from src.config import generate_key
from src.models.mlp import create_mlp_shards
from src.protocol.chain import run_plain_inference, verify_proof
from src.protocol.node import build_registry, create_node_chain
from src.protocol.session import create_session


def build_fixture():
    shards = create_mlp_shards(64, 128, 10, 6, 3, seed=42)
    keys = [generate_key(seed=i) for i in range(3)]
    nodes = create_node_chain(shards, keys, "route_m1_test", quantization="int8")
    registry = build_registry(nodes)
    x = torch.randn(1, 64)
    session = create_session("route_m1_test", "m1-v1", x)
    return shards, keys, nodes, registry, x, session


def test_single_machine_full_model_defeats_baseline_but_not_method_c() -> None:
    shards, keys, nodes, registry, x, session = build_fixture()
    honest_output = run_plain_inference(nodes, x)
    attack_cases = run_proxy_attack_suite(
        x,
        session,
        nodes,
        lambda *, num_shards, seed: create_mlp_shards(64, 128, 10, 6, num_shards, seed=seed),
        len(nodes),
        keys,
        quantization="int8",
    )
    full_model_case = next(case for case in attack_cases if case.name == "single_machine_full_model")
    assert verify_baseline_a(full_model_case.output, honest_output, delta=1e-3)
    verdict = verify_proof(full_model_case.forged_bundle, registry, session, x)
    assert not verdict.accepted
    print("PASS: test_single_machine_full_model_defeats_baseline_but_not_method_c")


def test_inject_params_attack_is_rejected() -> None:
    _, _, nodes, registry, x, session = build_fixture()
    fake_shard = create_unauthorized_shard_like(nodes[1].model_shard)
    result = attack_inject_params(nodes, x, session, inject_index=2, fake_shard=fake_shard)
    assert result.executable and result.bundle is not None
    verdict = verify_proof(result.bundle, registry, session, x)
    assert not verdict.accepted
    print("PASS: test_inject_params_attack_is_rejected")


if __name__ == "__main__":
    test_single_machine_full_model_defeats_baseline_but_not_method_c()
    test_inject_params_attack_is_rejected()
    print("\nAll M1 attack tests passed!")
