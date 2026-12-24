"""Protocol checks for the rebuilt M0 Method C pipeline."""

from __future__ import annotations

from dataclasses import replace
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from src.config import generate_key
from src.models.mlp import create_mlp_shards
from src.protocol.chain import proof_size_breakdown, run_authenticated_inference, run_plain_inference, verify_proof
from src.protocol.node import create_node_chain, build_registry
from src.protocol.session import create_session


def build_fixture():
    shards = create_mlp_shards(64, 128, 10, 6, 3, seed=42)
    keys = [generate_key(seed=i) for i in range(3)]
    nodes = create_node_chain(shards, keys, route_id="route_m0", quantization="int8")
    registry = build_registry(nodes)
    x = torch.randn(1, 64)
    session = create_session("route_m0", "m0-v1", x)
    proof = run_authenticated_inference(nodes, x, session)
    return nodes, registry, x, session, proof


def test_honest_execution_accept() -> None:
    nodes, registry, x, session, proof = build_fixture()
    plain_output = run_plain_inference(nodes, x)
    result = verify_proof(proof, registry, session, x)
    assert result.accepted, result.reason
    assert torch.allclose(proof.output, plain_output), "Authenticated output must match plain inference"
    print("PASS: test_honest_execution_accept")


def test_tampered_output_reject() -> None:
    _, registry, x, session, proof = build_fixture()
    tampered = replace(proof, output=proof.output + 1.0)
    result = verify_proof(tampered, registry, session, x)
    assert not result.accepted and "output" in result.reason
    print("PASS: test_tampered_output_reject")


def test_tampered_activation_chain_reject() -> None:
    _, registry, x, session, proof = build_fixture()
    tampered_items = list(proof.proof_items)
    tampered_items[1] = replace(tampered_items[1], u="0" * 64)
    tampered = replace(proof, proof_items=tuple(tampered_items))
    result = verify_proof(tampered, registry, session, x)
    assert not result.accepted and "activation chain mismatch" in result.reason
    print("PASS: test_tampered_activation_chain_reject")


def test_expired_session_reject() -> None:
    _, registry, x, _, proof = build_fixture()
    expired_session = create_session("route_m0", "m0-v1", x, lifetime=-1.0)
    expired_proof = run_authenticated_inference(create_node_chain(
        create_mlp_shards(64, 128, 10, 6, 3, seed=42),
        [generate_key(seed=i) for i in range(3)],
        route_id="route_m0",
        quantization="int8",
    ), x, expired_session)
    result = verify_proof(expired_proof, registry, expired_session, x)
    assert not result.accepted and result.reason == "session expired"
    print("PASS: test_expired_session_reject")


def test_proof_size_breakdown_positive() -> None:
    _, _, _, _, proof = build_fixture()
    breakdown = proof_size_breakdown(proof)
    assert breakdown["total_bytes"] > 0
    assert breakdown["proof_items_bytes"] > 0
    print("PASS: test_proof_size_breakdown_positive")


if __name__ == "__main__":
    test_honest_execution_accept()
    test_tampered_output_reject()
    test_tampered_activation_chain_reject()
    test_expired_session_reject()
    test_proof_size_breakdown_positive()
    print("\nAll protocol tests passed!")
