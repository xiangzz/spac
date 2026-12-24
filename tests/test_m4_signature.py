"""Sanity checks for the M4 signature-mode ablation."""

from __future__ import annotations

import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from src.baselines.signature_mode import (
    build_signature_registry,
    create_signature_node_chain,
    run_signature_authenticated_inference,
    verify_signature_proof,
)
from src.config import generate_key
from src.models.mlp import create_mlp_shards
from src.protocol.chain import run_authenticated_inference, run_plain_inference, verify_proof
from src.protocol.node import build_registry, create_node_chain
from src.protocol.session import create_session


def _build_fixture():
    shards = create_mlp_shards(64, 128, 10, 6, 3, seed=42)
    route_id = "route_m4_signature_test"
    hmac_nodes = create_node_chain(
        [copy.deepcopy(shard) for shard in shards],
        [generate_key(seed=i) for i in range(3)],
        route_id,
        quantization="int8",
    )
    signature_nodes = create_signature_node_chain(
        [copy.deepcopy(shard) for shard in shards],
        [42, 43, 44],
        route_id,
        quantization="int8",
    )
    return hmac_nodes, signature_nodes, build_registry(hmac_nodes), build_signature_registry(signature_nodes), route_id


def test_signature_mode_accepts_honest_execution() -> None:
    _, signature_nodes, _, signature_registry, route_id = _build_fixture()
    x_input = torch.randn(1, 64)
    session = create_session(route_id, "m4-signature-v1", x_input)
    proof = run_signature_authenticated_inference(signature_nodes, x_input, session)
    verdict = verify_signature_proof(proof, signature_registry, session, x_input)
    assert verdict.accepted, verdict.reason
    print("PASS: test_signature_mode_accepts_honest_execution")


def test_signature_mode_matches_plain_and_hmac_outputs() -> None:
    hmac_nodes, signature_nodes, hmac_registry, signature_registry, route_id = _build_fixture()
    x_input = torch.randn(1, 64)
    session = create_session(route_id, "m4-signature-v1", x_input)
    plain_output = run_plain_inference(hmac_nodes, x_input)
    hmac_proof = run_authenticated_inference(hmac_nodes, x_input, session)
    signature_proof = run_signature_authenticated_inference(signature_nodes, x_input, session)
    assert verify_proof(hmac_proof, hmac_registry, session, x_input).accepted
    assert verify_signature_proof(signature_proof, signature_registry, session, x_input).accepted
    assert torch.allclose(hmac_proof.output, plain_output)
    assert torch.allclose(signature_proof.output, plain_output)
    print("PASS: test_signature_mode_matches_plain_and_hmac_outputs")


if __name__ == "__main__":
    test_signature_mode_accepts_honest_execution()
    test_signature_mode_matches_plain_and_hmac_outputs()
    print("\nAll M4 signature tests passed!")
