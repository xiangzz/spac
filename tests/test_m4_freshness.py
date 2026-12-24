"""Sanity checks for the M4 freshness ablation."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from src.attacks.replay import nonce_from_int, prepare_cross_session_replay
from src.baselines.no_freshness import verify_proof_wo_freshness
from src.config import generate_key
from src.models.mlp import create_mlp_shards
from src.protocol.chain import run_authenticated_inference, verify_proof
from src.protocol.node import build_registry, create_node_chain
from src.protocol.session import create_session


def _build_fixture():
    shards = create_mlp_shards(64, 128, 10, 6, 3, seed=42)
    keys = [generate_key(seed=i) for i in range(3)]
    route_id = "route_m4_freshness_test"
    nodes = create_node_chain(shards, keys, route_id, quantization="int8")
    registry = build_registry(nodes)
    return nodes, registry, route_id


def test_no_freshness_accepts_honest_execution() -> None:
    nodes, registry, route_id = _build_fixture()
    x_input = torch.randn(1, 64)
    session = create_session(route_id, "m4-mlp-v1", x_input)
    proof = run_authenticated_inference(nodes, x_input, session)
    verdict = verify_proof_wo_freshness(proof, registry, session, x_input)
    assert verdict.accepted, verdict.reason
    print("PASS: test_no_freshness_accepts_honest_execution")


def test_no_freshness_accepts_cross_session_replay() -> None:
    nodes, registry, route_id = _build_fixture()
    x_input = torch.randn(1, 64)
    attack = prepare_cross_session_replay(
        nodes,
        x_input,
        route_id,
        "m4-mlp-v1",
        issued_at=1234.0,
        original_nonce=nonce_from_int(1),
        replay_nonce=nonce_from_int(2),
    )
    verify_now = 1235.0
    honest_verdict = verify_proof(attack.bundle, registry, attack.original_session, x_input, now=verify_now)
    method_verdict = verify_proof(attack.bundle, registry, attack.replay_session, x_input, now=verify_now)
    ablation_verdict = verify_proof_wo_freshness(
        attack.bundle,
        registry,
        attack.replay_session,
        x_input,
        now=verify_now,
    )
    assert attack.original_session.sid != attack.replay_session.sid
    assert honest_verdict.accepted, honest_verdict.reason
    assert not method_verdict.accepted and "sid mismatch" in method_verdict.reason
    assert ablation_verdict.accepted, ablation_verdict.reason
    print("PASS: test_no_freshness_accepts_cross_session_replay")


def test_no_freshness_preserves_input_binding() -> None:
    nodes, registry, route_id = _build_fixture()
    x_input = torch.randn(1, 64)
    attack = prepare_cross_session_replay(
        nodes,
        x_input,
        route_id,
        "m4-mlp-v1",
        issued_at=1234.0,
        original_nonce=nonce_from_int(11),
        replay_nonce=nonce_from_int(12),
    )
    wrong_input = torch.randn(1, 64)
    verdict = verify_proof_wo_freshness(
        attack.bundle,
        registry,
        attack.replay_session,
        wrong_input,
        now=1235.0,
    )
    assert not verdict.accepted and "input hash mismatch" in verdict.reason
    print("PASS: test_no_freshness_preserves_input_binding")


if __name__ == "__main__":
    test_no_freshness_accepts_honest_execution()
    test_no_freshness_accepts_cross_session_replay()
    test_no_freshness_preserves_input_binding()
    print("\nAll M4 freshness-ablation tests passed!")
