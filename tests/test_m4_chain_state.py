"""Sanity checks for the M4 chain-state ablation."""

from __future__ import annotations

from dataclasses import replace
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn

from src.attacks.order_splicing import forge_logical_order_transcript, skip_then_backfill_order, swap_execution_order
from src.baselines.no_chain_state import run_inference_wo_chain_state, verify_proof_wo_chain_state
from src.config import generate_key
from src.protocol.chain import run_authenticated_inference, verify_proof
from src.protocol.node import build_registry, create_node_chain
from src.protocol.session import create_session


def _build_fixture(depth: int = 3):
    shards = [nn.Identity() for _ in range(depth)]
    keys = [generate_key(seed=i) for i in range(depth)]
    route_id = "route_m4_chain_state_test"
    nodes = create_node_chain(shards, keys, route_id, quantization="int8")
    registry = build_registry(nodes)
    return nodes, registry, route_id


def test_no_chain_state_accepts_honest_execution() -> None:
    nodes, registry, route_id = _build_fixture()
    x_input = torch.randn(1, 64)
    session = create_session(route_id, "m4-chain-v1", x_input)
    proof = run_inference_wo_chain_state(nodes, x_input, session)
    verdict = verify_proof_wo_chain_state(proof, registry, session, x_input)
    assert verdict.accepted, verdict.reason
    print("PASS: test_no_chain_state_accepts_honest_execution")


def test_no_chain_state_accepts_swap_splicing_attack() -> None:
    nodes, registry, route_id = _build_fixture()
    x_input = torch.randn(1, 64)
    session = create_session(route_id, "m4-chain-v1", x_input)

    method_bundle = forge_logical_order_transcript(
        run_authenticated_inference(swap_execution_order(nodes, 2, 3), x_input, session)
    )
    no_chain_bundle = forge_logical_order_transcript(
        run_inference_wo_chain_state(swap_execution_order(nodes, 2, 3), x_input, session)
    )

    method_verdict = verify_proof(method_bundle, registry, session, x_input)
    ablation_verdict = verify_proof_wo_chain_state(no_chain_bundle, registry, session, x_input)
    assert not method_verdict.accepted and "mismatch" in method_verdict.reason
    assert ablation_verdict.accepted, ablation_verdict.reason
    print("PASS: test_no_chain_state_accepts_swap_splicing_attack")


def test_no_chain_state_accepts_skip_backfill_attack() -> None:
    nodes, registry, route_id = _build_fixture(depth=5)
    x_input = torch.randn(1, 64)
    session = create_session(route_id, "m4-chain-v1", x_input)

    physical_order = skip_then_backfill_order(nodes, skip_index=2)
    method_bundle = forge_logical_order_transcript(run_authenticated_inference(physical_order, x_input, session))
    no_chain_bundle = forge_logical_order_transcript(run_inference_wo_chain_state(physical_order, x_input, session))

    method_verdict = verify_proof(method_bundle, registry, session, x_input)
    ablation_verdict = verify_proof_wo_chain_state(no_chain_bundle, registry, session, x_input)
    assert not method_verdict.accepted and "mismatch" in method_verdict.reason
    assert ablation_verdict.accepted, ablation_verdict.reason
    print("PASS: test_no_chain_state_accepts_skip_backfill_attack")


if __name__ == "__main__":
    test_no_chain_state_accepts_honest_execution()
    test_no_chain_state_accepts_swap_splicing_attack()
    test_no_chain_state_accepts_skip_backfill_attack()
    print("\nAll M4 chain-state tests passed!")
