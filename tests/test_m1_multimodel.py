"""Cross-model sanity checks for the M1 attack paths."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from src.attacks.proxy_model import run_proxy_attack_suite
from src.attacks.topology import attack_inject_params, attack_skip_node, create_unauthorized_shard_like
from src.baselines.baseline_a import verify_baseline_a
from src.config import (
    RESNET_INPUT_CHANNELS,
    RESNET_NUM_CLASSES,
    TRANSFORMER_DIM,
    TRANSFORMER_HEADS,
    TRANSFORMER_LAYERS,
    TRANSFORMER_NUM_CLASSES,
    TRANSFORMER_SEQ_LEN,
    VIT_DIM,
    VIT_HEADS,
    VIT_IMAGE_SIZE,
    VIT_LAYERS,
    VIT_MLP_DIM,
    VIT_NUM_CLASSES,
    VIT_PATCH_SIZE,
    generate_key,
)
from src.models.resnet import create_resnet_shards
from src.models.transformer import create_transformer_shards
from src.models.vit import create_vit_shards
from src.protocol.chain import run_plain_inference, verify_proof
from src.protocol.node import build_registry, create_node_chain
from src.protocol.session import create_session


def _build_case(model_name: str):
    if model_name == "resnet":
        shards = create_resnet_shards(RESNET_NUM_CLASSES, RESNET_INPUT_CHANNELS, 3, seed=42)
        x_input = torch.randn(1, 3, 32, 32)
        create_shards_fn = lambda *, num_shards, seed: create_resnet_shards(
            RESNET_NUM_CLASSES,
            RESNET_INPUT_CHANNELS,
            num_shards,
            seed=seed,
        )
    elif model_name == "transformer":
        shards = create_transformer_shards(
            TRANSFORMER_DIM,
            TRANSFORMER_HEADS,
            TRANSFORMER_LAYERS,
            TRANSFORMER_SEQ_LEN,
            TRANSFORMER_NUM_CLASSES,
            3,
            seed=42,
        )
        x_input = torch.randn(1, TRANSFORMER_SEQ_LEN, TRANSFORMER_DIM)
        create_shards_fn = lambda *, num_shards, seed: create_transformer_shards(
            TRANSFORMER_DIM,
            TRANSFORMER_HEADS,
            TRANSFORMER_LAYERS,
            TRANSFORMER_SEQ_LEN,
            TRANSFORMER_NUM_CLASSES,
            num_shards,
            seed=seed,
        )
    elif model_name == "vit":
        shards = create_vit_shards(
            VIT_IMAGE_SIZE,
            VIT_PATCH_SIZE,
            RESNET_INPUT_CHANNELS,
            VIT_DIM,
            VIT_HEADS,
            VIT_LAYERS,
            VIT_MLP_DIM,
            VIT_NUM_CLASSES,
            3,
            seed=42,
        )
        x_input = torch.randn(1, RESNET_INPUT_CHANNELS, VIT_IMAGE_SIZE, VIT_IMAGE_SIZE)
        create_shards_fn = lambda *, num_shards, seed: create_vit_shards(
            VIT_IMAGE_SIZE,
            VIT_PATCH_SIZE,
            RESNET_INPUT_CHANNELS,
            VIT_DIM,
            VIT_HEADS,
            VIT_LAYERS,
            VIT_MLP_DIM,
            VIT_NUM_CLASSES,
            num_shards,
            seed=seed,
        )
    else:
        raise ValueError(model_name)

    keys = [generate_key(seed=i) for i in range(3)]
    nodes = create_node_chain(shards, keys, f"route_m1_{model_name}_test", quantization="int8")
    registry = build_registry(nodes)
    session = create_session(f"route_m1_{model_name}_test", f"m1-{model_name}-v1", x_input)
    return create_shards_fn, keys, nodes, registry, x_input, session


def test_multimodel_single_machine_attack_rejected() -> None:
    for model_name in ("resnet", "transformer", "vit"):
        create_shards_fn, keys, nodes, registry, x_input, session = _build_case(model_name)
        honest_output = run_plain_inference(nodes, x_input)
        attack_cases = run_proxy_attack_suite(
            x_input,
            session,
            nodes,
            create_shards_fn,
            len(nodes),
            keys,
            quantization="int8",
        )
        full_model_case = next(case for case in attack_cases if case.name == "single_machine_full_model")
        assert verify_baseline_a(full_model_case.output, honest_output, delta=1e-3)
        verdict = verify_proof(full_model_case.forged_bundle, registry, session, x_input)
        assert not verdict.accepted, model_name
    print("PASS: test_multimodel_single_machine_attack_rejected")


def test_multimodel_inject_params_rejected() -> None:
    for model_name in ("resnet", "transformer", "vit"):
        _, _, nodes, registry, x_input, session = _build_case(model_name)
        fake_shard = create_unauthorized_shard_like(nodes[1].model_shard)
        result = attack_inject_params(nodes, x_input, session, inject_index=2, fake_shard=fake_shard)
        assert result.executable and result.bundle is not None, model_name
        verdict = verify_proof(result.bundle, registry, session, x_input)
        assert not verdict.accepted, model_name
    print("PASS: test_multimodel_inject_params_rejected")


def test_transformer_supports_n10_split() -> None:
    shards = create_transformer_shards(
        TRANSFORMER_DIM,
        TRANSFORMER_HEADS,
        TRANSFORMER_LAYERS,
        TRANSFORMER_SEQ_LEN,
        TRANSFORMER_NUM_CLASSES,
        10,
        seed=42,
    )
    assert len(shards) == 10
    x_input = torch.randn(1, TRANSFORMER_SEQ_LEN, TRANSFORMER_DIM)
    activation = x_input
    with torch.no_grad():
        for shard in shards:
            activation = shard(activation)
    assert activation.shape == (1, TRANSFORMER_NUM_CLASSES)
    print("PASS: test_transformer_supports_n10_split")


def test_resnet_skip_attack_has_fallback_transcript() -> None:
    _, _, nodes, registry, x_input, session = _build_case("resnet")
    result = attack_skip_node(nodes, x_input, session, skip_index=2)
    assert result.executable and result.bundle is not None
    verdict = verify_proof(result.bundle, registry, session, x_input)
    assert not verdict.accepted
    print("PASS: test_resnet_skip_attack_has_fallback_transcript")


if __name__ == "__main__":
    test_multimodel_single_machine_attack_rejected()
    test_multimodel_inject_params_rejected()
    test_transformer_supports_n10_split()
    test_resnet_skip_attack_has_fallback_transcript()
    print("\nAll multimodel M1 tests passed!")
