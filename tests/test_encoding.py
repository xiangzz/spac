"""Encoding determinism checks for the rebuilt Method C foundation."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from src.protocol.encoding import (
    QuantizationConfig,
    encode_activation,
    encode_input,
    encode_params,
    hash_encode_activation,
    hash_encode_input,
    hash_encode_params,
)


def test_activation_int8_deterministic() -> None:
    tensor = torch.randn(4, 8)
    config = QuantizationConfig(mode="int8")
    assert encode_activation(tensor, mode=config) == encode_activation(tensor, mode=config)
    print("PASS: test_activation_int8_deterministic")


def test_activation_fp16_deterministic() -> None:
    tensor = torch.randn(4, 8)
    assert encode_activation(tensor, mode="fp16") == encode_activation(tensor, mode="fp16")
    print("PASS: test_activation_fp16_deterministic")


def test_activation_mixed_deterministic() -> None:
    tensor_2d = torch.randn(4, 8)
    tensor_4d = torch.randn(1, 3, 8, 8)
    assert encode_activation(tensor_2d, mode="mixed") == encode_activation(tensor_2d, mode="mixed")
    assert encode_activation(tensor_4d, mode="mixed") == encode_activation(tensor_4d, mode="mixed")
    print("PASS: test_activation_mixed_deterministic")


def test_input_encoding_deterministic() -> None:
    tensor = torch.randn(4, 8)
    assert encode_input(tensor) == encode_input(tensor)
    assert hash_encode_input(tensor) == hash_encode_input(tensor)
    print("PASS: test_input_encoding_deterministic")


def test_params_encoding_deterministic() -> None:
    linear = torch.nn.Linear(4, 8)
    assert encode_params(linear) == encode_params(linear)
    assert hash_encode_params(linear) == hash_encode_params(linear)
    print("PASS: test_params_encoding_deterministic")


def test_different_tensors_different_hash() -> None:
    t1 = torch.randn(4, 8)
    t2 = torch.randn(4, 8)
    assert hash_encode_activation(t1, mode="int8") != hash_encode_activation(t2, mode="int8")
    print("PASS: test_different_tensors_different_hash")


if __name__ == "__main__":
    test_activation_int8_deterministic()
    test_activation_fp16_deterministic()
    test_activation_mixed_deterministic()
    test_input_encoding_deterministic()
    test_params_encoding_deterministic()
    test_different_tensors_different_hash()
    print("\nAll encoding tests passed!")
