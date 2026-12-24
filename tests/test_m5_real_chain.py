"""M5 real-chain transport checks."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from experiments.m5_real_chain import (
    _launch_localhost_workers,
    build_m5_route_id,
    build_real_rollup_rows,
    run_single_config,
)
from src.protocol.encoding import QuantizationConfig, encode_activation


def test_per_channel_encoding_deterministic() -> None:
    tensor = torch.randn(2, 3, 4, 4)
    config = QuantizationConfig(mode="int8", granularity="per_channel", channel_axis=1)
    assert encode_activation(tensor, mode=config) == encode_activation(tensor, mode=config)
    print("PASS: test_per_channel_encoding_deterministic")


def test_local_real_chain_mlp_accepts() -> None:
    route_id = build_m5_route_id("R022", "mlp", "int8_pc", 1)
    worker_specs, handles = _launch_localhost_workers(
        model_type="mlp",
        encoding="int8_pc",
        seed=42,
        route_id=route_id,
        channel_axis=1,
        device_arg="cpu",
    )
    try:
        summary, sample_rows = run_single_config(
            run_id="R022",
            model_type="mlp",
            encoding="int8_pc",
            seed=42,
            num_samples=2,
            warmup_runs=1,
            data_root="data/cifar10",
            worker_specs=worker_specs,
            channel_axis=1,
            notes="test",
        )
    finally:
        for handle in handles:
            handle.close()

    assert summary["accept_rate"] == 1.0
    assert summary["QMatch"] == 1.0
    assert summary["FRR"] == 0.0
    assert len(sample_rows) == 2
    assert float(summary["delta_B_end_to_end_bytes"]) >= float(summary["delta_B_protocol_bytes"])
    print("PASS: test_local_real_chain_mlp_accepts")


def test_build_real_rollup_rows_orders_runs_and_keeps_fp16_negative_note() -> None:
    summary_rows = [
        {
            "run_id": "R024",
            "model": "mlp",
            "encoding": "fp16",
            "num_samples": 32,
            "accept_rate": 1.0,
            "QMatch": 1.0,
            "FRR": 0.0,
            "delta_T_ms": 2.024253,
            "delta_B_protocol_bytes": 1064.0,
            "delta_B_end_to_end_bytes": 2736.06,
            "network_stack_overhead_bytes": 1672.06,
            "P_serialized_bytes": 1104.0,
            "worker_chain": "local-cpu -> 4090D -> davinci-mini-cpu",
            "notes": "fp16 comparison",
        },
        {
            "run_id": "R023",
            "model": "mlp",
            "encoding": "int8_per_channel",
            "num_samples": 32,
            "accept_rate": 1.0,
            "QMatch": 1.0,
            "FRR": 0.0,
            "delta_T_ms": 0.754544,
            "delta_B_protocol_bytes": 1064.0,
            "delta_B_end_to_end_bytes": 2772.53,
            "network_stack_overhead_bytes": 1708.53,
            "P_serialized_bytes": 1104.0,
            "worker_chain": "local-cpu -> 4090D -> davinci-mini-cpu",
            "notes": "int8 quantization",
        },
    ]

    rollup_rows = build_real_rollup_rows(summary_rows)

    assert [row["run_id"] for row in rollup_rows] == ["R023", "R024"]
    assert rollup_rows[0]["purpose"] == "int8_quantization"
    assert "no observed INT8 stability advantage" in str(rollup_rows[1]["status_note"])
    print("PASS: test_build_real_rollup_rows_orders_runs_and_keeps_fp16_negative_note")


if __name__ == "__main__":
    test_per_channel_encoding_deterministic()
    test_local_real_chain_mlp_accepts()
    test_build_real_rollup_rows_orders_runs_and_keeps_fp16_negative_note()
    print("\nAll M5 real-chain tests passed!")
