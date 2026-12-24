"""Checks for the M5 component-latency microbenchmark outputs."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import experiments.m5_component_latency as m5_component_latency


def test_m5_component_latency_benchmark_shapes_and_metrics() -> None:
    rows = m5_component_latency._benchmark_config(
        run_id="R023",
        model_type="mlp",
        encoding="int8_pc",
        num_samples=4,
        notes="test",
        seed=42,
        channel_axis=1,
        data_root="data/cifar10",
        warmup_iters=2,
        benchmark_iters=5,
    )
    assert len(rows) == 3
    for row in rows:
        assert row["protocol_total_median_ms"] >= 0.0
        assert row["hmac_median_ms"] >= 0.0
        assert str(row["activation_shape_in"]).startswith("[")
    print("PASS: test_m5_component_latency_benchmark_shapes_and_metrics")


if __name__ == "__main__":
    test_m5_component_latency_benchmark_shapes_and_metrics()
    print("\nAll M5 component-latency tests passed!")
