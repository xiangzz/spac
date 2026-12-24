"""Checks for the M5 real-chain multiseed aggregator."""

from __future__ import annotations

import csv
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import experiments.m5_multiseed as m5_multiseed


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_m5_multiseed_aggregate_rollups() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        results_dir = root / "results"
        results_dir.mkdir(parents=True, exist_ok=True)

        original_results_dir = m5_multiseed.RESULTS_DIR
        original_cwd = Path.cwd()
        m5_multiseed.RESULTS_DIR = results_dir
        os.chdir(root)
        try:
            _write_csv(
                results_dir / "m5_4070_seed42_real_chain_rollup.csv",
                [
                    {
                        "run_id": "R023",
                        "purpose": "int8_quantization",
                        "model": "mlp",
                        "encoding": "int8_per_channel",
                        "num_samples": 32,
                        "accept_rate": 1.0,
                        "QMatch": 1.0,
                        "FRR": 0.0,
                        "delta_T_ms": 1.0,
                        "delta_B_protocol_bytes": 1062.0,
                        "delta_B_end_to_end_bytes": 2770.0,
                        "network_stack_overhead_bytes": 1708.0,
                        "P_serialized_bytes": 1102.0,
                        "worker_chain": "4070TiS -> 4090D -> davinci-mini-cpu",
                        "status_note": "stable INT8/per-channel path on the current real cross-host chain",
                        "source_notes": "seed 42",
                    }
                ],
            )
            _write_csv(
                results_dir / "m5_4070_seed52_real_chain_rollup.csv",
                [
                    {
                        "run_id": "R023",
                        "purpose": "int8_quantization",
                        "model": "mlp",
                        "encoding": "int8_per_channel",
                        "num_samples": 32,
                        "accept_rate": 1.0,
                        "QMatch": 1.0,
                        "FRR": 0.0,
                        "delta_T_ms": 3.0,
                        "delta_B_protocol_bytes": 1064.0,
                        "delta_B_end_to_end_bytes": 2772.0,
                        "network_stack_overhead_bytes": 1708.0,
                        "P_serialized_bytes": 1104.0,
                        "worker_chain": "4070TiS -> 4090D -> davinci-mini-cpu",
                        "status_note": "stable INT8/per-channel path on the current real cross-host chain",
                        "source_notes": "seed 52",
                    }
                ],
            )

            raw_path, summary_path, bundle_path = m5_multiseed.aggregate_seed_rollups(
                seeds=[42, 52],
                artifact_prefix="m5_4070",
                summary_prefix="m5_4070_multiseed",
            )

            raw_rows = _read_csv(raw_path)
            summary_rows = _read_csv(summary_path)

            assert len(raw_rows) == 2
            assert len(summary_rows) == 1
            row = summary_rows[0]
            assert row["n_seeds"] == "2"
            assert row["QMatch_mean"] == "1.0"
            assert row["FRR_mean"] == "0.0"
            assert row["delta_T_ms_mean"] == "2.0"
            assert bundle_path.exists()
            print("PASS: test_m5_multiseed_aggregate_rollups")
        finally:
            m5_multiseed.RESULTS_DIR = original_results_dir
            os.chdir(original_cwd)


if __name__ == "__main__":
    test_m5_multiseed_aggregate_rollups()
    print("\nAll M5 multiseed tests passed!")
