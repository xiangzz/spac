"""Checks for the Block 5 multi-seed aggregator."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import experiments.exp5_multiseed as exp5_multiseed


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_exp5_multiseed_aggregate_combines_smoke_and_air_rows() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        results_dir = root / "results"
        results_dir.mkdir(parents=True, exist_ok=True)

        original_results_dir = exp5_multiseed.RESULTS_DIR
        original_cwd = Path.cwd()
        exp5_multiseed.RESULTS_DIR = results_dir
        os.chdir(root)
        try:
            for seed, method_air in ((42, 0.0), (52, 0.1)):
                _write_json(
                    results_dir / f"test_exp5_seed{seed}_bundle.json",
                    {
                        "seed": seed,
                        "smoke_summary": {
                            "run_id": "R014",
                            "model": "MLP",
                            "route_id": "route_m3_mlp_3",
                            "accept_rate": 1.0,
                            "accepted_runs": 16,
                            "num_samples": 16,
                        },
                        "air_rows": [
                            {
                                "run_id": "R015",
                                "model": "mlp",
                                "N": 3,
                                "target_hop": 2,
                                "strength": 0.2,
                                "baseline_e_air": 1.0,
                                "method_c_air": method_air,
                                "injection_l2_mean": 0.4,
                                "output_shift_l2_mean": 0.02,
                                "alternate_gap_l2_mean": 0.03,
                                "num_samples": 64,
                            }
                        ],
                    },
                )

            smoke_summary_path, air_raw_path, air_summary_path, smoke_raw_path, bundle_path = exp5_multiseed.aggregate_seed_snapshots(
                seeds=[42, 52],
                artifact_prefix="test_exp5",
                summary_prefix="test_multiseed_exp5",
            )

            smoke_summary_rows = _read_csv(smoke_summary_path)
            air_raw_rows = _read_csv(air_raw_path)
            air_summary_rows = _read_csv(air_summary_path)
            smoke_raw_rows = _read_csv(smoke_raw_path)
            bundle = json.loads(bundle_path.read_text(encoding="utf-8"))

            assert len(smoke_raw_rows) == 2
            assert len(smoke_summary_rows) == 1
            assert smoke_summary_rows[0]["n_seeds"] == "2"
            assert smoke_summary_rows[0]["accept_rate_mean"] == "1.0"

            assert len(air_raw_rows) == 2
            assert len(air_summary_rows) == 1
            assert air_summary_rows[0]["n_seeds"] == "2"
            assert air_summary_rows[0]["baseline_e_air_mean"] == "1.0"
            assert air_summary_rows[0]["method_c_air_mean"] == "0.05"

            assert bundle["seeds"] == [42, 52]
            assert len(bundle["air_summary_rows"]) == 1
            print("PASS: test_exp5_multiseed_aggregate_combines_smoke_and_air_rows")
        finally:
            exp5_multiseed.RESULTS_DIR = original_results_dir
            os.chdir(original_cwd)


if __name__ == "__main__":
    test_exp5_multiseed_aggregate_combines_smoke_and_air_rows()
    print("\nAll M3 multiseed tests passed!")
