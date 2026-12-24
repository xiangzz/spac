"""Checks for the Block 6 multi-seed aggregator."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import experiments.exp6_multiseed as exp6_multiseed


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_exp6_multiseed_aggregate_handles_missing_baseline_columns() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        results_dir = root / "results"
        results_dir.mkdir(parents=True, exist_ok=True)

        original_results_dir = exp6_multiseed.RESULTS_DIR
        original_cwd = Path.cwd()
        exp6_multiseed.RESULTS_DIR = results_dir
        os.chdir(root)
        try:
            for seed, ratio in ((42, 1.60), (52, 1.80)):
                _write_json(
                    results_dir / f"test_exp6_seed{seed}_bundle.json",
                    {
                        "seed": seed,
                        "rows": [
                            {
                                "run_id": "R017",
                                "variant": "w/o mu_i",
                                "model": "mlp",
                                "N": 3,
                                "condition": "inject_params",
                                "metric": "FAR",
                                "baseline_e_value": None,
                                "method_c_value": 0.0,
                                "ablation_value": 1.0,
                                "extra_key": "",
                                "extra_value": None,
                                "num_samples": 64.0,
                            },
                            {
                                "run_id": "R021",
                                "variant": "HMAC -> Signature",
                                "model": "mlp",
                                "N": 3,
                                "condition": "honest_inference",
                                "metric": "signature_over_hmac_ratio",
                                "baseline_e_value": None,
                                "method_c_value": 0.5,
                                "ablation_value": 1.0,
                                "extra_key": "signature_over_hmac_ratio",
                                "extra_value": ratio,
                                "num_samples": 64.0,
                            },
                        ],
                    },
                )

            raw_path, summary_path, bundle_path = exp6_multiseed.aggregate_seed_snapshots(
                seeds=[42, 52],
                artifact_prefix="test_exp6",
                summary_prefix="test_multiseed_exp6",
            )

            raw_rows = _read_csv(raw_path)
            summary_rows = _read_csv(summary_path)
            bundle = json.loads(bundle_path.read_text(encoding="utf-8"))

            assert len(raw_rows) == 4
            r017 = next(row for row in summary_rows if row["run_id"] == "R017")
            r021 = next(row for row in summary_rows if row["run_id"] == "R021")

            assert r017["n_seeds"] == "2"
            assert r017["baseline_e_value_mean"] == ""
            assert r017["method_c_value_mean"] == "0.0"
            assert r017["ablation_value_mean"] == "1.0"

            assert r021["n_seeds"] == "2"
            assert r021["extra_key"] == "signature_over_hmac_ratio"
            assert r021["extra_value_mean"] == "1.7"
            assert bundle["seeds"] == [42, 52]
            print("PASS: test_exp6_multiseed_aggregate_handles_missing_baseline_columns")
        finally:
            exp6_multiseed.RESULTS_DIR = original_results_dir
            os.chdir(original_cwd)


if __name__ == "__main__":
    test_exp6_multiseed_aggregate_handles_missing_baseline_columns()
    print("\nAll M4 multiseed tests passed!")
