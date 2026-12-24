"""Checks for the Block 2 ResNet plus legacy synthetic-transformer multiseed aggregator."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import experiments.exp2_spotcheck_multiseed as exp2_spotcheck_multiseed


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_exp2_spotcheck_multiseed_aggregate_preserves_run_ids() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        results_dir = root / "results"
        results_dir.mkdir(parents=True, exist_ok=True)

        original_results_dir = exp2_spotcheck_multiseed.RESULTS_DIR
        original_cwd = Path.cwd()
        exp2_spotcheck_multiseed.RESULTS_DIR = results_dir
        os.chdir(root)
        try:
            for seed in (42, 52):
                _write_json(
                    results_dir / f"test_exp2_spot_seed{seed}_bundle.json",
                    {
                        "seed": seed,
                        "rows": [
                            {
                                "run_id": "R008",
                                "model": "resnet",
                                "N": 5,
                                "attack_type": "skip_node",
                                "FAR_Method_C": 0.0,
                                "valid_samples": 64.0,
                                "failed_samples": 0.0,
                                "num_samples": 64.0,
                            },
                            {
                                "run_id": "R009",
                                "model": "transformer",
                                "N": 5,
                                "attack_type": "inject_params",
                                "FAR_Method_C": 0.0,
                                "valid_samples": 64.0,
                                "failed_samples": 0.0,
                                "num_samples": 64.0,
                            },
                        ],
                    },
                )

            raw_path, summary_path, bundle_path = exp2_spotcheck_multiseed.aggregate_seed_snapshots(
                seeds=[42, 52],
                artifact_prefix="test_exp2_spot",
                summary_prefix="test_multiseed_exp2_spot",
            )

            raw_rows = _read_csv(raw_path)
            summary_rows = _read_csv(summary_path)
            bundle = json.loads(bundle_path.read_text(encoding="utf-8"))

            assert len(raw_rows) == 4
            assert bundle["seeds"] == [42, 52]

            r008 = next(row for row in summary_rows if row["run_id"] == "R008")
            r009 = next(row for row in summary_rows if row["run_id"] == "R009")

            assert r008["model"] == "resnet"
            assert r008["attack_type"] == "skip_node"
            assert r008["n_seeds"] == "2"
            assert r008["FAR_Method_C_mean"] == "0.0"
            assert r008["valid_samples_mean"] == "64.0"

            assert r009["model"] == "transformer"
            assert r009["attack_type"] == "inject_params"
            assert r009["n_seeds"] == "2"
            assert r009["FAR_Method_C_mean"] == "0.0"
            assert r009["failed_samples_mean"] == "0.0"
            print("PASS: test_exp2_spotcheck_multiseed_aggregate_preserves_run_ids")
        finally:
            exp2_spotcheck_multiseed.RESULTS_DIR = original_results_dir
            os.chdir(original_cwd)


if __name__ == "__main__":
    test_exp2_spotcheck_multiseed_aggregate_preserves_run_ids()
    print("\nAll M1 spot-check multiseed tests passed!")
