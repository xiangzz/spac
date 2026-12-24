"""Checks for the Block 2 ViT multiseed aggregator."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import experiments.exp2_vit_spotcheck_multiseed as exp2_vit_multiseed


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_exp2_vit_multiseed_aggregate_preserves_run_ids() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        results_dir = root / "results"
        results_dir.mkdir(parents=True, exist_ok=True)

        original_results_dir = exp2_vit_multiseed.RESULTS_DIR
        original_cwd = Path.cwd()
        exp2_vit_multiseed.RESULTS_DIR = results_dir
        os.chdir(root)
        try:
            for seed in (42, 52):
                _write_json(
                    results_dir / f"test_exp2_vit_seed{seed}_bundle.json",
                    {
                        "seed": seed,
                        "rows": [
                            {
                                "run_id": "R009V",
                                "model": "vit",
                                "N": 5,
                                "attack_type": "inject_params",
                                "FAR_Method_C": 0.0,
                                "valid_samples": 64.0,
                                "failed_samples": 0.0,
                                "num_samples": 64.0,
                            }
                        ],
                    },
                )

            raw_path, summary_path, bundle_path = exp2_vit_multiseed.aggregate_seed_snapshots(
                seeds=[42, 52],
                artifact_prefix="test_exp2_vit",
                summary_prefix="test_multiseed_exp2_vit",
            )

            raw_rows = _read_csv(raw_path)
            summary_rows = _read_csv(summary_path)
            bundle = json.loads(bundle_path.read_text(encoding="utf-8"))

            assert len(raw_rows) == 2
            assert bundle["seeds"] == [42, 52]

            summary_row = summary_rows[0]
            assert summary_row["run_id"] == "R009V"
            assert summary_row["model"] == "vit"
            assert summary_row["attack_type"] == "inject_params"
            assert summary_row["n_seeds"] == "2"
            assert summary_row["FAR_Method_C_mean"] == "0.0"
            assert summary_row["valid_samples_mean"] == "64.0"
            print("PASS: test_exp2_vit_multiseed_aggregate_preserves_run_ids")
        finally:
            exp2_vit_multiseed.RESULTS_DIR = original_results_dir
            os.chdir(original_cwd)


if __name__ == "__main__":
    test_exp2_vit_multiseed_aggregate_preserves_run_ids()
    print("\nAll ViT multiseed tests passed!")
