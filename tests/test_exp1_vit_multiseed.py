"""Checks for the Block 1 ViT multiseed aggregator."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import experiments.exp1_vit_multiseed as exp1_vit_multiseed


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_exp1_vit_multiseed_aggregate_preserves_attack_delta_groups() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        results_dir = root / "results"
        results_dir.mkdir(parents=True, exist_ok=True)

        original_results_dir = exp1_vit_multiseed.RESULTS_DIR
        original_cwd = Path.cwd()
        exp1_vit_multiseed.RESULTS_DIR = results_dir
        os.chdir(root)
        try:
            for seed, far in ((42, 0.0), (52, 0.0)):
                _write_json(
                    results_dir / f"test_exp1_vit_seed{seed}_bundle.json",
                    {
                        "seed": seed,
                        "rows": [
                            {
                                "run_id": "R006V",
                                "model": "vit",
                                "N": 10,
                                "attack": "single_machine_full_model",
                                "delta": 0.001,
                                "ASR_Baseline_A": 1.0,
                                "FAR_Method_C": far,
                                "distance_mean": 0.0,
                                "num_samples": 64.0,
                            }
                        ],
                    },
                )

            raw_path, summary_path, bundle_path = exp1_vit_multiseed.aggregate_seed_snapshots(
                seeds=[42, 52],
                artifact_prefix="test_exp1_vit",
                summary_prefix="test_multiseed_exp1_vit",
            )

            raw_rows = _read_csv(raw_path)
            summary_rows = _read_csv(summary_path)
            bundle = json.loads(bundle_path.read_text(encoding="utf-8"))

            assert len(raw_rows) == 2
            assert bundle["seeds"] == [42, 52]

            summary_row = summary_rows[0]
            assert summary_row["run_id"] == "R006V"
            assert summary_row["model"] == "vit"
            assert summary_row["attack"] == "single_machine_full_model"
            assert summary_row["delta"] == "0.001"
            assert summary_row["n_seeds"] == "2"
            assert summary_row["ASR_Baseline_A_mean"] == "1.0"
            assert summary_row["FAR_Method_C_mean"] == "0.0"
            print("PASS: test_exp1_vit_multiseed_aggregate_preserves_attack_delta_groups")
        finally:
            exp1_vit_multiseed.RESULTS_DIR = original_results_dir
            os.chdir(original_cwd)


if __name__ == "__main__":
    test_exp1_vit_multiseed_aggregate_preserves_attack_delta_groups()
    print("\nAll ViT exp1 multiseed tests passed!")
