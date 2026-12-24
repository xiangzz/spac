"""Checks for the Block 5 ViT multiseed aggregator."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import experiments.exp5_vit_multiseed as exp5_vit_multiseed


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_exp5_vit_multiseed_aggregate_preserves_target_hop_strength_groups() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        results_dir = root / "results"
        results_dir.mkdir(parents=True, exist_ok=True)

        original_results_dir = exp5_vit_multiseed.RESULTS_DIR
        original_cwd = Path.cwd()
        exp5_vit_multiseed.RESULTS_DIR = results_dir
        os.chdir(root)
        try:
            for seed, method_air in ((42, 0.0), (52, 0.0)):
                _write_json(
                    results_dir / f"test_exp5_vit_seed{seed}_bundle.json",
                    {
                        "seed": seed,
                        "rows": [
                            {
                                "run_id": "R016V",
                                "model": "vit",
                                "N": 5,
                                "target_hop": 2,
                                "strength": 0.1,
                                "baseline_e_air": 1.0,
                                "method_c_air": method_air,
                                "injection_l2": 0.4,
                                "output_shift_l2": 0.02,
                                "alternate_gap_l2": 0.03,
                                "num_samples": 24.0,
                            }
                        ],
                    },
                )

            raw_path, summary_path, bundle_path = exp5_vit_multiseed.aggregate_seed_snapshots(
                seeds=[42, 52],
                artifact_prefix="test_exp5_vit",
                summary_prefix="test_multiseed_exp5_vit",
            )

            raw_rows = _read_csv(raw_path)
            summary_rows = _read_csv(summary_path)
            bundle = json.loads(bundle_path.read_text(encoding="utf-8"))

            assert len(raw_rows) == 2
            assert bundle["seeds"] == [42, 52]

            summary_row = summary_rows[0]
            assert summary_row["run_id"] == "R016V"
            assert summary_row["model"] == "vit"
            assert summary_row["target_hop"] == "2"
            assert summary_row["strength"] == "0.1"
            assert summary_row["n_seeds"] == "2"
            assert summary_row["baseline_e_air_mean"] == "1.0"
            assert summary_row["method_c_air_mean"] == "0.0"
            print("PASS: test_exp5_vit_multiseed_aggregate_preserves_target_hop_strength_groups")
        finally:
            exp5_vit_multiseed.RESULTS_DIR = original_results_dir
            os.chdir(original_cwd)


if __name__ == "__main__":
    test_exp5_vit_multiseed_aggregate_preserves_target_hop_strength_groups()
    print("\nAll ViT exp5 multiseed tests passed!")
