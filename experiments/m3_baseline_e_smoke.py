"""M3 / R014: minimal CRA baseline closed-loop sanity on MLP N=3."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.m3_runners import build_random_vector_inputs, run_baseline_e_sanity
from src.models.mlp import create_mlp_shards


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-samples", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--input-dim", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--output-dim", type=int, default=10)
    parser.add_argument("--base-layers", type=int, default=6)
    parser.add_argument("--num-shards", type=int, default=3)
    parser.add_argument("--model-version", type=str, default="m3-mlp-v1")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_samples = build_random_vector_inputs(args.num_samples, args.input_dim, args.seed)
    summary = run_baseline_e_sanity(
        model_name="MLP",
        model_slug="mlp",
        num_samples=args.num_samples,
        seed=args.seed,
        depth=args.num_shards,
        model_version=args.model_version,
        input_samples=input_samples,
        create_shards_fn=lambda *, num_shards, seed: create_mlp_shards(
            args.input_dim,
            args.hidden_dim,
            args.output_dim,
            max(args.base_layers, num_shards),
            num_shards,
            seed=seed,
        ),
        latest_json_path=Path("results") / "m3_baseline_e_smoke.json",
        latest_csv_path=Path("results") / "m3_baseline_e_smoke.csv",
        data_source="synthetic Gaussian vectors",
    )
    print("summary_json=results/m3_baseline_e_smoke.json")
    print(f"accept_rate={summary['accept_rate']:.3f}")


if __name__ == "__main__":
    main()
