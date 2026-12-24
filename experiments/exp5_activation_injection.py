"""M3 / R015: activation-injection comparison for Baseline E vs Method C on MLP."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.m3_runners import build_random_vector_inputs, run_activation_injection_experiment
from src.models.mlp import create_mlp_shards


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-samples", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--input-dim", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--output-dim", type=int, default=10)
    parser.add_argument("--base-layers", type=int, default=6)
    parser.add_argument("--topologies", type=int, nargs="+", default=[3])
    parser.add_argument("--target-hops", type=int, nargs="+", default=[2])
    parser.add_argument("--strengths", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.5])
    parser.add_argument("--quant-mode", type=str, default="int8")
    parser.add_argument("--model-version", type=str, default="m3-mlp-v1")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_samples = build_random_vector_inputs(args.num_samples, args.input_dim, args.seed)

    summary = run_activation_injection_experiment(
        model_name="MLP",
        model_slug="mlp",
        num_samples=args.num_samples,
        seed=args.seed,
        topologies=args.topologies,
        target_hops=args.target_hops,
        strengths=args.strengths,
        quant_mode=args.quant_mode,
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
        latest_json_path=Path("results") / "m3_activation_injection_mlp.json",
        latest_csv_path=Path("results") / "m3_activation_injection_mlp.csv",
        data_source="synthetic Gaussian vectors",
        run_id="R015",
    )

    print("summary_json=results/m3_activation_injection_mlp.json")
    for depth in args.topologies:
        for target_hop in args.target_hops:
            if str(depth) not in summary["topologies"] or str(target_hop) not in summary["topologies"][str(depth)]:
                continue
            for strength in args.strengths:
                info = summary["topologies"][str(depth)][str(target_hop)][str(strength)]
                print(
                    f"N={depth} hop={target_hop} strength={strength:.3f} "
                    f"baselineE={info['baseline_e_air']:.3f} "
                    f"methodC={info['method_c_air']:.3f}"
                )


if __name__ == "__main__":
    main()
