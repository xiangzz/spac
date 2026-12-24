"""M3 / R016-ViT: activation-injection comparison for CRA vs Method C on ViT/CIFAR-10."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (
    RESNET_INPUT_CHANNELS,
    VIT_DIM,
    VIT_HEADS,
    VIT_IMAGE_SIZE,
    VIT_LAYERS,
    VIT_MLP_DIM,
    VIT_NUM_CLASSES,
    VIT_PATCH_SIZE,
)
from experiments.m3_runners import build_cifar10_inputs, run_activation_injection_experiment
from src.models.vit import create_vit_shards


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-samples", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--topologies", type=int, nargs="+", default=[5])
    parser.add_argument("--target-hops", type=int, nargs="+", default=[2, 3, 4])
    parser.add_argument("--strengths", type=float, nargs="+", default=[0.05, 0.1, 0.2])
    parser.add_argument("--quant-mode", type=str, default="int8")
    parser.add_argument("--model-version", type=str, default="m3-vit-v1")
    parser.add_argument("--data-root", type=str, default="data/cifar10")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_samples = build_cifar10_inputs(args.num_samples, args.seed, root=args.data_root)

    summary = run_activation_injection_experiment(
        model_name="ViT",
        model_slug="vit",
        num_samples=args.num_samples,
        seed=args.seed,
        topologies=args.topologies,
        target_hops=args.target_hops,
        strengths=args.strengths,
        quant_mode=args.quant_mode,
        model_version=args.model_version,
        input_samples=input_samples,
        create_shards_fn=lambda *, num_shards, seed: create_vit_shards(
            VIT_IMAGE_SIZE,
            VIT_PATCH_SIZE,
            RESNET_INPUT_CHANNELS,
            VIT_DIM,
            VIT_HEADS,
            VIT_LAYERS,
            VIT_MLP_DIM,
            VIT_NUM_CLASSES,
            num_shards,
            seed=seed,
        ),
        latest_json_path=Path("results") / "m3_activation_injection_vit.json",
        latest_csv_path=Path("results") / "m3_activation_injection_vit.csv",
        data_source="CIFAR-10 test subset",
        run_id="R016V",
    )

    print("summary_json=results/m3_activation_injection_vit.json")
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
