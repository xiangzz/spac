"""M1 / Block 1: proxy-computation and model-substitution attacks on Transformer."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import TRANSFORMER_DIM, TRANSFORMER_HEADS, TRANSFORMER_LAYERS, TRANSFORMER_NUM_CLASSES, TRANSFORMER_SEQ_LEN
from experiments.m1_runners import build_toy_sequence_inputs, run_block1_experiment
from src.models.transformer import create_transformer_shards


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-samples", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--topologies", type=int, nargs="+", default=[3, 5, 10])
    parser.add_argument("--proxy-seed", type=int, default=999)
    parser.add_argument("--deltas", type=float, nargs="+", default=[1e-3, 1e-2, 1e-1, 1.0])
    parser.add_argument("--quant-mode", type=str, default="int8")
    parser.add_argument("--model-version", type=str, default="m1-transformer-v1")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_samples = build_toy_sequence_inputs(
        args.num_samples,
        seq_len=TRANSFORMER_SEQ_LEN,
        dim=TRANSFORMER_DIM,
        seed=args.seed,
    )

    summary = run_block1_experiment(
        model_name="Transformer",
        model_slug="transformer",
        num_samples=args.num_samples,
        seed=args.seed,
        topologies=args.topologies,
        deltas=args.deltas,
        quant_mode=args.quant_mode,
        model_version=args.model_version,
        proxy_seed=args.proxy_seed,
        input_samples=input_samples,
        create_shards_fn=lambda *, num_shards, seed: create_transformer_shards(
            TRANSFORMER_DIM,
            TRANSFORMER_HEADS,
            TRANSFORMER_LAYERS,
            TRANSFORMER_SEQ_LEN,
            TRANSFORMER_NUM_CLASSES,
            num_shards,
            seed=seed,
        ),
        latest_json_path=Path("results") / "m1_block1_transformer.json",
        latest_csv_path=Path("results") / "m1_block1_transformer.csv",
        data_source="legacy synthetic sequence",
    )

    print("summary_json=results/m1_block1_transformer.json")
    for depth in args.topologies:
        info = summary["topologies"][str(depth)]["single_machine_full_model"]
        print(
            f"N={depth} single_machine_full_model "
            f"ASR@1e-3={info['baseline_asr_by_delta']['0.001']:.3f} "
            f"FAR={info['method_far']:.3f}"
        )


if __name__ == "__main__":
    main()
