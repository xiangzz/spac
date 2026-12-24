"""M1 / Block 2: topology-tampering attacks on Transformer."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import TRANSFORMER_DIM, TRANSFORMER_HEADS, TRANSFORMER_LAYERS, TRANSFORMER_NUM_CLASSES, TRANSFORMER_SEQ_LEN
from experiments.m1_runners import build_toy_sequence_inputs, run_block2_experiment
from src.models.transformer import create_transformer_shards


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-samples", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--topologies", type=int, nargs="+", default=[5])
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

    summary = run_block2_experiment(
        model_name="Transformer",
        model_slug="transformer",
        num_samples=args.num_samples,
        seed=args.seed,
        topologies=args.topologies,
        quant_mode=args.quant_mode,
        model_version=args.model_version,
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
        latest_json_path=Path("results") / "m1_block2_transformer.json",
        latest_csv_path=Path("results") / "m1_block2_transformer.csv",
        data_source="legacy synthetic sequence",
    )

    print("summary_json=results/m1_block2_transformer.json")
    for depth in args.topologies:
        info = summary["topologies"][str(depth)]
        print(
            f"N={depth} "
            f"skip={info['skip_node']['far']:.3f} "
            f"swap={info['swap_order']['far']:.3f} "
            f"replace={info['replace_node']['far']:.3f} "
            f"inject={info['inject_params']['far']:.3f}"
        )


if __name__ == "__main__":
    main()
