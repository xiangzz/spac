# SPAC: Session-Bound Path Authentication for Distributed Inference Service Chains

[简体中文](README.md) | **English** · [Project site](https://xiangzz.github.io/spac/) · [Reproduction guide](REPRODUCIBILITY.md) · [Version tnsm-p1-20261225](https://github.com/xiangzz/spac/tree/tnsm-p1-20261225)

[Review corrections](REPRODUCIBILITY.md#review-corrections) cover the single-row Table 13 rerun, injection acceptance, local diagnostics and fixed-grid reference.

SPAC lets an orchestrator audit a request using an ordered proof of device identities, registered shard claims and adjacent activation digests. Verification needs no replay of inference. The baseline authenticates claims. Computation by compromised workers, runtime integrity, key side channels and verifier compromise require separate safeguards.

## Reading the evidence

The [primary implementation](src/protocol/) uses recursive state. The [second implementation](spac/protocol/) supports recursive S (`--scheme s`) and the predecessor-tag control F2 (`--scheme f2`). Clean C5, C7 and C8 replications cover both schemes. The archived C6 observations use F2.

| Contract | Payload | Bytes authenticated by the receiver |
| --- | --- | --- |
| W0 | FP32 | Exact floating-point bytes |
| W1 | INT8 | Received integer codes before decoding |
| W2 | FP32 | A lossy encoding of received floats before any precision conversion |

- **Figure 4.** The main proxy grid and MLP topology records used an earlier recursive implementation and an offline comparator with a reference execution. The ViT supplement and five-hop topology spot checks use proof verification.
- **C6.** With F2 and W2, 69 of 96 initially correct inputs yielded accepted errors at the first boundary. The separate clean check enabled W1 at one boundary at a time with W0 elsewhere. All 96 images were accepted and correct in each clean check. These measurements have different endpoints.
- **C5.** With W1 on all output edges, S and F2 accepted all 10,000 images and returned identical predictions. Relative to Plain, 84 predictions changed and accuracy moved from 84.17% to 84.16%. Test images influenced checkpoint and stride selection for this custom six-block CIFAR ResNet. These are descriptive paired results. [Model card](spac/assets/model_card.json) · [Per-image predictions](results/rq3_encoding_contract/replication_20261225/w1_paired.csv)
- **Validation-selected ViT.** After fitting on 45,000 images and selecting on 5,000 validation images, we fixed weights and calibration before evaluating 10,000 test images. W1 reduced intermediate tensor bytes by 75% and changed 100 and 150 predictions at three and five hops. Accuracy moved from 79.66% to 79.63% and 79.58%, respectively. [Selection, weights and 80,000 records](results/rq3_encoding_contract/vit_validation_20261225/)
- **C7.** The original and repeated comparisons of two independent executions gave different code-match counts. Actual mixed-stack forwarding accepted 300/300 inputs in each W1 and W2 arm under each scheme. **C8** separately probes receiver precision conversion.
- **Timing.** The [primary grid](results/rq4_overhead_ops/generation_20261225/) measures 0.23–1.26 ms of extra proof generation on a single host without TCP. Final verification costs another 0.076–0.179 ms. The three-host runs carried FP32 and used INT8 or FP16 for digests. A [paired CPU study](results/rq4_overhead_ops/paired_contracts_20261225/) includes verification and records tensor payload sizes.

## Quick check

Use Python 3.10 or later from the repository root. Unit tests and figure regeneration require no external dataset.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python scripts/reproduce_all_figures.py --sync-site
```

The [generator](scripts/reproduce_all_figures.py) reads the four RQ archives under `results/`, writes Figures 4–8 to `results/figures/` and optionally updates the four SVGs and one PNG used by GitHub Pages. Figure 8 retains the historical filename `figure9_m5_real_chain`.

## Clean numerical runs

Prepare the training and test splits using the [data instructions](data/README.md). Repeat the following sequence with `--scheme f2` for the control.

```bash
python spac/tests/b3_c5_numeric.py --device cpu --scheme s
python spac/tests/b3_c5_w1gate.py --full --scheme s
python spac/tests/b3_c7_mixedstack.py --device cuda:0 --scheme s
python spac/tests/b3_c8_nearfrr.py --device cuda:0 --scheme s
```

The first two commands run on CPU. W1 needs the complete calibration from the first command and defaults to 1,000 examples without `--full`. The last two commands require a CUDA PyTorch build. Results are separated by scheme under `refine-logs/`. `python scripts/measure_generation.py --out refine-logs/generation` repeats the five-seed timing grid without a dataset. The paired CPU comparison can run independently with archived calibration using `python scripts/benchmark_contracts.py --out refine-logs/paired-cpu`. See the [guide](REPRODUCIBILITY.md) for inputs, archived runs and measurement boundaries.

## Layout

| Path | Contents |
| --- | --- |
| [src](src/) | Primary protocol, models, transport and baselines |
| [spac](spac/) | Second implementation, trained-model loader, numerical tests and model card |
| [assets/checkpoints](assets/checkpoints/) | CIFAR-10 checkpoints. The primary proxy and latency grids and supplementary ViT sweep use seeded weights |
| [experiments](experiments/) | Experiment runners. Some supplementary scripts write into the archive, so use a separate checkout for fresh runs |
| [results](results/) | Original records by research question, replications and figures |
| [site-assets](site-assets/) | Project site with a simplified three-hop teaching model |

## License

This repository is licensed under the **MIT + No Capture License (`MITNC-1.1`)** — see [`LICENSE`](LICENSE) and the upstream license project at <https://github.com/the-shop/mitnc> (SPDX identifier: `LicenseRef-MITNC-1.1`).
