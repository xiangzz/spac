# SPAC: Session-Bound Path Authentication for Distributed Inference Service Chains

[简体中文](README.md) | **English**

[![License: MITNC-1.1](https://img.shields.io/badge/License-MITNC--1.1-red.svg)](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE)

Reference implementation, frozen verification suite, checkpoints, and archived evaluation artifacts accompanying **"SPAC: Session-Bound Path Authentication for Distributed Inference Service Chains"** (submitted to *IEEE Transactions on Network and Service Management*).

## Overview

SPAC binds device identities, registered shard claims ($\mu_i$), per-hop HMAC-SHA256 tags ($t_i$), recursive chain states ($z_i$), and cross-hop encoded-activation digests ($u_i, v_i$) into a single session-bound proof that a verifier can audit without replaying inference. It explicitly distinguishes two wire-level activation-transfer contracts:

- **Float forwarding:** Receivers encode and hash received float tensors.
- **Transmitted codes:** Receivers hash exact wire-level integer codes prior to decoding, eliminating intermediate within-cell float substitution freedom.

### Scope Boundaries

SPAC guarantees **path-participation authentication (PPA)** and **cross-hop encoded-digest consistency**. It does *not* by itself provide computational correctness verification for compromised hops (CCV; requires complementary ZK/verifiable computation), runtime code/model integrity without a hardware root of trust (requires TA-4 TEE/measured boot), software key side-channel resistance, semantic safety of compromised outputs, or security under verifier compromise.

## Repository Structure

```text
.
├── src/                               # Primary SPAC protocol library
│   ├── protocol/                      # Session, encoding, measurement, chain state, transport
│   ├── models/                        # MLP, Split ResNet-18, ViT, Small-CNN, SNN-MLP shards
│   ├── attacks/                       # Proxy, topology, replay, order-splicing, AIA attacks
│   ├── baselines/                     # Baselines A/B/E, ablations, Ed25519 signature mode
│   └── config.py                      # Shared constants and defaults
├── spac/                              # Frozen verification implementation (b5_r2, b3_c5–c8)
│   ├── protocol/                      # Chain, crypto, encoding, independent judge
│   ├── models/                        # SplitResNet loader
│   ├── schemes/                       # Baseline configurations
│   ├── assets/model_card.json         # Checkpoint SHA-256 & empirical stride record
│   └── tests/                         # Clause grid, mixed-stack, within-cell, W1-gate runners
├── experiments/                       # Experiment runners (RQ1–RQ4 + SNN prototype)
│   ├── common/                        # Fixed-cell / near-boundary quantization helpers
│   └── supplementary/                 # Self-contained Baseline B/C/E & CIFAR-10 ViT sweeps
├── assets/checkpoints/                # Trained CIFAR-10 checkpoints (9.1 MB total)
│   ├── resnet/cifar10_resnet.pt       # Split ResNet-18 (84.17% top-1)
│   └── vit/cifar10_vit.pt             # ViT (CIFAR-10)
├── tests/                             # Unit and regression tests
├── scripts/
│   ├── reproduce_all_figures.py       # Regenerate all 4 quantitative paper figures
│   └── gen_exp12_figure.py            # Regenerate ASR–delta figure only
├── data/
│   └── README.md                      # CIFAR-10 download instructions
├── results/                           # Curated CSV/JSON/MD artifacts organized by RQ
│   ├── rq1_path_compliance/
│   ├── rq2_binding_collusion/
│   ├── rq3_encoding_contract/
│   ├── rq4_overhead_ops/
│   └── figures/
├── README.md                          # Chinese README (中文说明)
├── README.en.md                       # English README (this file)
├── REPRODUCIBILITY.md                 # Paper table/figure → artifact & command mapping
├── LICENSE                            # MIT + No Capture License (MITNC-1.1)
├── pyproject.toml
└── requirements.txt
```

## Quick Start

### Environment

- Python `>= 3.10`
- PyTorch `>= 2.0` (CUDA recommended for ResNet-18 / ViT sweeps; CPU works for tests and small runs)

```bash
pip install -r requirements.txt
```

### 1. Run Unit Tests

```bash
pytest
```

### 2. Regenerate All Quantitative Figures from Archived Results

```bash
python scripts/reproduce_all_figures.py
```

Writes `figure_exp12_asr_delta`, `figure_continuity`, `figure_encoding`, and `figure_overhead` (PDF + PNG) into `results/figures/`.

### 3. Re-Run Key Experiments

```bash
# Baseline B / C-1 / C-2 / E / SPAC comparison (MLP, N=5, 5 seeds x 64 = 320; no dataset needed)
python experiments/supplementary/run_baseline_c_eval.py

# Three-hop SNN-MLP prototype (no dataset needed)
python experiments/m0_snn_method_c_smoke.py

# Bounded quantization stress test matching Remark 1 (no dataset needed)
python experiments/exp3_stress_v2.py

# Real CIFAR-10 ViT 4-attack x 7-delta proxy sweep (requires data/cifar10/)
python experiments/supplementary/run_exp1_vit_full.py

# Frozen verification suite (requires data/cifar10/ and assets/checkpoints/)
python spac/tests/b5_r2_factor.py
python spac/tests/b3_c7_mixedstack.py
python spac/tests/b3_c6_same_encoding.py
python spac/tests/b3_c5_w1gate.py
```

Official five-seed set across multi-seed experiments: `{42, 52, 62, 72, 82}`. Zero-event cells report the one-sided 95% Clopper–Pearson upper bound $1 - 0.05^{1/n}$.

## Reproducibility Notes & Known Limitations

- **CIFAR-10 dataset:** Excluded (~178 MB) to keep the repository lightweight; download once via `data/README.md`.
- **Output directory note:** Primary scripts in `experiments/` default to writing into flat `results/` (e.g., `results/exp4_overhead.csv`), while archived artifacts are organized under `results/rq1_...` through `results/rq4_...` so fresh runs do not overwrite archived summaries. Scripts in `spac/tests/` write under `refine-logs/`.
- **Cross-host timings:** Multi-host scripts (`experiments/m5_remote_batch.py`) replace lab-specific IPs and paths with placeholders (`<user@gpu-worker-host>`, `<REMOTE_REPO_DIR>`). Absolute millisecond latencies depend on hardware; archived cross-host results validate `4070TiS -> 4090D -> DaVinci Mini (CPU mode)` software-stack compatibility (native Ascend NPU/CANN execution is future work).
- **Checkpoint provenance disclosure:** See `spac/assets/model_card.json` — the included ResNet-18 checkpoint was selected by best accuracy on the CIFAR-10 test set (`84.17%`), so absolute accuracy is reported only to compare paired transfer contracts (`84.17%` vs. `84.16%`).

## License

This repository is licensed under the **MIT + No Capture License (`MITNC-1.1`)** — see [`LICENSE`](LICENSE) and the upstream license project at <https://github.com/the-shop/mitnc> (SPDX identifier: `LicenseRef-MITNC-1.1`).

- **`NC` means No Capture, not NonCommercial:** commercial use, forks, and resale are permitted for everyone who is not an Excluded Party as defined in Section 2 of the license.
- **Source-available, not OSI Open Source:** `MITNC-1.1` restricts "Excluded Parties" (entities meeting the Section 2(a) conduct criteria) and reserves all text and data mining (TDM) rights, including under EU Directive 2019/790 Art. 4(3). Forges such as GitHub display it as `Other`.
- **Third-party materials:** external dependencies, datasets (e.g., CIFAR-10), and other third-party components remain under their respective original licenses.

## Citation

Citation details (BibTeX) will be updated upon publication.
