# SPAC reproduction guide

**Revised release [tnsm-p2-20261225](https://github.com/xiangzz/spac/tree/tnsm-p2-20261225)** · [Project site](https://xiangzz.github.io/spac/) · [中文](README.md) · [English](README.en.md)

This release clarifies the experimental design and verification diagram. All measurements, including the corrected oracle row, are unchanged from [the preceding release](https://github.com/xiangzz/spac/tree/tnsm-p1-20261225). The [original archive](https://github.com/xiangzz/spac/tree/tnsm-p0-20261225) remains available for comparison.

```bash
git clone --branch tnsm-p2-20261225 --depth 1 https://github.com/xiangzz/spac.git
cd spac
python -m pip install -r requirements.txt
```

## Review corrections

Run these commands from this checkout to reproduce the single corrected row and export the derived tables. The first command writes to a separate directory. The second reads the original QMatch and prediction observations without retraining or resampling.

```bash
python experiments/supplementary/run_baseline_c_eval.py --oracle-only --output-dir refine-logs/oracle-review
python scripts/check_review_metrics.py --export
```

- **Table 13.** Use [the rerun](results/rq2_binding_collusion/recheck/oracle_mlp_n5.csv) for the same-output row only. The old identity prefix delivered 64 features to a 128-feature head. Four historical verdicts per input were missing. The rerun uses the reference MLP for every scheme and registered keys only at the terminal position. It checks exact tensor equality before submitting each proof independently. Only completed verifier calls count toward n. Missing verdicts have no rate or confidence limit. The injection row of this separate five-hop table filters for L2 output shift above 1e-6 before verification.
- **Figure 5a and Table 4.** The original fields ending in `_air_mean` are verifier acceptance fractions. Output shifts are separate averages. The 22 cells all use the same honest-neighbor setting. The MLP has N=3, hop 2, strengths 0.05, 0.10, 0.20, 0.50. Each image model has N=5, hops 2–4 and the first three strengths. The seeded CIFAR sampler selects 313 distinct indices across 320 draws, reused across settings.
- **Tables 6 and 9.** Historical FRR counts a rejection or a code mismatch. All relevant QMatch values equal one, so the archived zeros coincide with verifier rejection. Table 9 independently records acceptance. Current runners count rejection alone. The primary implementation takes the first digest from the ticket and checks the controller input and live expiry. The paired CPU implementation hashes received FP32 bytes and checks the delivered payload with fixed genesis and a preset expiry, without a clock check.
- **Table 12.** [Local observations](results/rq3_encoding_contract/boundary_observations.csv) are a projection of the five historical CPU bundles identified by filenames and SHA-256. The [per-seed groups](results/rq3_encoding_contract/boundary_groups.csv) reproduce empirical quantiles using the stored distances. The historical FRR field means local code mismatch over four sparse random draws. The historical FAR field counts unchanged codes with relative drift at least 5% on the separate unmasked branch. Neither calls a verifier. Small last-decimal differences arise from archived per-seed rounding. To reproduce the groups, round distances to six decimals and compute the 0.33 and 0.67 quantiles with torch.float32. Compare each original six-decimal Python float against the resulting cutoffs. For ResNet seed 42, samples 1 and 54 have distance 0.000444, just below the upper cutoff 0.0004440000047907233. Both belong to the middle group (21/23/20). Casting the distances to float32 again for the comparison changes those assignments.
- **Equation (3).** [Fixed-grid comparison](results/rq3_encoding_contract/fixed_grid_reference.csv) replaces the historical theoretical columns. Keep only fixed INT8 step 0.5 and epsilon below 0.25, using ten output coordinates and 64 observations per row. All 63 eligible rows meet the heuristic, including 54 with positive epsilon. Dynamic grids and ineligible budgets have no reported reference.
- **Table 8.** [Per-class changes](results/rq3_encoding_contract/w1_transitions.csv) compare Plain and S/W1 for the 1,000-image ResNet cohort, both 10,000-image ViT cohorts and the separate 10,000-image C5 ResNet cohort. Label changes include terminal quantization. Tensor bytes exclude proof, framing and network costs. Three-host measurements used FP32 transport only.


## 1. Check the release and regenerate Figures 4–8

```bash
python -m pytest -q
python scripts/reproduce_all_figures.py --sync-site
```

Run from the checkout root with Python 3.10+. No CIFAR-10 files, GPUs, SSH hosts or private manuscript sources are required for these steps. For a plot-only environment, Matplotlib is sufficient. PDF/PNG files go to [results/figures](results/figures/). The optional `--sync-site` copies the SVGs for Figures 4–7 and the PNG for Figure 8 to [site-assets](site-assets/). Rendering can vary with Matplotlib and fonts. The generator checks data sources before saving each figure. Figure 8 retains the historical filename `figure9_m5_real_chain`. The project site's browser demo uses a small illustrative network.

## 2. Repeat the clean encoding measurements

Follow the [dataset instructions](data/README.md) first. The checkpoint at [assets/checkpoints/resnet/cifar10_resnet.pt](assets/checkpoints/resnet/cifar10_resnet.pt) must match the SHA-256 in the [model card](spac/assets/model_card.json). Fixed steps are the absolute maxima for three output edges on training indices 0–1023 divided by 127. The input edge always carries FP32. Use a CUDA build for the last two commands in each set. With one GPU select `cuda:0`. For the reported runs the CPU and CUDA interpreters used two computation threads each. The two diagnostics at the end also require a CUDA build.

```bash
python spac/tests/b3_c5_numeric.py --device cpu --scheme s
python spac/tests/b3_c5_w1gate.py --full --scheme s
python spac/tests/b3_c7_mixedstack.py --device cuda:0 --scheme s
python spac/tests/b3_c8_nearfrr.py --device cuda:0 --scheme s

python spac/tests/b3_c5_numeric.py --device cpu --scheme f2
python spac/tests/b3_c5_w1gate.py --full --scheme f2
python spac/tests/b3_c7_mixedstack.py --device cuda:0 --scheme f2
python spac/tests/b3_c8_nearfrr.py --device cuda:0 --scheme f2

python scripts/export_encoding_results.py --out refine-logs/new-replication
python scripts/check_stack_calibration.py --device cuda:0 --out refine-logs/step-check.json
python scripts/check_stack_layout.py --device cuda:0 --out refine-logs/layout-check.json
```

`--scheme s` binds recursive state, while `--scheme f2` binds the previous tag. Each scheme has its own `refine-logs/<scheme>/` folder. The full W1 run reads the corresponding C5 calibration. Omitting `--full` measures only 1,000 inputs. Reduced smoke outputs are isolated from full-run calibration. The exporter requires complete results from both schemes and a new destination. The calibration check uses both archived step vectors on a common pair of fresh forward passes.

The [numerical release](results/rq3_encoding_contract/replication_20261225/) includes machine-readable results under `s/` and `f2/`, a [10,000-row paired CSV](results/rq3_encoding_contract/replication_20261225/w1_paired.csv) and the [calibration check](results/rq3_encoding_contract/replication_20261225/c7_calibration_check.json). The CPU environment used Python 3.12.7, PyTorch 2.12.0+cpu and NumPy 2.0.2. The CUDA environment used Python 3.11.15, PyTorch 2.11.0+cu128, NumPy 2.4.6 and an RTX 4070 Ti SUPER. Runtime flags, device, steps and population definitions are in the JSON files. Set `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2` and `TORCH_FORCE_WEIGHTS_ONLY_LOAD=1` in the shell environment to match these runs.

### How to read the measurements

- **W0** authenticates FP32 bytes. **W1** authenticates the received INT8 codes before decoding. **W2** transports FP32 and authenticates its lossy encoding before any local precision conversion.
- **C5** measures clean predictions and verification. With all three output edges on W1, S and F2 agree on all 10,000 inputs. Accuracy moves from 84.17% to 84.16%. Among 84 changed predictions, 29 became wrong, 28 became correct and 27 changed wrong class. Test accuracy selected the checkpoint, and the first 1,000 test images informed the stride choice. The comparison is descriptive.
- **C6** is the [archived F2 observation](results/rq3_encoding_contract/within_cell_b3_c6/b3_c6_results.json). Its shared pool comprises 96 initially correct images (3 × 32) without observed saturation. The first W2 boundary recorded 69 accepted errors at both 50 and 200 steps. The W1 measurement used clean inputs with just one W1 edge and W0 elsewhere. It recorded 96 correct acceptances at each boundary. The archive supplies no matching W1 attack rate or S attack run.
- **C7** compares separate mixed (CUDA FP32, CPU FP32, CPU FP16) and CPU FP32 forward passes on 128 training images at indices 1024–1151. The [original F2 counts](results/rq3_encoding_contract/mixed_stack_b3_c7/b3_c7_results.json) were 2, 29 and 119 whole-tensor matches. The S and F2 replications gave 126, 128 and 121. The two archived calibration vectors gave the same counts on fresh local captures. The source of the cross-environment discrepancy remains unresolved. Actual forwarding uses a separate 300-image population per contract. Both W1 and W2 accepted 300/300 under both schemes.
- **C8** separates `forwarding_frr` from `rederivation_frr`. On `ORD`, converting W2 floats through FP16 before re-encoding changed at least one code on 299/300 and 260/300 inputs at the two intermediate edges, versus 0/300 and 0/300 for W1. CPU and CUDA FP16 agreed. With the prescribed forwarding order, all W0, W1 and W2 arms accepted 300/300. The separate near-boundary perturbation appendix uses a different experiment.

### First-hop layout sensitivity

The [C7 layout diagnostic](results/rq3_encoding_contract/replication_20261225/c7_layout_check.json) varies the memory format of the first GPU hop (input and weights) and permission for cuDNN to use TF32. The CPU handoffs are contiguous in all four runs. We compare to a common CPU FP32 pass on training images 1024–1151, batch one. Counts are exact whole-tensor matches, with the same counts under both step vectors.

| First-hop layout | cuDNN TF32 permitted | Edge 1 | Edge 2 | Logits |
| --- | --- | ---: | ---: | ---: |
| Contiguous | No | 126/128 | 128/128 | 121/128 |
| Contiguous | Yes | 126/128 | 128/128 | 121/128 |
| Channels last | No | 127/128 | 127/128 | 121/128 |
| Channels last | Yes | 2/128 | 31/128 | 121/128 |

Changing the layout with TF32 permitted moved the first two counts close to the historical ones. The historical archive does not establish the runtime layout or kernels, and the counts differ. This control demonstrates numerical sensitivity on this host. No forwarding decision enters the diagnostic.

## 3. Timing studies

### Current proof generation and separate verification (Table 7)

```bash
python scripts/measure_generation.py --out refine-logs/generation
```

The [CPU study](results/rq4_overhead_ops/generation_20261225/) includes trial-level observations, seed means, the summary and runtime configuration. Each of five seeds uses 30 warmups and 200 paired requests for each of three models and three chain lengths. Order alternates between Plain and authenticated inference. Setup precedes both timers. Each request is verified separately and checked for output agreement. The paper displays six MLP and ResNet cells (6,000 of the 9,000 pairs). Proof generation adds 0.23–1.26 ms. Verification separately takes 0.076–0.179 ms with two CPU threads on a Core i5-14600KF. Two-sided 95% Student t intervals use five seed means ($t_{4,0.975}s/\sqrt{5}$) and per-seed paired deltas for the increment, assuming approximately normal independent seed means.

The historical `multiseed_exp4_summary.csv` used an earlier recursive chain timer. The newer `exp4_overhead.csv` is a separate serialized-size snapshot. Neither supplies the current Table 7 or Figure 7.

### Paired contract comparison through label selection (Table 8)

```bash
python scripts/benchmark_contracts.py --out refine-logs/paired-cpu
```

The [seven-arm CPU study](results/rq4_overhead_ops/paired_contracts_20261225/) uses the released C5 scales, the same trained three-hop model and the first 100 test examples per class. The pre-enrolled route fixes claims, keys and tensor shapes. Each authenticated request gets a fresh session. The comparison ran on a Core i5-14600KF, one request at a time, two CPU threads, 30 discarded warmups per arm and randomized request and arm order (seed 42). The output path must be new. `--per-class 1 --warmup 1` runs a small check.

[requests.csv](results/rq4_overhead_ops/paired_contracts_20261225/requests.csv) contains 7,000 observations in nanoseconds. [summary.json](results/rq4_overhead_ops/paired_contracts_20261225/summary.json) reports phase medians, total p50 and p95, throughput, predictions and byte counts. Total time runs from an available input through label selection, including final verification for authenticated arms. Plain packs and parses FP32 without a session, digests or proof. Registration, data loading and networking are outside the timer. Medians of phases need not sum to the median of the totals. Throughput is the reciprocal of mean total service time. Compare arms within this run. Timing is machine-dependent.

The two intermediate tensors occupy 40,960 B for FP32 and 10,240 B for W1. The FP32 input is 12,288 B and the output is 40 B for FP32 or 10 B for W1. These numbers exclude proofs and framing. W1 changes 9/1,000 labels relative to Plain. Each of the six authenticated arms accepts 1,000/1,000.

### Validation-selected ViT at two depths (Table 8)

This study uses **a separate trained ViT**, distinct from the seeded proxy, injection and timing workloads. Its architecture has 4×4 patches, width 64, six blocks and four heads. The [evaluation design](https://github.com/xiangzz/spac/commit/2666e1c84483d06d237c2864a2a498cfdd7d72c9) and [weights and calibration](https://github.com/xiangzz/spac/commit/5e165f419aeb09758648a5ba57c4772a7ed4c65b) were committed before test evaluation. The older ViT checkpoint is unused here.

To evaluate the released selection, use the CPU environment and local CIFAR-10 files.

```bash
python scripts/evaluate_validation_vit.py --out refine-logs/vit-eval
```

To train another selection, run the two stages separately in new output directories. Run the first command with the CUDA interpreter and the second with the CPU interpreter.

```bash
python scripts/train_validation_vit.py --device cuda:0 --out refine-logs/vit-selection
python scripts/evaluate_validation_vit.py --selection refine-logs/vit-selection --out refine-logs/vit-new
```

Seed 42 draws a stratified validation subset of 500 images per class from the official training split. The remaining 45,000 images train the model for 50 epochs. The first highest validation count is 3,990/5,000 at epoch 45. The [selection record](results/rq3_encoding_contract/vit_validation_20261225/selection.json) includes the complete validation history, the SHA-256 of the checkpoint and hashes of the sorted fit, validation and calibration indices (little-endian int32). For the first 1,024 fit indices in dataset order, training-device normalization precedes CPU FP32 calibration. Test inference uses the released steps and CPU normalization. The calibration inputs are unaugmented. Retraining may differ across numerical environments. The released [state dictionary](results/rq3_encoding_contract/vit_validation_20261225/vit_validation.pt) fixes the model for the reported comparison.

On each of 10,000 CIFAR-10 test images, we shuffle eight cases, the product of chain lengths 3 and 5 with Plain, S/W0, S/W1 and S/W2. Each uses the same single-host timer as the ResNet paired study. There are 30 warmups per case, then one observation per case and image. The input stays FP32. The intermediate tensors have shape [1,65,64], with two transfers at three hops and four at five. The last edge carries ten logits under the selected contract. Compare the arms within the same depth and model. The records reflect a single training seed and one CPU environment.

The [80,000 request records](results/rq3_encoding_contract/vit_validation_20261225/requests.csv) and [per-depth summary](results/rq3_encoding_contract/vit_validation_20261225/summary.json) record 10,000 accepted requests in each authenticated arm. W0 and W2 matched Plain on every prediction. W1 reduced intermediate tensor bytes from 33,280 to 8,320 at three hops and from 66,560 to 16,640 at five hops. At three hops, 39 correct labels became wrong, 36 wrong labels became correct and 25 wrong labels changed to other wrong classes. At five hops those counts were 57, 49 and 44. Accuracy moved from 79.66% to 79.63% and 79.58%, respectively.

## 4. Manuscript-to-data map

The main implementation under `src/` uses recursive state. The studies under `spac/` expose alternate bindings. The custom CIFAR ResNet has six BasicBlocks and 12 atomic modules. Its five-hop output shapes after omitting batch are 16×32×32, 64×8×8, 128×4×4, 128×1×1 and 10. The trained three-hop split used for C5–C8 and Table 8 has 32×16×16, 128×4×4 and 10. A nine-component ViT at ten hops ends with a forwarding-only stage.

| Paper | Protocol and workload | Archived sources |
| --- | --- | --- |
| Fig. 4a,b and Table 3 | Historical recursive implementation, reference output encoding and terminal state comparison. Seeded models and synthetic inputs. Main proxy grid 252 cells, 5 × 200 each. Plot shows MLP and ResNet at N=5 | [RQ1](results/rq1_path_compliance/) · `multiseed_exp1_raw.csv`, `multiseed_exp1_summary.csv`, `multiseed_exp2_raw.csv`, `multiseed_exp2_summary.csv` |
| Fig. 4c and Table 3 supplements | Seeded ViT with real CIFAR-10 images, 28 cells at N=5, 5 × 64 each. Separate topology spot checks | [ViT sweep](results/rq1_path_compliance/exp1_vit_cifar10_full_raw.csv), `multiseed_exp1_vit_summary.csv`, `multiseed_exp2_spotcheck_summary.csv`, `multiseed_exp2_vit_summary.csv` |
| Fig. 5a and Table 4 | Recursive. MLP, N=3, 4 cells. ResNet and ViT on real images with seeded models, N=5, 9 cells each. All cells 5 × 64 | [MLP and ResNet](results/rq2_binding_collusion/multiseed_exp5_resnet320_summary.csv) · [ViT](results/rq2_binding_collusion/multiseed_exp5_vit320_summary.csv). The older `multiseed_exp5_summary.csv` has 16 ResNet examples per seed and is excluded |
| Fig. 5b | Six configurations (Local, F2 and S with adjacency on/off) × nine scenarios × two depths (3, 5) × two module behaviors (cache, retry) × three seeds × eight reused class-0 inputs = 5,184. Each configuration–scenario pair has 96 submissions. OB is reverse-order signing (F2 and S each 0/192, pooled 0/384) | [Clause grid](results/rq2_binding_collusion/clause_grid_b5_r2/) · `B5_R2.md` and `b5_r2_results.json` |
| Table 5, collusion, Table 13 | Table 5 uses 5 × 64 trials per depth (3 only for the activation digest ablation, otherwise 3, 5, 10). Tables 5 and 13 sort existing identity-chain records after swapping hops 2 and 3. No re-signing occurs in that step. Collusion covers 324 groups on MLP, ResNet and sequence Transformer | [RQ2](results/rq2_binding_collusion/) · `multiseed_exp6_official_summary.csv`, `multiseed_exp7_kcollusion_patterns_summary.csv`, `baseline_c_mlp_n5.csv` except the oracle row, replaced by [the rerun](results/rq2_binding_collusion/recheck/oracle_mlp_n5.csv) |
| Fig. 6a,b | Original F2 and replicated S independent forward passes (C7), archived F2 float measurements (C6) | [RQ3](results/rq3_encoding_contract/) · `mixed_stack_b3_c7/`, `replication_20261225/s/b3_c7.json`, `within_cell_b3_c6/` |
| Table 6, Tables 11–12 | Shared CPU numerical grid, local drift and near-boundary diagnostics | [RQ3](results/rq3_encoding_contract/) · `multiseed_exp3_official_summary.csv`, `multiseed_exp3_official_theory_summary.csv`, `exp3_stress_bounded.csv`, `multiseed_exp3_same_bin_summary.csv`, `multiseed_exp3_near_boundary_summary.csv` |
| Fig. 7 and Table 7 | Current primary recursive implementation with INT8 digests. Seeded models, synthetic inputs, batch one. Separate proof generation and verification | [Paired runs](results/rq4_overhead_ops/generation_20261225/requests.csv) · [Seed means](results/rq4_overhead_ops/generation_20261225/by_seed.csv) · [Timing and sizes](results/rq4_overhead_ops/generation_20261225/summary.csv) |
| Table 8, ResNet | Trained ResNet, seven paired CPU arms including verification | [Observations and summary](results/rq4_overhead_ops/paired_contracts_20261225/) |
| Table 8, ViT | Validation-selected ViT, N=3 and N=5, four paired arms per depth with the same timer | [Checkpoint, selection, observations and summary](results/rq3_encoding_contract/vit_validation_20261225/) |
| Fig. 8 and Table 9 | Three TCP workers, FP32 tensors. Controller relays Base64 JSON. INT8 and FP16 specify the digest. Timing ends before final verification | [R023–R026](results/rq4_overhead_ops/m6_m5_real_chain_table.csv) · [Five-seed means and intervals](results/rq4_overhead_ops/m5_4070_multiseed_summary.csv) |
| Operations and Table 10 | ViT timings, local workers, component timings and a separate 16-session SNN check | [RQ4](results/rq4_overhead_ops/) · `multiseed_exp4_vit_summary.csv`, `exp4_vit_base_microbench_summary.csv`, `exp4_system_edges_summary.csv`, `m5_component_latency_summary.csv` · [SNN runner](experiments/m0_snn_method_c_smoke.py) |

R023 measures MLP/INT8 compatibility. R024 uses MLP/FP16. R025 uses Small-CNN/INT8. R026 repeats MLP/INT8 for traffic accounting. Five-seed mean increments before verification are 3.008, 2.278, 4.127 and 3.172 ms, with 160, 160, 40 and 160 total requests. The uploaded records support compatibility on the 4070 Ti SUPER, 4090D and DaVinci Mini CPU chain. Regenerating Fig. 8 only reads these records. New hardware trials require deployment-specific hosts and paths.

### Byte definitions and statistical conventions

| Quantity | N=3 | N=5 | N=10 | Scope |
| --- | ---: | ---: | ---: | --- |
| `delta_B_raw_bytes` | 384 | 640 | 1,280 | Four 32-byte fields per hop |
| `delta_B_protocol_bytes` | 1,058 | 1,720 | 3,377 | Final ASCII state and JSON record list |
| `P_serialized_bytes` | 1,098 | 1,760 | 3,417 | Protocol metadata plus 40 output bytes |

The primary timing grid has no TCP transport. Its three sizes are separate definitions. R023–R026 additionally measure application traffic in `delta_B_end_to_end_bytes` excluding TCP/IP headers. The release makes the primary multi-seed raw column explicit and adds the original 200-trial denominator to primary proxy rows. The historical single-run and ViT archives retain `delta_B_bytes` as a serialized metadata alias. New writers use explicit field names. Replotting reads the explicit columns.

Five-seed runs use 42, 52, 62, 72 and 82. The original three-host timing intervals are normal approximations with half-width $1.96s/\sqrt{5}$. A zero-event cell uses the one-sided 95% Clopper–Pearson reference $1-0.05^{1/n}$. Values are about 0.030%, 0.30%, 0.93%, 0.99%, 1.85%, 3.07% and 7.22% for 10,000, 1,000, 320, 300, 160, 96 and 40 trials. Repeated structural submissions do not yield independent population estimates.

### Fresh runs and historical runners

Most legacy runners write flat files under `results/`. The supplementary ViT proxy sweep writes into the RQ archive. Use a disposable checkout for that script. The intermediate-baseline runner defaults to `refine-logs/baseline-recheck/`. The reference-based proxy and topology grids predate the proof-verification API. Their original source files `exp1_strengthened_proxy.py` and `exp2_topology_executable.py` are historical records. The active `experiments/exp_multiseed_summary.py` reaggregates those archived rows, then runs fresh numerical and timing experiments. Use `scripts/measure_generation.py` for the current Table 7 with its balanced order, fixed CPU configuration and Student t intervals. Table 6 reports 5 × 64 trials separately per model, encoding and depth (3, 5, 10). The numerical stability table uses `experiments/exp3_multiseed.py` with 64 samples per seed on CPU. For the published injection grids the MLP and ResNet sample counts in `experiments/exp5_multiseed.py` are both 64 per seed and the ViT count in `experiments/exp5_vit_multiseed.py` is 64. Several legacy defaults are smaller. Historical script outputs and frozen observations remain distinct from the clean numerical reruns in this release.
