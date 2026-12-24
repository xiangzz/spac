# Reproducibility Map

Mapping between every main evaluation table/figure in the manuscript, its archived artifact under `results/`, and the script that regenerates it.

## RQ1: Path Compliance & Route Tampering

| Paper Artifact | Archived Data File(s) | Runner / Generator |
| --- | --- | --- |
| Table (`tab:exp12`) | `results/rq1_path_compliance/multiseed_exp1_summary.csv`, `multiseed_exp1_vit_summary.csv`, `multiseed_exp2_summary.csv`, `multiseed_exp2_spotcheck_summary.csv`, `multiseed_exp2_vit_summary.csv` | `experiments/exp1_*.py`, `experiments/exp2_*.py` |
| Figure (`fig:exp12-delta`) | `results/rq1_path_compliance/multiseed_exp1_raw.csv` (MLP/ResNet-18), `exp1_vit_cifar10_full_raw.csv` (CIFAR-10 ViT) | `experiments/supplementary/run_exp1_vit_full.py`, `scripts/reproduce_all_figures.py` |

## RQ2: Binding Attribution & Collusion Robustness

| Paper Artifact | Archived Data File(s) | Runner / Generator |
| --- | --- | --- |
| Table (`tab:aia`) | `results/rq2_binding_collusion/multiseed_exp5_summary.csv`, `multiseed_exp5_resnet320_summary.csv`, `multiseed_exp5_vit320_summary.csv` | `experiments/exp5_*.py` |
| Figure (`fig:continuity`) | `multiseed_exp5_summary.csv`, `multiseed_exp5_vit320_summary.csv`, `clause_grid_b5_r2/B5_R2.md` | `scripts/reproduce_all_figures.py` |
| Clause-level grid (`5,184` submissions) | `results/rq2_binding_collusion/clause_grid_b5_r2/{B5_R2.md,b5_r2_results.json}` | `spac/tests/b5_r2_factor.py` |
| Table (`tab:ablation`) | `results/rq2_binding_collusion/multiseed_exp6_official_summary.csv` | `experiments/exp6_*.py` |
| `k`-collusion (`324` groups) | `results/rq2_binding_collusion/multiseed_exp7_kcollusion_patterns_summary.csv` | `experiments/exp7_kcollusion_multiseed.py` |
| Appendix Table (`tab:baselines_bc`) | `results/rq2_binding_collusion/baseline_c_mlp_n5.{csv,json}` | `experiments/supplementary/run_baseline_c_eval.py` |

## RQ3: Encoding Interoperability & Within-Cell Substitution

| Paper Artifact | Archived Data File(s) | Runner / Generator |
| --- | --- | --- |
| Table (`tab:quant`) | `results/rq3_encoding_contract/multiseed_exp3_official_summary.csv`, `exp3_quant_stability.csv` | `experiments/exp3_quant.py`, `experiments/exp3_multiseed.py` |
| Figure (`fig:encoding`) | `mixed_stack_b3_c7/b3_c7_results.json`, `within_cell_b3_c6/b3_c6_results.json` | `scripts/reproduce_all_figures.py` |
| SA-1/SA-2 diagnostics | `results/rq3_encoding_contract/multiseed_exp3_official_theory_summary.csv` | `experiments/exp3_multiseed.py` |
| Bounded stress test (v2, primary) | `results/rq3_encoding_contract/exp3_stress_bounded.csv`, `exp3_stress_bounded_bundle.json` | `experiments/exp3_stress_v2.py` |
| Unbounded stress test (v1, archival) | `results/rq3_encoding_contract/exp3_stress_theory.csv`, `exp3_stress_bundle.json` | `experiments/exp3_stress.py` |
| Mixed arithmetic stack (`b3_c7`) | `results/rq3_encoding_contract/mixed_stack_b3_c7/{B3_C7.md,b3_c7_results.json}` | `spac/tests/b3_c7_mixedstack.py` (uses `assets/checkpoints/resnet/cifar10_resnet.pt`) |
| Optimized within-cell substitution (`b3_c6`) | `results/rq3_encoding_contract/within_cell_b3_c6/{B3_C6.md,b3_c6_results.json}` | `spac/tests/b3_c6_same_encoding.py` (uses `assets/checkpoints/resnet/cifar10_resnet.pt`) |
| Full CIFAR-10 W1 accuracy gate | `results/rq3_encoding_contract/w1_gate/{B3_C5_W1GATE.md,b3_c5_w1gate_full_results.json}` | `spac/tests/b3_c5_w1gate.py` |
| Appendix Tables (`tab:appendix_same_bin`, `tab:appendix_near_boundary`) | `results/rq3_encoding_contract/multiseed_exp3_same_bin_summary.csv`, `multiseed_exp3_near_boundary_summary.csv` | `experiments/exp3_same_bin_attack.py`, `experiments/exp3_near_boundary.py` |

## RQ4: System Overhead, Ops & Extensions

| Paper Artifact | Archived Data File(s) | Runner / Generator |
| --- | --- | --- |
| Table (`tab:overhead`) | `results/rq4_overhead_ops/multiseed_exp4_summary.csv`, `exp4_overhead.csv`, `exp4_overhead_summary.json` | `experiments/exp4_overhead.py` |
| Overhead figure | `results/figures/figure_overhead.{pdf,png}` | `scripts/reproduce_all_figures.py` |
| ViT & ViT-base microbenchmark | `results/rq4_overhead_ops/multiseed_exp4_vit_summary.csv`, `exp4_vit_base_microbench_summary.csv` | `experiments/exp4_vit_multiseed.py`, `experiments/exp4_vit_base_microbench.py` |
| Concurrency / failure / route binding | `results/rq4_overhead_ops/exp4_system_edges_summary.csv` | `experiments/exp4_system_edges.py` |
| Cross-host chain (`tab:realchain`) & microbenchmark | `results/rq4_overhead_ops/m5_4070_multiseed_summary.csv`, `m5_component_latency_summary.csv`, `m6_m5_*.csv` | `experiments/m5_multiseed.py`, `experiments/m5_component_latency.py` |
| SNN-MLP prototype (`tab:snn_smoke_design`) | Inline 16-session table in Discussion | `experiments/m0_snn_method_c_smoke.py` |

Note: `results/rq4_overhead_ops/multiseed_exp4_summary.csv` stores raw cryptographic field bytes (`128 * N` B), whereas `exp4_overhead.csv` stores canonical JSON-serialized protocol metadata (`1,058 / 1,720 / 3,377` B) and total proof size (`1,098 / 1,760 / 3,417` B).
