"""Build M6 publication-oriented summary tables from the current experiment artifacts."""

from __future__ import annotations

import csv
from datetime import datetime
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.artifacts import append_manifest, write_versioned_csv, write_versioned_json


RESULTS_DIR = Path("results")


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _to_float(row: dict[str, str], key: str, default: float = 0.0) -> float:
    value = row.get(key, "")
    if value == "":
        return default
    return float(value)


def _pick_existing(paths: list[str]) -> str | None:
    for candidate in paths:
        if (RESULTS_DIR / candidate).exists():
            return candidate
    return None


def _choose_m5_source() -> dict[str, str]:
    multiseed = _pick_existing(["m5_4070_multiseed_summary.csv"])
    if multiseed is not None:
        return {
            "kind": "multiseed_4070",
            "source_file": f"results/{multiseed}",
            "seed_scope": "5 seeds",
            "status": "ready_5_seed",
            "coverage_note": "real cross-host 4070TiS -> 4090D -> davinci-mini-cpu chain now has official 5-seed coverage",
            "next_action": "state explicitly that DaVinci runtime remains CPU-side on the current board; NPU runtime recovery can remain future work",
        }
    real_4070 = _pick_existing(["m5_4070_real_chain_rollup.csv"])
    if real_4070 is not None:
        return {
            "kind": "single_seed_4070",
            "source_file": f"results/{real_4070}",
            "seed_scope": "single deployment snapshot",
            "status": "single_seed_only",
            "coverage_note": "best current evidence is the real cross-host 4070TiS -> 4090D -> davinci-mini-cpu chain, but it still lacks the required 5-seed export",
            "next_action": "run 5 seeds on the existing 4070TiS -> 4090D -> davinci-mini-cpu chain and aggregate with experiments/m5_multiseed.py",
        }
    fallback = _pick_existing(["m5_real_chain_real_rollup.csv"])
    if fallback is not None:
        return {
            "kind": "local_cpu_first_hop",
            "source_file": f"results/{fallback}",
            "seed_scope": "single deployment snapshot",
            "status": "platform_limited",
            "coverage_note": "real cross-host chain currently falls back to local-cpu -> 4090D -> davinci-mini-cpu rather than the prioritized 4070TiS first hop",
            "next_action": "re-run on the 4070TiS -> 4090D -> davinci-mini-cpu chain before using the result for the final paper-facing claim",
        }
    raise FileNotFoundError("No M5 source artifact found")


def _write_table(
    *,
    latest_name: str,
    rows: list[dict[str, object]],
    description: str,
    timestamp: str,
    manifest_entries: list[tuple[str, str, str, str]],
) -> tuple[Path, Path]:
    versioned, latest = write_versioned_csv(
        RESULTS_DIR / latest_name,
        rows,
        fieldnames=list(rows[0].keys()),
        timestamp=timestamp,
    )
    manifest_entries.extend(
        [
            (datetime.now().strftime("%Y-%m-%d %H:%M"), "/experiment-bridge", versioned.as_posix(), "results", description),
            (datetime.now().strftime("%Y-%m-%d %H:%M"), "/experiment-bridge", latest.as_posix(), "results", "latest copy"),
        ]
    )
    return versioned, latest


def build_seed_coverage_rows() -> list[dict[str, object]]:
    m5_source = _choose_m5_source()
    return [
        {
            "artifact_id": "B1_proxy_multimodel",
            "milestone": "M1",
            "run_ids": "R003-R006",
            "seed_scope": "5 seeds",
            "status": "ready_5_seed",
            "source_file": "results/multiseed_exp1_summary.csv",
            "coverage_note": "proxy-attack summary comes from a historical multimodel artifact; the manuscript now cites the MLP/ResNet rows here and the separate ViT supplement below",
            "next_action": "none",
        },
        {
            "artifact_id": "B2_topology_mlp",
            "milestone": "M1",
            "run_ids": "R007",
            "seed_scope": "5 seeds",
            "status": "ready_5_seed",
            "source_file": "results/multiseed_exp2_summary.csv",
            "coverage_note": "MLP topology tampering has official 5-seed coverage",
            "next_action": "none",
        },
        {
            "artifact_id": "B2_topology_resnet_spotcheck",
            "milestone": "M1",
            "run_ids": "R008-R009",
            "seed_scope": "5 seeds",
            "status": "ready_5_seed",
            "source_file": "results/multiseed_exp2_spotcheck_summary.csv",
            "coverage_note": "representative-depth ResNet spot-checks are the paper-facing rows from this historical artifact; the separate ViT spot-check below replaces the earlier synthetic transformer evidence",
            "next_action": "none",
        },
        {
            "artifact_id": "B1_proxy_vit",
            "milestone": "M1",
            "run_ids": "R006V",
            "seed_scope": "5 seeds",
            "status": "ready_5_seed",
            "source_file": "results/multiseed_exp1_vit_summary.csv",
            "coverage_note": "real ViT/CIFAR-10 proxy spot-check replaces the earlier legacy synthetic-transformer evidence",
            "next_action": "none",
        },
        {
            "artifact_id": "B2_topology_vit",
            "milestone": "M1",
            "run_ids": "R009V",
            "seed_scope": "5 seeds",
            "status": "ready_5_seed",
            "source_file": "results/multiseed_exp2_vit_summary.csv",
            "coverage_note": "real ViT/CIFAR-10 topology spot-check replaces the earlier legacy synthetic-transformer evidence",
            "next_action": "none",
        },
        {
            "artifact_id": "B3_quant_multimodel",
            "milestone": "M2",
            "run_ids": "R010-R011A",
            "seed_scope": "5 seeds",
            "status": "ready_5_seed",
            "source_file": "results/multiseed_exp3_summary.csv",
            "coverage_note": "official 5-seed summary now keeps model, depth, and encoding separated",
            "next_action": "none",
        },
        {
            "artifact_id": "B3_theory_alignment",
            "milestone": "M2",
            "run_ids": "R012",
            "seed_scope": "5 seeds",
            "status": "ready_5_seed",
            "source_file": "results/multiseed_exp3_theory_summary.csv",
            "coverage_note": "official 5-seed theory-alignment summary covers Bound_theory, delta_QMatch, SA-1, and SA-2",
            "next_action": "none",
        },
        {
            "artifact_id": "B4_overhead_multimodel",
            "milestone": "M2",
            "run_ids": "R013",
            "seed_scope": "5 seeds",
            "status": "ready_5_seed",
            "source_file": "results/multiseed_exp4_summary.csv",
            "coverage_note": "paper-facing overhead summary cites only the MLP/ResNet rows from this historical multimodel artifact",
            "next_action": "none",
        },
        {
            "artifact_id": "B5_cra_vs_method",
            "milestone": "M3",
            "run_ids": "R014-R016",
            "seed_scope": "5 seeds",
            "status": "ready_5_seed",
            "source_file": "results/multiseed_exp5_smoke_summary.csv; results/multiseed_exp5_summary.csv",
            "coverage_note": "official 5-seed CRA-vs-Method-C summary now covers the MLP and ResNet activation-injection grids",
            "next_action": "none",
        },
        {
            "artifact_id": "B5_vit_aia",
            "milestone": "M3",
            "run_ids": "R016V",
            "seed_scope": "5 seeds",
            "status": "ready_5_seed",
            "source_file": "results/multiseed_exp5_vit_summary.csv",
            "coverage_note": "real ViT/CIFAR-10 activation-injection spot-check replaces the earlier legacy synthetic-transformer evidence",
            "next_action": "none",
        },
        {
            "artifact_id": "B6_ablations",
            "milestone": "M4",
            "run_ids": "R017-R021",
            "seed_scope": "5 seeds",
            "status": "ready_5_seed",
            "source_file": "results/multiseed_exp6_summary.csv",
            "coverage_note": "official 5-seed summary now covers all five planned Block 6 ablation variants",
            "next_action": "none",
        },
        {
            "artifact_id": "B3B_B4B_real_chain",
            "milestone": "M5",
            "run_ids": "R022-R026",
            "seed_scope": m5_source["seed_scope"],
            "status": m5_source["status"],
            "source_file": m5_source["source_file"],
            "coverage_note": m5_source["coverage_note"],
            "next_action": m5_source["next_action"],
        },
    ]


def build_main_claim_rows() -> list[dict[str, object]]:
    claim_rows: list[dict[str, object]] = []
    m5_source = _choose_m5_source()

    exp1_rows = _read_csv(RESULTS_DIR / "multiseed_exp1_summary.csv")
    for model in ("mlp", "resnet"):
        row = next(
            r
            for r in exp1_rows
            if r["model"] == model
            and int(r["N"]) == 10
            and r["attack"] == "single_machine_full_model"
            and abs(_to_float(r, "delta") - 1e-3) < 1e-12
        )
        claim_rows.append(
            {
                "claim_id": "B1_strong_proxy",
                "block": "Block 1",
                "scope": f"{model}, N=10, delta=1e-3, single_machine_full_model",
                "metric": "ASR_Baseline_A / FAR_Method_C",
                "value": f"{_to_float(row, 'ASR_Baseline_A_mean'):.6f} / {_to_float(row, 'FAR_Method_C_mean'):.6f}",
                "seed_scope": row["n_seeds"],
                "source_file": "results/multiseed_exp1_summary.csv",
                "note": "strong attacker bypasses Baseline A while Method C stays at FAR=0",
            }
        )

    exp2_rows = _read_csv(RESULTS_DIR / "multiseed_exp2_summary.csv")
    claim_rows.append(
        {
            "claim_id": "B2_topology_binding",
            "block": "Block 2",
            "scope": "MLP topology tampering, N=3/5/10, 5-seed summary",
            "metric": "max FAR_Method_C_mean",
            "value": f"{max(_to_float(r, 'FAR_Method_C_mean') for r in exp2_rows):.6f}",
            "seed_scope": "5",
            "source_file": "results/multiseed_exp2_summary.csv",
            "note": "all observed topology tampering FAR values remain zero on the covered MLP grid",
        }
    )
    exp2_spotcheck_rows = _read_csv(RESULTS_DIR / "multiseed_exp2_spotcheck_summary.csv")
    exp2_resnet_rows = [r for r in exp2_spotcheck_rows if r["model"] == "resnet"]
    claim_rows.append(
        {
            "claim_id": "B2_topology_resnet_spotcheck",
            "block": "Block 2",
            "scope": "ResNet representative depth N=5, 5-seed spot-check",
            "metric": "max FAR_Method_C_mean",
            "value": f"{max(_to_float(r, 'FAR_Method_C_mean') for r in exp2_resnet_rows):.6f}",
            "seed_scope": str(max(int(r["n_seeds"]) for r in exp2_resnet_rows)),
            "source_file": "results/multiseed_exp2_spotcheck_summary.csv",
                "note": "paper-facing ResNet representative-depth topology tampering spot-check also stays at FAR=0; the earlier synthetic-transformer rows are archival only",
        }
    )
    if (RESULTS_DIR / "multiseed_exp1_vit_summary.csv").exists():
        vit_exp1_rows = _read_csv(RESULTS_DIR / "multiseed_exp1_vit_summary.csv")
        vit_row = next(
            r
            for r in vit_exp1_rows
            if r["model"] == "vit"
            and int(r["N"]) == 10
            and r["attack"] == "single_machine_full_model"
            and abs(_to_float(r, "delta") - 1e-3) < 1e-12
        )
        claim_rows.append(
            {
                "claim_id": "B1_vit_proxy_spotcheck",
                "block": "Block 1",
                "scope": "vit, N=10, delta=1e-3, single_machine_full_model",
                "metric": "ASR_Baseline_A / FAR_Method_C",
                "value": f"{_to_float(vit_row, 'ASR_Baseline_A_mean'):.6f} / {_to_float(vit_row, 'FAR_Method_C_mean'):.6f}",
                "seed_scope": vit_row["n_seeds"],
                "source_file": "results/multiseed_exp1_vit_summary.csv",
                "note": "real ViT/CIFAR-10 supplement preserves the strong-proxy qualitative gap without relying on the earlier legacy synthetic-transformer evidence",
            }
        )
    if (RESULTS_DIR / "multiseed_exp2_vit_summary.csv").exists():
        vit_exp2_rows = _read_csv(RESULTS_DIR / "multiseed_exp2_vit_summary.csv")
        claim_rows.append(
            {
                "claim_id": "B2_vit_topology_spotcheck",
                "block": "Block 2",
                "scope": "vit representative depth N=5, 5-seed spot-check",
                "metric": "max FAR_Method_C_mean",
                "value": f"{max(_to_float(r, 'FAR_Method_C_mean') for r in vit_exp2_rows):.6f}",
                "seed_scope": str(max(int(r["n_seeds"]) for r in vit_exp2_rows)),
            "source_file": "results/multiseed_exp2_vit_summary.csv",
            "note": "real ViT/CIFAR-10 topology tampering spot-check also stays at FAR=0",
        }
    )

    exp3_rows = _read_csv(RESULTS_DIR / "multiseed_exp3_summary.csv")
    exp3_theory_rows = _read_csv(RESULTS_DIR / "multiseed_exp3_theory_summary.csv")
    claim_rows.append(
        {
            "claim_id": "B3_quant_stability",
            "block": "Block 3A",
            "scope": "official 5-seed 4x4090D summary, all src/models/depths/encodings",
            "metric": "min QMatch_mean / max FRR_mean / max |delta_QMatch_mean|",
            "value": (
                f"{min(_to_float(r, 'QMatch_mean') for r in exp3_rows):.6f} / "
                f"{max(_to_float(r, 'FRR_mean') for r in exp3_rows):.6f} / "
                f"{max(abs(_to_float(r, 'delta_QMatch_mean')) for r in exp3_theory_rows):.6f}"
            ),
            "seed_scope": "5",
            "source_file": "results/multiseed_exp3_summary.csv; results/multiseed_exp3_theory_summary.csv",
            "note": "official 5-seed export now supports the controlled-environment quantization claim without collapsing the model dimension",
        }
    )

    exp4_rows = _read_csv(RESULTS_DIR / "multiseed_exp4_summary.csv")
    claim_rows.append(
        {
            "claim_id": "B4_overhead",
            "block": "Block 4A",
            "scope": "5-seed overhead summary across paper-facing MLP/ResNet rows",
            "metric": "max delta_T_ms_mean / max delta_B_raw_bytes_mean",
            "value": (
                f"{max(_to_float(r, 'delta_T_ms_mean') for r in exp4_rows if r['model'] in {'mlp', 'resnet'}):.6f} / "
                f"{max(_to_float(r, 'delta_B_raw_bytes_mean') for r in exp4_rows if r['model'] in {'mlp', 'resnet'}):.2f}"
            ),
            "seed_scope": "5",
            "source_file": "results/multiseed_exp4_summary.csv",
            "note": "latency overhead stays in the low-millisecond range on the paper-facing MLP/ResNet grid",
        }
    )

    m3_rows = _read_csv(RESULTS_DIR / "multiseed_exp5_summary.csv")
    claim_rows.append(
        {
            "claim_id": "B5_aia_gap",
            "block": "Block 5",
            "scope": "official 5-seed MLP + ResNet AIA cells",
            "metric": "min BaselineE AIR / max MethodC AIR",
            "value": (
                f"{min(_to_float(r, 'baseline_e_air_mean') for r in m3_rows):.6f} / "
                f"{max(_to_float(r, 'method_c_air_mean') for r in m3_rows):.6f}"
            ),
            "seed_scope": str(max(int(row["n_seeds"]) for row in m3_rows)),
            "source_file": "results/multiseed_exp5_summary.csv",
            "note": "official 5-seed AIA export preserves the clean CRA-vs-Method-C separation on the covered grid",
        }
    )
    if (RESULTS_DIR / "multiseed_exp5_vit_summary.csv").exists():
        vit_m3_rows = _read_csv(RESULTS_DIR / "multiseed_exp5_vit_summary.csv")
        claim_rows.append(
            {
                "claim_id": "B5_vit_aia_gap",
                "block": "Block 5",
                "scope": "official 5-seed ViT/CIFAR-10 AIA spot-check cells",
                "metric": "min BaselineE AIR / max MethodC AIR",
                "value": (
                    f"{min(_to_float(r, 'baseline_e_air_mean') for r in vit_m3_rows):.6f} / "
                    f"{max(_to_float(r, 'method_c_air_mean') for r in vit_m3_rows):.6f}"
                ),
                "seed_scope": str(max(int(row["n_seeds"]) for row in vit_m3_rows)),
                "source_file": "results/multiseed_exp5_vit_summary.csv",
                "note": "real ViT/CIFAR-10 supplement preserves the CRA-vs-Method-C separation without relying on the earlier legacy synthetic-transformer evidence",
            }
        )

    exp6_rows = _read_csv(RESULTS_DIR / "multiseed_exp6_summary.csv")
    measurement_rows = [row for row in exp6_rows if row["run_id"] == "R017"]
    freshness_rows = [row for row in exp6_rows if row["run_id"] == "R018"]
    activation_chain_rows = [row for row in exp6_rows if row["run_id"] == "R019"]
    chain_state_rows = [row for row in exp6_rows if row["run_id"] == "R020"]
    signature_rows = [row for row in exp6_rows if row["run_id"] == "R021"]
    claim_rows.extend(
        [
            {
                "claim_id": "B6_no_measurement",
                "block": "Block 6",
                "scope": "MLP N=3/5/10 inject_params",
                "metric": "max MethodC FAR / min w/o mu_i FAR",
                "value": (
                    f"{max(_to_float(r, 'method_c_value_mean') for r in measurement_rows):.6f} / "
                    f"{min(_to_float(r, 'ablation_value_mean') for r in measurement_rows):.6f}"
                ),
                "seed_scope": str(max(int(r["n_seeds"]) for r in measurement_rows)),
                "source_file": "results/multiseed_exp6_summary.csv",
                "note": "removing measurement binding restores unauthorized-shard acceptance",
            },
            {
                "claim_id": "B6_no_freshness",
                "block": "Block 6",
                "scope": "MLP N=3/5/10 cross-session replay",
                "metric": "max MethodC replay / min w/o sid replay",
                "value": (
                    f"{max(_to_float(r, 'method_c_value_mean') for r in freshness_rows):.6f} / "
                    f"{min(_to_float(r, 'ablation_value_mean') for r in freshness_rows):.6f}"
                ),
                "seed_scope": str(max(int(r["n_seeds"]) for r in freshness_rows)),
                "source_file": "results/multiseed_exp6_summary.csv",
                "note": "removing sid/nonce freshness restores replay acceptance",
            },
            {
                "claim_id": "B6_no_activation_chain",
                "block": "Block 6",
                "scope": "MLP N=3 target_hop=2 strength sweep",
                "metric": "min BaselineE AIR / min w/o chain AIR / max MethodC AIR",
                "value": (
                    f"{min(_to_float(r, 'baseline_e_value_mean') for r in activation_chain_rows):.6f} / "
                    f"{min(_to_float(r, 'ablation_value_mean') for r in activation_chain_rows):.6f} / "
                    f"{max(_to_float(r, 'method_c_value_mean') for r in activation_chain_rows):.6f}"
                ),
                "seed_scope": str(max(int(r["n_seeds"]) for r in activation_chain_rows)),
                "source_file": "results/multiseed_exp6_summary.csv",
                "note": "removing the activation chain collapses back to the CRA-like acceptance surface",
            },
            {
                "claim_id": "B6_no_chain_state",
                "block": "Block 6",
                "scope": "identity-compatible reordered-route attacks, N=3/5/10",
                "metric": "max MethodC FAR / min w/o z_i FAR",
                "value": (
                    f"{max(_to_float(r, 'method_c_value_mean') for r in chain_state_rows):.6f} / "
                    f"{min(_to_float(r, 'ablation_value_mean') for r in chain_state_rows):.6f}"
                ),
                "seed_scope": str(max(int(r["n_seeds"]) for r in chain_state_rows)),
                "source_file": "results/multiseed_exp6_summary.csv",
                "note": "removing recursive chain-state binding restores reordered-route acceptance",
            },
            {
                "claim_id": "B6_signature_mode",
                "block": "Block 6",
                "scope": "MLP N=3/5/10 honest overhead",
                "metric": "signature_over_hmac_ratio range",
                "value": (
                    f"{min(_to_float(r, 'extra_value_mean') for r in signature_rows):.6f} - "
                    f"{max(_to_float(r, 'extra_value_mean') for r in signature_rows):.6f}"
                ),
                "seed_scope": str(max(int(r["n_seeds"]) for r in signature_rows)),
                "source_file": "results/multiseed_exp6_summary.csv",
                "note": "Ed25519 preserves acceptance but adds a clear latency multiplier over HMAC",
            },
        ]
    )

    if m5_source["kind"] == "multiseed_4070":
        m5_rows = _read_csv(RESULTS_DIR / "m5_4070_multiseed_summary.csv")
        r023_row = next(row for row in m5_rows if row["run_id"] == "R023")
        r024_row = next(row for row in m5_rows if row["run_id"] == "R024")
        claim_rows.append(
            {
                "claim_id": "B3B_real_chain_multiseed",
                "block": "Block 3B",
                "scope": "4070TiS -> 4090D -> davinci-mini-cpu real chain, official 5-seed INT8/FP16 comparison",
                "metric": "R023 QMatch_mean / max(R023,R024) FRR_mean",
                "value": (
                    f"{_to_float(r023_row, 'QMatch_mean'):.6f} / "
                    f"{max(_to_float(r023_row, 'FRR_mean'), _to_float(r024_row, 'FRR_mean')):.6f}"
                ),
                "seed_scope": r023_row["n_seeds"],
                "source_file": "results/m5_4070_multiseed_summary.csv",
                "note": "the current paper-safe real-chain claim is stable heterogeneous matching on 4070TiS -> 4090D -> davinci-mini-cpu; FP16 is also stable, so the INT8-vs-FP16 claim should be phrased conservatively",
            }
        )
    else:
        m5_rows = _read_csv(RESULTS_DIR / Path(m5_source["source_file"]).name)
        r023_row = next(row for row in m5_rows if row["run_id"] == "R023")
        r024_row = next(row for row in m5_rows if row["run_id"] == "R024")
        claim_rows.append(
            {
                "claim_id": "B3B_real_chain_snapshot",
                "block": "Block 3B",
                "scope": "current real-chain snapshot",
                "metric": "R023 QMatch / max(R023,R024) FRR",
                "value": (
                    f"{_to_float(r023_row, 'QMatch'):.6f} / "
                    f"{max(_to_float(r023_row, 'FRR'), _to_float(r024_row, 'FRR')):.6f}"
                ),
                "seed_scope": m5_source["seed_scope"],
                "source_file": m5_source["source_file"],
                "note": "the current real-chain result is still a snapshot and should be upgraded to 5 seeds before becoming the final theorem-facing claim",
            }
        )

    if (RESULTS_DIR / "m5_component_latency_summary.csv").exists():
        component_rows = _read_csv(RESULTS_DIR / "m5_component_latency_summary.csv")
        claim_rows.append(
            {
                "claim_id": "B4B_component_latency",
                "block": "Block 4B",
                "scope": "direct protocol microbenchmark on representative M5 paths",
                "metric": "max protocol_total_median_ms / max hmac_median_ms",
                "value": (
                    f"{max(_to_float(r, 'protocol_total_median_ms') for r in component_rows):.6f} / "
                    f"{max(_to_float(r, 'hmac_median_ms') for r in component_rows):.6f}"
                ),
                "seed_scope": "100-iteration medians",
                "source_file": "results/m5_component_latency_summary.csv",
                "note": "this direct component timing replaces the noisy end-to-end real-chain delta_T measurement for paper-facing overhead claims",
            }
        )
    elif m5_source["kind"] != "multiseed_4070":
        r026_row = next(row for row in m5_rows if row["run_id"] == "R026")
        claim_rows.append(
            {
                "claim_id": "B4B_real_chain_snapshot",
                "block": "Block 4B",
                "scope": "current real-chain snapshot",
                "metric": "R026 delta_B_protocol / delta_B_end_to_end",
                "value": (
                    f"{_to_float(r026_row, 'delta_B_protocol_bytes'):.2f} / "
                    f"{_to_float(r026_row, 'delta_B_end_to_end_bytes'):.2f}"
                ),
                "seed_scope": m5_source["seed_scope"],
                "source_file": m5_source["source_file"],
                "note": "end-to-end delta_T remains too noisy here, so only byte overhead should be cited until component timing is available",
            }
        )

    return claim_rows


def build_block5_air_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for row in _read_csv(RESULTS_DIR / "multiseed_exp5_summary.csv"):
        rows.append(
            {
                "run_id": row["run_id"],
                "model": row["model"],
                "N": int(row["N"]),
                "target_hop": int(row["target_hop"]),
                "strength": _to_float(row, "strength"),
                "baseline_e_air": _to_float(row, "baseline_e_air_mean"),
                "baseline_e_air_ci95": _to_float(row, "baseline_e_air_ci95"),
                "method_c_air": _to_float(row, "method_c_air_mean"),
                "method_c_air_ci95": _to_float(row, "method_c_air_ci95"),
                "injection_l2_mean": _to_float(row, "injection_l2_mean"),
                "output_shift_l2_mean": _to_float(row, "output_shift_l2_mean"),
                "alternate_gap_l2_mean": _to_float(row, "alternate_gap_l2_mean"),
                "seeds_covered": int(row["n_seeds"]),
                "source_file": "results/multiseed_exp5_summary.csv",
                "note": "official 5-seed Block 5 row; AIR values are seed means and CI95 is reported separately",
            }
        )
    if (RESULTS_DIR / "multiseed_exp5_vit_summary.csv").exists():
        for row in _read_csv(RESULTS_DIR / "multiseed_exp5_vit_summary.csv"):
            rows.append(
                {
                    "run_id": row["run_id"],
                    "model": row["model"],
                    "N": int(row["N"]),
                    "target_hop": int(row["target_hop"]),
                    "strength": _to_float(row, "strength"),
                    "baseline_e_air": _to_float(row, "baseline_e_air_mean"),
                    "baseline_e_air_ci95": _to_float(row, "baseline_e_air_ci95"),
                    "method_c_air": _to_float(row, "method_c_air_mean"),
                    "method_c_air_ci95": _to_float(row, "method_c_air_ci95"),
                    "injection_l2_mean": _to_float(row, "injection_l2_mean"),
                    "output_shift_l2_mean": _to_float(row, "output_shift_l2_mean"),
                    "alternate_gap_l2_mean": _to_float(row, "alternate_gap_l2_mean"),
                    "seeds_covered": int(row["n_seeds"]),
                    "source_file": "results/multiseed_exp5_vit_summary.csv",
                    "note": "official 5-seed ViT/CIFAR-10 Block 5 row; AIR values are seed means and CI95 is reported separately",
                }
            )
    return rows


def build_block6_ablation_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for row in _read_csv(RESULTS_DIR / "multiseed_exp6_summary.csv"):
        note = "official 5-seed remote ablation row"
        if row["run_id"] == "R018":
            note = "extra_value stores sid_changed_rate"
        elif row["run_id"] == "R019":
            note = "extra_value stores injection_l2_mean"
        elif row["run_id"] == "R020":
            note = "controlled identity-compatible chain-state ablation"
        elif row["run_id"] == "R021":
            note = "method_c_value stores HMAC delta_T, ablation_value stores signature delta_T, extra_value stores signature_over_hmac_ratio"

        rows.append(
            {
                "run_id": row["run_id"],
                "variant": row["variant"],
                "model": row["model"],
                "N": int(row["N"]),
                "condition": row["condition"],
                "metric": row["metric"],
                "baseline_e_value": row["baseline_e_value_mean"],
                "baseline_e_ci95": row["baseline_e_value_ci95"],
                "method_c_value": row["method_c_value_mean"],
                "method_c_ci95": row["method_c_value_ci95"],
                "ablation_value": row["ablation_value_mean"],
                "ablation_ci95": row["ablation_value_ci95"],
                "extra_key": row["extra_key"],
                "extra_value": row["extra_value_mean"],
                "extra_ci95": row["extra_value_ci95"],
                "seeds_covered": int(row["n_seeds"]),
                "source_file": "results/multiseed_exp6_summary.csv",
                "note": note,
            }
        )

    return rows


def build_m5_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    m5_source = _choose_m5_source()
    if m5_source["kind"] == "multiseed_4070":
        for row in _read_csv(RESULTS_DIR / "m5_4070_multiseed_summary.csv"):
            rows.append(
                {
                    "run_id": row["run_id"],
                    "purpose": row["purpose"],
                    "model": row["model"],
                    "encoding": row["encoding"],
                    "num_samples": int(round(_to_float(row, "num_samples_mean"))),
                    "accept_rate": _to_float(row, "accept_rate_mean"),
                    "QMatch": _to_float(row, "QMatch_mean"),
                    "FRR": _to_float(row, "FRR_mean"),
                    "delta_T_ms": _to_float(row, "delta_T_ms_mean"),
                    "delta_B_protocol_bytes": _to_float(row, "delta_B_protocol_bytes_mean"),
                    "delta_B_end_to_end_bytes": _to_float(row, "delta_B_end_to_end_bytes_mean"),
                    "network_stack_overhead_bytes": _to_float(row, "network_stack_overhead_bytes_mean"),
                    "P_serialized_bytes": _to_float(row, "P_serialized_bytes_mean"),
                    "worker_chain": row["worker_chain"],
                    "seeds_covered": row["n_seeds"],
                    "status_note": row["status_note"],
                    "source_file": "results/m5_4070_multiseed_summary.csv",
                }
            )
    else:
        source_name = Path(m5_source["source_file"]).name
        for row in _read_csv(RESULTS_DIR / source_name):
            rows.append(
                {
                    "run_id": row["run_id"],
                    "purpose": row["purpose"],
                    "model": row["model"],
                    "encoding": row["encoding"],
                    "num_samples": int(row["num_samples"]),
                    "accept_rate": _to_float(row, "accept_rate"),
                    "QMatch": _to_float(row, "QMatch"),
                    "FRR": _to_float(row, "FRR"),
                    "delta_T_ms": _to_float(row, "delta_T_ms"),
                    "delta_B_protocol_bytes": _to_float(row, "delta_B_protocol_bytes"),
                    "delta_B_end_to_end_bytes": _to_float(row, "delta_B_end_to_end_bytes"),
                    "network_stack_overhead_bytes": _to_float(row, "network_stack_overhead_bytes"),
                    "P_serialized_bytes": _to_float(row, "P_serialized_bytes"),
                    "worker_chain": row["worker_chain"],
                    "seeds_covered": m5_source["seed_scope"],
                    "status_note": row["status_note"],
                    "source_file": m5_source["source_file"],
                }
            )
    return rows


def build_m5_component_rows() -> list[dict[str, object]]:
    if not (RESULTS_DIR / "m5_component_latency_summary.csv").exists():
        return []
    rows: list[dict[str, object]] = []
    for row in _read_csv(RESULTS_DIR / "m5_component_latency_summary.csv"):
        rows.append(
            {
                "run_id": row["run_id"],
                "model": row["model"],
                "encoding": row["encoding"],
                "hop_index": int(row["hop_index"]),
                "activation_shape_in": row["activation_shape_in"],
                "activation_shape_out": row["activation_shape_out"],
                "encode_only_median_ms": _to_float(row, "encode_only_median_ms"),
                "digest_median_ms": _to_float(row, "digest_median_ms"),
                "message_build_median_ms": _to_float(row, "message_build_median_ms"),
                "hmac_median_ms": _to_float(row, "hmac_median_ms"),
                "chain_state_median_ms": _to_float(row, "chain_state_median_ms"),
                "protocol_total_median_ms": _to_float(row, "protocol_total_median_ms"),
                "source_file": "results/m5_component_latency_summary.csv",
                "note": row["notes"],
            }
        )
    return rows


def main() -> None:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    manifest_entries: list[tuple[str, str, str, str]] = []

    coverage_rows = build_seed_coverage_rows()
    claims_rows = build_main_claim_rows()
    block5_rows = build_block5_air_rows()
    block6_rows = build_block6_ablation_rows()
    m5_rows = build_m5_rows()
    m5_component_rows = build_m5_component_rows()

    outputs = {
        "coverage": _write_table(
            latest_name="m6_seed_coverage_audit.csv",
            rows=coverage_rows,
            description="M6 seed-coverage audit table",
            timestamp=timestamp,
            manifest_entries=manifest_entries,
        )[1].as_posix(),
        "claims": _write_table(
            latest_name="m6_main_claims_table.csv",
            rows=claims_rows,
            description="M6 main-claims summary table",
            timestamp=timestamp,
            manifest_entries=manifest_entries,
        )[1].as_posix(),
        "block5": _write_table(
            latest_name="m6_block5_air_table.csv",
            rows=block5_rows,
            description="M6 Block 5 CRA-vs-Method-C AIR table",
            timestamp=timestamp,
            manifest_entries=manifest_entries,
        )[1].as_posix(),
        "block6": _write_table(
            latest_name="m6_block6_ablation_table.csv",
            rows=block6_rows,
            description="M6 Block 6 ablation comparison table",
            timestamp=timestamp,
            manifest_entries=manifest_entries,
        )[1].as_posix(),
        "m5": _write_table(
            latest_name="m6_m5_real_chain_table.csv",
            rows=m5_rows,
            description="M6 real-chain summary table",
            timestamp=timestamp,
            manifest_entries=manifest_entries,
        )[1].as_posix(),
    }
    if m5_component_rows:
        outputs["m5_component"] = _write_table(
            latest_name="m6_m5_component_latency_table.csv",
            rows=m5_component_rows,
            description="M6 M5 component-latency summary table",
            timestamp=timestamp,
            manifest_entries=manifest_entries,
        )[1].as_posix()

    bundle = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "status": "M6 complete with prioritized M5 follow-up tracking",
        "ready_5_seed_artifacts": [
            "B1 proxy mult-model summary",
            "B1 ViT proxy spot-check summary",
            "B2 topology MLP summary",
            "B2 topology ResNet representative-depth spot-check summary",
            "B2 topology ViT spot-check summary",
            "B3 quantization + theory summary",
            "B4 overhead MLP/ResNet summary",
            "B5 CRA/AIA summary",
            "B5 ViT/CIFAR-10 AIA spot-check summary",
            "B6 ablation summary",
        ],
        "partial_or_single_seed_artifacts": [
            "M5 real chain",
        ],
        "tables": outputs,
        "source_files": [
            "results/multiseed_exp1_summary.csv",
            "results/multiseed_exp1_vit_summary.csv",
            "results/multiseed_exp2_summary.csv",
            "results/multiseed_exp2_spotcheck_summary.csv",
            "results/multiseed_exp2_vit_summary.csv",
            "results/multiseed_exp3_summary.csv",
            "results/multiseed_exp3_theory_summary.csv",
            "results/multiseed_exp4_summary.csv",
            "results/multiseed_exp5_smoke_summary.csv",
            "results/multiseed_exp5_summary.csv",
            "results/multiseed_exp5_vit_summary.csv",
            "results/multiseed_exp6_summary.csv",
            _choose_m5_source()["source_file"],
        ],
    }
    if (RESULTS_DIR / "m5_component_latency_summary.csv").exists():
        bundle["source_files"].append("results/m5_component_latency_summary.csv")

    json_versioned, json_latest = write_versioned_json(
        RESULTS_DIR / "m6_publication_bundle.json",
        bundle,
        timestamp=timestamp,
    )
    manifest_entries.extend(
        [
            (
                datetime.now().strftime("%Y-%m-%d %H:%M"),
                "/experiment-bridge",
                json_versioned.as_posix(),
                "results",
                "M6 publication bundle JSON",
            ),
            (
                datetime.now().strftime("%Y-%m-%d %H:%M"),
                "/experiment-bridge",
                json_latest.as_posix(),
                "results",
                "latest copy",
            ),
        ]
    )

    append_manifest(manifest_entries)

    print("Generated M6 summary tables:")
    for label, path in outputs.items():
        print(f"  {label}: {path}")
    print(f"  bundle: {json_latest.as_posix()}")


if __name__ == "__main__":
    main()
