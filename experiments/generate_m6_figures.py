"""Generate M6-facing figures for Block 5, Block 6, and the current M5 real chain."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.artifacts import append_manifest, make_versioned_paths


RESULTS_DIR = Path("results")
FIG_DIR = RESULTS_DIR / "figures"


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _to_float(row: dict[str, str], key: str, default: float = 0.0) -> float:
    value = row.get(key, "")
    if value == "":
        return default
    return float(value)


def _setup_style() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "legend.fontsize": 10,
            "figure.titlesize": 14,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linestyle": "--",
        }
    )


def _save_figure(fig: plt.Figure, latest_name: str, description: str, manifest_entries: list[tuple[str, str, str, str, str]]) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    versioned_path, latest_path, _ = make_versioned_paths(FIG_DIR / latest_name)
    fig.tight_layout()
    fig.savefig(versioned_path, dpi=300, bbox_inches="tight")
    fig.savefig(latest_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    manifest_ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    manifest_entries.extend(
        [
            (manifest_ts, "/experiment-bridge", versioned_path.as_posix(), "results", description),
            (manifest_ts, "/experiment-bridge", latest_path.as_posix(), "results", "latest copy"),
        ]
    )


def plot_block5_air(manifest_entries: list[tuple[str, str, str, str, str]]) -> None:
    m3_rows = _read_csv(RESULTS_DIR / "multiseed_exp5_summary.csv")
    vit_rows = _read_csv(RESULTS_DIR / "multiseed_exp5_vit_summary.csv")
    m4_rows = [row for row in _read_csv(RESULTS_DIR / "multiseed_exp6_summary.csv") if row["run_id"] == "R019"]
    resnet_rows = [row for row in m3_rows if row["model"] == "resnet"]
    mlp_rows = [row for row in m3_rows if row["model"] == "mlp"]
    vit_only_rows = [row for row in vit_rows if row["model"] == "vit"]

    mlp_strengths = sorted({_to_float(row, "strength") for row in mlp_rows})
    baseline = np.array([_to_float(next(r for r in mlp_rows if abs(_to_float(r, "strength") - s) < 1e-12), "baseline_e_air_mean") for s in mlp_strengths])
    baseline_ci = np.array([_to_float(next(r for r in mlp_rows if abs(_to_float(r, "strength") - s) < 1e-12), "baseline_e_air_ci95") for s in mlp_strengths])
    method = np.array([_to_float(next(r for r in mlp_rows if abs(_to_float(r, "strength") - s) < 1e-12), "method_c_air_mean") for s in mlp_strengths])
    method_ci = np.array([_to_float(next(r for r in mlp_rows if abs(_to_float(r, "strength") - s) < 1e-12), "method_c_air_ci95") for s in mlp_strengths])
    wo_chain = np.array(
        [
            _to_float(
                next(
                    r
                    for r in m4_rows
                    if abs(float(r["condition"].split("strength=")[-1]) - s) < 1e-12
                ),
                "ablation_value_mean",
            )
            for s in mlp_strengths
        ]
    )
    wo_chain_ci = np.array(
        [
            _to_float(
                next(
                    r
                    for r in m4_rows
                    if abs(float(r["condition"].split("strength=")[-1]) - s) < 1e-12
                ),
                "ablation_value_ci95",
            )
            for s in mlp_strengths
        ]
    )

    target_hops = sorted({int(row["target_hop"]) for row in resnet_rows})
    resnet_strengths = sorted({_to_float(row, "strength") for row in resnet_rows})
    heatmap = np.zeros((len(target_hops), len(resnet_strengths)), dtype=np.float64)
    for i, hop in enumerate(target_hops):
        for j, strength in enumerate(resnet_strengths):
            row = next(
                r
                for r in resnet_rows
                if int(r["target_hop"]) == hop and abs(_to_float(r, "strength") - strength) < 1e-12
            )
            heatmap[i, j] = _to_float(row, "baseline_e_air_mean") - _to_float(row, "method_c_air_mean")

    vit_target_hops = sorted({int(row["target_hop"]) for row in vit_only_rows})
    vit_strengths = sorted({_to_float(row, "strength") for row in vit_only_rows})
    vit_heatmap = np.zeros((len(vit_target_hops), len(vit_strengths)), dtype=np.float64)
    for i, hop in enumerate(vit_target_hops):
        for j, strength in enumerate(vit_strengths):
            row = next(
                r
                for r in vit_only_rows
                if int(r["target_hop"]) == hop and abs(_to_float(r, "strength") - strength) < 1e-12
            )
            vit_heatmap[i, j] = _to_float(row, "baseline_e_air_mean") - _to_float(row, "method_c_air_mean")

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.8))
    palette = {"baseline": "#C24E1D", "wo_chain": "#C7A008", "method": "#0F766E"}

    axes[0].plot(mlp_strengths, baseline, marker="o", linewidth=2.2, color=palette["baseline"], label="Baseline E")
    axes[0].fill_between(mlp_strengths, baseline - baseline_ci, baseline + baseline_ci, color=palette["baseline"], alpha=0.12)
    axes[0].plot(mlp_strengths, wo_chain, marker="s", linewidth=2.2, color=palette["wo_chain"], label="w/o u_i/v_i")
    axes[0].fill_between(mlp_strengths, wo_chain - wo_chain_ci, wo_chain + wo_chain_ci, color=palette["wo_chain"], alpha=0.12)
    axes[0].plot(mlp_strengths, method, marker="^", linewidth=2.2, color=palette["method"], label="Method C")
    axes[0].fill_between(mlp_strengths, method - method_ci, method + method_ci, color=palette["method"], alpha=0.12)
    axes[0].set_xlabel("Injection Strength")
    axes[0].set_ylabel("AIR")
    axes[0].set_ylim(-0.02, 1.05)
    axes[0].set_title("MLP AIA Acceptance Surface (5 seeds)")
    axes[0].legend(loc="lower right")

    im = axes[1].imshow(heatmap, cmap="YlOrRd", vmin=0.0, vmax=1.0, aspect="auto")
    axes[1].set_xticks(np.arange(len(resnet_strengths)))
    axes[1].set_xticklabels([f"{s:.2f}" for s in resnet_strengths])
    axes[1].set_yticks(np.arange(len(target_hops)))
    axes[1].set_yticklabels([f"hop {hop}" for hop in target_hops])
    axes[1].set_xlabel("Injection Strength")
    axes[1].set_title("ResNet AIR Gap (5-seed mean)")
    for i in range(heatmap.shape[0]):
        for j in range(heatmap.shape[1]):
            axes[1].text(j, i, f"{heatmap[i, j]:.1f}", ha="center", va="center", fontsize=9)
    im_vit = axes[2].imshow(vit_heatmap, cmap="YlOrRd", vmin=0.0, vmax=1.0, aspect="auto")
    axes[2].set_xticks(np.arange(len(vit_strengths)))
    axes[2].set_xticklabels([f"{s:.2f}" for s in vit_strengths])
    axes[2].set_yticks(np.arange(len(vit_target_hops)))
    axes[2].set_yticklabels([f"hop {hop}" for hop in vit_target_hops])
    axes[2].set_xlabel("Injection Strength")
    axes[2].set_title("ViT AIR Gap (5-seed mean)")
    for i in range(vit_heatmap.shape[0]):
        for j in range(vit_heatmap.shape[1]):
            axes[2].text(j, i, f"{vit_heatmap[i, j]:.1f}", ha="center", va="center", fontsize=9)
    fig.colorbar(im_vit, ax=axes[1:], fraction=0.025, pad=0.02, label="AIR Gap")

    fig.suptitle("Block 5 / 6 Official Five-Seed Activation-Injection Evidence (ViT supplement included)")
    _save_figure(fig, "figure7_m3_block5_air.png", "M6 Block 5 activation-injection figure", manifest_entries)


def plot_block6_ablations(manifest_entries: list[tuple[str, str, str, str, str]]) -> None:
    exp6_rows = _read_csv(RESULTS_DIR / "multiseed_exp6_summary.csv")
    measurement_rows = [row for row in exp6_rows if row["run_id"] == "R017"]
    freshness_rows = [row for row in exp6_rows if row["run_id"] == "R018"]
    chain_state_rows = [row for row in exp6_rows if row["run_id"] == "R020"]
    signature_rows = [row for row in exp6_rows if row["run_id"] == "R021"]

    depths = sorted({int(row["N"]) for row in measurement_rows})
    x = np.arange(len(depths))
    width = 0.34
    colors = {"method": "#0F766E", "ablation": "#C24E1D"}

    measurement_method = np.array([_to_float(next(r for r in measurement_rows if int(r["N"]) == n), "method_c_value_mean") for n in depths])
    measurement_ablation = np.array([_to_float(next(r for r in measurement_rows if int(r["N"]) == n), "ablation_value_mean") for n in depths])
    measurement_method_ci = np.array([_to_float(next(r for r in measurement_rows if int(r["N"]) == n), "method_c_value_ci95") for n in depths])
    measurement_ablation_ci = np.array([_to_float(next(r for r in measurement_rows if int(r["N"]) == n), "ablation_value_ci95") for n in depths])
    freshness_method = np.array([_to_float(next(r for r in freshness_rows if int(r["N"]) == n), "method_c_value_mean") for n in depths])
    freshness_ablation = np.array([_to_float(next(r for r in freshness_rows if int(r["N"]) == n), "ablation_value_mean") for n in depths])
    freshness_method_ci = np.array([_to_float(next(r for r in freshness_rows if int(r["N"]) == n), "method_c_value_ci95") for n in depths])
    freshness_ablation_ci = np.array([_to_float(next(r for r in freshness_rows if int(r["N"]) == n), "ablation_value_ci95") for n in depths])
    chain_method = np.array([
        max(_to_float(r, "method_c_value_mean") for r in chain_state_rows if int(r["N"]) == n)
        for n in depths
    ])
    chain_ablation = np.array([
        max(_to_float(r, "ablation_value_mean") for r in chain_state_rows if int(r["N"]) == n)
        for n in depths
    ])
    chain_method_ci = np.array([
        max(_to_float(r, "method_c_value_ci95") for r in chain_state_rows if int(r["N"]) == n)
        for n in depths
    ])
    chain_ablation_ci = np.array([
        max(_to_float(r, "ablation_value_ci95") for r in chain_state_rows if int(r["N"]) == n)
        for n in depths
    ])
    signature_ratio = np.array([_to_float(next(r for r in signature_rows if int(r["N"]) == n), "extra_value_mean") for n in depths])
    signature_ratio_ci = np.array([_to_float(next(r for r in signature_rows if int(r["N"]) == n), "extra_value_ci95") for n in depths])

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.6))

    axes[0, 0].bar(x - width / 2, measurement_method, width=width, color=colors["method"], label="Method C", yerr=measurement_method_ci, capsize=3)
    axes[0, 0].bar(x + width / 2, measurement_ablation, width=width, color=colors["ablation"], label="w/o mu_i", yerr=measurement_ablation_ci, capsize=3)
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels([str(n) for n in depths])
    axes[0, 0].set_ylim(0.0, 1.05)
    axes[0, 0].set_title("Unauthorized-Shard FAR")
    axes[0, 0].set_ylabel("FAR")
    axes[0, 0].legend(loc="upper left")

    axes[0, 1].bar(x - width / 2, freshness_method, width=width, color=colors["method"], label="Method C", yerr=freshness_method_ci, capsize=3)
    axes[0, 1].bar(x + width / 2, freshness_ablation, width=width, color=colors["ablation"], label="w/o sid/nonce", yerr=freshness_ablation_ci, capsize=3)
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels([str(n) for n in depths])
    axes[0, 1].set_ylim(0.0, 1.05)
    axes[0, 1].set_title("Cross-Session Replay Acceptance")
    axes[0, 1].set_ylabel("Accept Rate")

    axes[1, 0].bar(x - width / 2, chain_method, width=width, color=colors["method"], label="Method C", yerr=chain_method_ci, capsize=3)
    axes[1, 0].bar(x + width / 2, chain_ablation, width=width, color=colors["ablation"], label="w/o z_i", yerr=chain_ablation_ci, capsize=3)
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels([str(n) for n in depths])
    axes[1, 0].set_ylim(0.0, 1.05)
    axes[1, 0].set_title("Reordered-Route FAR (worst covered attack)")
    axes[1, 0].set_ylabel("FAR")
    axes[1, 0].set_xlabel("Topology Depth N")

    axes[1, 1].plot(depths, signature_ratio, marker="o", linewidth=2.2, color="#1D4ED8")
    axes[1, 1].fill_between(depths, signature_ratio - signature_ratio_ci, signature_ratio + signature_ratio_ci, color="#1D4ED8", alpha=0.12)
    axes[1, 1].set_xticks(depths)
    axes[1, 1].set_ylim(1.45, 1.80)
    axes[1, 1].set_title("Signature-over-HMAC Latency Ratio")
    axes[1, 1].set_ylabel("ratio")
    axes[1, 1].set_xlabel("Topology Depth N")

    fig.suptitle("Block 6 Official Five-Seed Ablation Summary")
    _save_figure(fig, "figure8_m4_ablation_summary.png", "M6 Block 6 ablation summary figure", manifest_entries)


def plot_m5_real_chain(manifest_entries: list[tuple[str, str, str, str, str]]) -> None:
    rows = _read_csv(RESULTS_DIR / "m5_real_chain_real_rollup.csv")
    target_rows = [row for row in rows if row["run_id"] in {"R023", "R024", "R025", "R026"}]
    target_rows.sort(key=lambda row: row["run_id"])

    labels = [row["run_id"] for row in target_rows]
    delta_t = np.array([_to_float(row, "delta_T_ms") for row in target_rows], dtype=np.float64)
    qmatch = np.array([_to_float(row, "QMatch") for row in target_rows], dtype=np.float64)
    frr = np.array([_to_float(row, "FRR") for row in target_rows], dtype=np.float64)

    byte_rows = [row for row in target_rows if row["run_id"] in {"R023", "R024", "R026"}]
    byte_labels = [row["run_id"] for row in byte_rows]
    protocol = np.array([_to_float(row, "delta_B_protocol_bytes") for row in byte_rows], dtype=np.float64)
    network = np.array([_to_float(row, "network_stack_overhead_bytes") for row in byte_rows], dtype=np.float64)

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8))
    x = np.arange(len(labels))

    axes[0].bar(x, delta_t, color=["#0F766E", "#C24E1D", "#C7A008", "#1D4ED8"])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("delta_T (ms)")
    axes[0].set_title("Current Real-Chain Latency Delta")

    width = 0.34
    axes[1].bar(x - width / 2, qmatch, width=width, color="#0F766E", label="QMatch")
    axes[1].bar(x + width / 2, frr, width=width, color="#C24E1D", label="FRR")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_title("Acceptance Quality")
    axes[1].legend(loc="upper right")

    bx = np.arange(len(byte_labels))
    axes[2].bar(bx, protocol, color="#1D4ED8", label="protocol")
    axes[2].bar(bx, network, bottom=protocol, color="#94A3B8", label="network+marshalling")
    axes[2].set_xticks(bx)
    axes[2].set_xticklabels(byte_labels)
    axes[2].set_ylabel("delta_B_end_to_end (bytes)")
    axes[2].set_title("Byte Overhead Breakdown")
    axes[2].legend(loc="upper left")

    fig.suptitle("M5 Real Cross-Host Chain on Current Available Nodes")
    _save_figure(fig, "figure9_m5_real_chain.png", "M6 M5 real-chain summary figure", manifest_entries)


def main() -> None:
    manifest_entries: list[tuple[str, str, str, str, str]] = []
    _setup_style()
    plot_block5_air(manifest_entries)
    plot_block6_ablations(manifest_entries)
    plot_m5_real_chain(manifest_entries)
    append_manifest(manifest_entries)
    print(f"Saved M6 figures to {FIG_DIR.as_posix()}")


if __name__ == "__main__":
    main()
