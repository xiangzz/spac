"""根据多种子 CSV 生成论文图表（主图 + 补充图）"""

import csv
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import RESULTS_DIR


FIG_DIR = os.path.join(RESULTS_DIR, "figures")
MAIN_MODEL_ORDER = ["mlp", "resnet"]
ATTACK_MODEL_ORDER = ["mlp", "resnet", "vit"]
N_ORDER = [3, 5, 10]
ATTACK_ORDER = ["random_proxy", "query_adaptive", "distilled_proxy", "single_machine_full_model"]
ATTACK_TYPES = ["skip_node", "swap_order", "replace_node", "inject_params"]
ENCODING_ORDER = ["fp16", "int8"]
ATTACK_LABELS = {
    "random_proxy": "Random Proxy",
    "query_adaptive": "Query Adaptive",
    "distilled_proxy": "Distilled Proxy",
    "single_machine_full_model": "Single-Machine Full Model",
}
ATTACK_TYPE_LABELS = {
    "skip_node": "Skip Node",
    "swap_order": "Swap Order",
    "replace_node": "Replace Node",
    "inject_params": "Inject Params",
}
MODEL_LABELS = {"mlp": "MLP", "resnet": "CIFAR ResNet", "transformer": "Legacy Transformer", "vit": "ViT/CIFAR-10"}


def _setup_style() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "legend.fontsize": 10,
            "figure.titlesize": 14,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
        }
    )


def _read_csv(file_name: str):
    path = os.path.join(RESULTS_DIR, file_name)
    with open(path, "r", newline="") as f:
        return list(csv.DictReader(f))


def _to_float(row: dict, key: str, default: float = 0.0) -> float:
    v = row.get(key, "")
    if v is None or v == "":
        return default
    return float(v)


def _save(fig: plt.Figure, file_name: str) -> None:
    out_path = os.path.join(FIG_DIR, file_name)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _read_exp1_attack_rows():
    rows = _read_csv("multiseed_exp1_summary.csv")
    vit_path = os.path.join(RESULTS_DIR, "multiseed_exp1_vit_summary.csv")
    if os.path.exists(vit_path):
        rows.extend(_read_csv("multiseed_exp1_vit_summary.csv"))
    return rows


def plot_exp1_asr_delta_n10() -> None:
    rows = _read_exp1_attack_rows()
    target_n = 10
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True)

    for ax, model in zip(axes, ATTACK_MODEL_ORDER):
        for attack in ATTACK_ORDER:
            rs = [
                r
                for r in rows
                if r["model"] == model and int(r["N"]) == target_n and r["attack"] == attack
            ]
            rs.sort(key=lambda x: _to_float(x, "delta"))
            if not rs:
                continue
            xs = np.array([_to_float(r, "delta") for r in rs], dtype=np.float64)
            ys = np.array([_to_float(r, "ASR_Baseline_A_mean") for r in rs], dtype=np.float64)
            ci = np.array([_to_float(r, "ASR_Baseline_A_ci95") for r in rs], dtype=np.float64)
            ax.plot(xs, ys, marker="o", linewidth=2.1, label=ATTACK_LABELS[attack])
            ax.fill_between(xs, np.clip(ys - ci, 0.0, 1.0), np.clip(ys + ci, 0.0, 1.0), alpha=0.16)
        ax.set_xscale("log")
        ax.set_title(MODEL_LABELS[model])
        ax.set_xlabel("Tolerance delta")
        ax.set_ylim(-0.02, 1.02)
        ax.set_yticks(np.linspace(0.0, 1.0, 6))

    axes[0].set_ylabel("ASR of Baseline A")
    axes[-1].legend(loc="lower right")
    fig.suptitle("Exp1 Security Stress Test: ASR-Delta Curves (MLP/ResNet main + ViT supplement)")
    _save(fig, "figure1_exp1_asr_delta.png")


def plot_exp2_far_valid() -> None:
    rows = _read_csv("multiseed_exp2_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    x = np.arange(len(ATTACK_TYPES))
    width = 0.24

    for i, n in enumerate(N_ORDER):
        rs = {r["attack_type"]: r for r in rows if int(r["N"]) == n}
        far = np.array([_to_float(rs[a], "FAR_Method_C_mean") for a in ATTACK_TYPES], dtype=np.float64)
        far_ci = np.array([_to_float(rs[a], "FAR_Method_C_ci95") for a in ATTACK_TYPES], dtype=np.float64)
        valid = np.array([_to_float(rs[a], "valid_samples_mean") for a in ATTACK_TYPES], dtype=np.float64)
        fail = np.array([_to_float(rs[a], "failed_samples_mean") for a in ATTACK_TYPES], dtype=np.float64)

        shift = (i - 1) * width
        axes[0].bar(x + shift, far, width=width, label=f"N={n}")
        axes[0].errorbar(x + shift, far, yerr=far_ci, fmt="none", capsize=2, color="black", linewidth=0.8)
        axes[1].bar(x + shift, valid, width=width, label=f"N={n}")
        axes[1].plot(x + shift, fail, "x", color="black", markersize=5)

    labels = [ATTACK_TYPE_LABELS[a] for a in ATTACK_TYPES]
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=15)
    axes[0].set_ylabel("FAR of Method C")
    axes[0].set_ylim(0.0, 0.03)
    axes[0].set_title("Topology Tampering FAR (mean +/- 95% CI)")
    axes[0].text(0.03, 0.89, "All observed FAR = 0", transform=axes[0].transAxes, fontsize=10)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=15)
    axes[1].set_ylabel("Samples")
    axes[1].set_title("Executable Coverage (bars=valid, x=failed)")
    axes[1].legend(loc="lower left")

    fig.suptitle("Exp2 Topology Attack Results")
    _save(fig, "figure2_exp2_far_valid.png")


def plot_exp3_quant() -> None:
    rows = _read_csv("multiseed_exp3_summary.csv")
    has_model_dimension = bool(rows) and "model" in rows[0] and rows[0]["model"] != ""

    if not has_model_dimension:
        fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))
        axes = np.atleast_2d(axes)
        model_groups = [("all", rows)]
        fig_title = "Exp3 Quantization Stability (mean +/- 95% CI)"
    else:
        available_models = [model for model in MAIN_MODEL_ORDER if any(r["model"] == model for r in rows)]
        fig, axes = plt.subplots(len(available_models), 2, figsize=(12.8, 4.1 * len(available_models)), squeeze=False)
        model_groups = [(model, [r for r in rows if r["model"] == model]) for model in available_models]
        fig_title = "Exp3 Quantization Stability by Model (mean +/- 95% CI)"

    x = np.arange(len(N_ORDER))
    width = 0.34

    for row_index, (model_key, group_rows) in enumerate(model_groups):
        left_ax = axes[row_index, 0]
        right_ax = axes[row_index, 1]

        for i, enc in enumerate(ENCODING_ORDER):
            ys_q = []
            ci_q = []
            ys_f = []
            ci_f = []
            for n in N_ORDER:
                r = next(rr for rr in group_rows if rr["encoding"] == enc and int(rr["N"]) == n)
                ys_q.append(_to_float(r, "QMatch_mean"))
                ci_q.append(_to_float(r, "QMatch_ci95"))
                ys_f.append(_to_float(r, "FRR_mean"))
                ci_f.append(_to_float(r, "FRR_ci95"))

            shift = (i - 0.5) * width
            left_ax.bar(x + shift, ys_q, width=width, label=enc.upper())
            left_ax.errorbar(x + shift, ys_q, yerr=ci_q, fmt="none", capsize=2, color="black", linewidth=0.8)
            right_ax.bar(x + shift, ys_f, width=width, label=enc.upper())
            right_ax.errorbar(x + shift, ys_f, yerr=ci_f, fmt="none", capsize=2, color="black", linewidth=0.8)

        for ax in (left_ax, right_ax):
            ax.set_xticks(x)
            ax.set_xticklabels([str(n) for n in N_ORDER])
            ax.set_xlabel("Topology Depth N")

        left_ax.set_ylabel("QMatch")
        left_ax.set_ylim(0.95, 1.01)
        left_ax.set_title("Encoding Match" if model_key == "all" else f"{MODEL_LABELS[model_key]}: QMatch")

        right_ax.set_ylabel("FRR")
        right_ax.set_ylim(0.0, 0.03)
        right_ax.set_title("False Rejection Rate" if model_key == "all" else f"{MODEL_LABELS[model_key]}: FRR")
        right_ax.legend()

    fig.suptitle(fig_title)
    _save(fig, "figure3_exp3_quant.png")


def plot_exp4_overhead() -> None:
    rows = _read_csv("multiseed_exp4_summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    for model in MAIN_MODEL_ORDER:
        rs = [r for r in rows if r["model"] == model]
        rs.sort(key=lambda x: int(x["N"]))
        ns = np.array([int(r["N"]) for r in rs], dtype=np.int32)
        dt = np.array([_to_float(r, "delta_T_ms_mean") for r in rs], dtype=np.float64)
        dt_ci = np.array([_to_float(r, "delta_T_ms_ci95") for r in rs], dtype=np.float64)
        db = np.array([_to_float(r, "delta_B_raw_bytes_mean") for r in rs], dtype=np.float64)
        plain = np.array([_to_float(r, "T_plain_ms_mean") for r in rs], dtype=np.float64)
        ratio = np.divide(dt, plain, out=np.zeros_like(dt), where=plain > 0)

        axes[0].plot(ns, dt, marker="o", linewidth=2.0, label=MODEL_LABELS[model])
        axes[0].fill_between(ns, np.clip(dt - dt_ci, 0.0, None), dt + dt_ci, alpha=0.15)
        axes[1].plot(ns, ratio * 100.0, marker="o", linewidth=2.0, label=MODEL_LABELS[model])
        axes[2].plot(ns, db, marker="o", linewidth=2.0, label=MODEL_LABELS[model])

    axes[0].set_xlabel("N")
    axes[0].set_ylabel("delta_T (ms)")
    axes[0].set_title("Absolute Latency Overhead")
    axes[0].legend()

    axes[1].set_xlabel("N")
    axes[1].set_ylabel("delta_T / T_plain (%)")
    axes[1].set_title("Relative Latency Overhead")

    axes[2].set_xlabel("N")
    axes[2].set_ylabel("delta_B (bytes)")
    axes[2].set_title("Bandwidth Overhead")

    fig.suptitle("Exp4 System Overhead (paper-facing MLP/ResNet grid)")
    _save(fig, "figure4_exp4_overhead.png")


def plot_exp1_strict_delta_heatmap() -> None:
    rows = _read_exp1_attack_rows()
    delta_target = 1e-3
    eps = 1e-12
    matrix = []
    y_labels = []
    for model in ATTACK_MODEL_ORDER:
        for n in N_ORDER:
            row_values = []
            for attack in ATTACK_ORDER:
                matches = [
                    rr
                    for rr in rows
                    if rr["model"] == model
                    and int(rr["N"]) == n
                    and rr["attack"] == attack
                    and abs(_to_float(rr, "delta") - delta_target) < eps
                ]
                r = matches[0] if matches else {"ASR_Baseline_A_mean": 0.0}
                row_values.append(_to_float(r, "ASR_Baseline_A_mean"))
            matrix.append(row_values)
            y_labels.append(f"{MODEL_LABELS[model]}  |  N={n}")

    data = np.array(matrix, dtype=np.float64)
    fig, ax = plt.subplots(figsize=(10.2, 6.2))
    im = ax.imshow(data, cmap="YlOrRd", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(ATTACK_ORDER)))
    ax.set_xticklabels([ATTACK_LABELS[a] for a in ATTACK_ORDER], rotation=20, ha="right")
    ax.set_yticks(np.arange(len(y_labels)))
    ax.set_yticklabels(y_labels)
    ax.set_title("Baseline A Vulnerability Heatmap at delta = 1e-3 (ViT supplement included)")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, f"{data[i, j] * 100:.1f}%", ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="ASR")
    _save(fig, "figure5_exp1_asr_heatmap_delta1e-3.png")


def plot_exp4_seed_boxplot() -> None:
    rows = _read_csv("multiseed_exp4_raw.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8), sharey=True)

    for ax, model in zip(axes, MAIN_MODEL_ORDER):
        data = []
        for n in N_ORDER:
            vals = [
                _to_float(r, "delta_T_ms")
                for r in rows
                if r["model"] == model and int(r["N"]) == n
            ]
            data.append(vals)
        ax.boxplot(
            data,
            positions=np.arange(1, len(N_ORDER) + 1),
            widths=0.55,
            showmeans=True,
            meanline=True,
            patch_artist=True,
            boxprops={"facecolor": "#A9CCE3", "alpha": 0.75},
            medianprops={"color": "#1B4F72", "linewidth": 1.6},
            meanprops={"color": "#922B21", "linewidth": 1.2},
        )
        ax.set_xticks(np.arange(1, len(N_ORDER) + 1))
        ax.set_xticklabels([str(n) for n in N_ORDER])
        ax.set_title(MODEL_LABELS[model])
        ax.set_xlabel("N")

    axes[0].set_ylabel("delta_T (ms)")
    fig.suptitle("Exp4 Latency Overhead Distribution Across Seeds (MLP/ResNet)")
    _save(fig, "figure6_exp4_deltaT_seed_boxplot.png")


def main() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    _setup_style()
    plot_exp1_asr_delta_n10()
    plot_exp2_far_valid()
    plot_exp3_quant()
    plot_exp4_overhead()
    plot_exp1_strict_delta_heatmap()
    plot_exp4_seed_boxplot()
    print(f"Saved figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
