"""Regenerate Fig. (ASR vs. tolerance delta) using repository-relative results/.

Reads:
  - results/rq1_path_compliance/multiseed_exp1_raw.csv (MLP, ResNet-18, N=5)
  - results/rq1_path_compliance/exp1_vit_cifar10_full_raw.csv (CIFAR-10 ViT, N=5)
Writes:
  - results/figures/figure_exp12_asr_delta.{pdf,png}
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
RQ1 = REPO_ROOT / "results" / "rq1_path_compliance"
OUT = REPO_ROOT / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_ORANGE = "#E69F00"
C_SKY = "#56B4E9"

plt.rcParams.update({
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.4,
    "pdf.fonttype": 42,
})


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    rows = read_csv(RQ1 / "multiseed_exp1_raw.csv")
    assert all(float(r["FAR_Method_C"]) == 0.0 for r in rows), "FAR must be 0 in all 252 legacy cells"
    agg: dict[tuple[str, str, float], list[float]] = defaultdict(list)
    for r in rows:
        if r["N"] == "5" and r["model"] in ("mlp", "resnet"):
            agg[(r["model"], r["attack"], float(r["delta"]))].append(float(r["ASR_Baseline_A"]))

    vit_rows = read_csv(RQ1 / "exp1_vit_cifar10_full_raw.csv")
    assert len(vit_rows) == 5 * 4 * 7, len(vit_rows)
    assert all(float(r["FAR_SPAC"]) == 0.0 for r in vit_rows), "ViT FAR must be 0 in all cells"
    for r in vit_rows:
        agg[("vit_cifar10", r["attack"], float(r["delta"]))].append(float(r["ASR_Baseline_A"]))

    deltas = sorted(set(k[2] for k in agg))
    assert deltas == [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0], deltas

    attacks = [
        ("single_machine_full_model", "Full-model substitute", C_VERM, 1.6),
        ("random_proxy", "Random proxy", C_SKY, 1.1),
        ("distilled_proxy", "Distilled proxy", C_ORANGE, 1.1),
        ("query_adaptive", "Query-adaptive", C_GREEN, 1.1),
    ]
    panels = [("mlp", "(a) MLP"), ("resnet", "(b) ResNet-18"), ("vit_cifar10", "(c) ViT (CIFAR-10)")]

    fig, axs = plt.subplots(1, 3, figsize=(6.09, 1.9), sharey=True, constrained_layout=True)
    for ax in axs:
        ax.set_axisbelow(True)
        ax.set_xscale("log")
        ax.set_xticks([0.001, 0.01, 0.1, 1.0])
        ax.set_xticklabels(["$10^{-3}$", "$10^{-2}$", "$10^{-1}$", "$1$"], fontsize=7)
        ax.set_ylim(0, 1.06)
        ax.set_yticks([0, 0.5, 1.0])

    lines = []
    for ax, (model, title) in zip(axs, panels):
        for key, label, color, lw in attacks:
            vals = agg[(model, key, deltas[0])]
            assert len(vals) == 5, (model, key, len(vals))
            y = [sum(agg[(model, key, d)]) / len(agg[(model, key, d)]) for d in deltas]
            if key == "single_machine_full_model":
                assert all(v == 1.0 for v in y), y
            ln, = ax.plot(deltas, y, color=color, lw=lw, label=label)
            if ax is axs[0]:
                lines.append(ln)
        ax.set_title(title, pad=4)
        ax.tick_params(labelsize=7)

    axs[0].set_ylabel("ASR (Baseline A)", labelpad=3)
    axs[1].set_xlabel("Output tolerance $\\delta$", labelpad=3)
    fig.legend(lines, [a[1] for a in attacks], loc="outside upper center", ncol=4,
               frameon=False, handlelength=1.4, columnspacing=1.0, fontsize=6.5)

    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"figure_exp12_asr_delta.{ext}", dpi=300)
    plt.close(fig)
    print(f"Saved figure_exp12_asr_delta.{{pdf,png}} to {OUT}")


if __name__ == "__main__":
    main()
