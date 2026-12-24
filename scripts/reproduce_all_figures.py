"""Regenerate all four quantitative figures in the paper from repository-relative results/.

Inputs (all inside results/):
  - rq1_path_compliance/multiseed_exp1_raw.csv
  - rq1_path_compliance/exp1_vit_cifar10_full_raw.csv
  - rq2_binding_collusion/multiseed_exp5_summary.csv
  - rq2_binding_collusion/multiseed_exp5_vit320_summary.csv
  - rq2_binding_collusion/clause_grid_b5_r2/B5_R2.md
  - rq3_encoding_contract/mixed_stack_b3_c7/b3_c7_results.json
  - rq3_encoding_contract/within_cell_b3_c6/b3_c6_results.json
  - rq4_overhead_ops/multiseed_exp4_summary.csv
  - rq4_overhead_ops/exp4_overhead.csv

Outputs (into results/figures/):
  - figure_exp12_asr_delta.{pdf,png}
  - figure_continuity.{pdf,png}
  - figure_encoding.{pdf,png}
  - figure_overhead.{pdf,png}
"""
from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
RES = REPO_ROOT / "results"
RQ1 = RES / "rq1_path_compliance"
RQ2 = RES / "rq2_binding_collusion"
RQ3 = RES / "rq3_encoding_contract"
RQ4 = RES / "rq4_overhead_ops"
OUT = RES / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"    # safe / SPAC
C_VERM = "#D55E00"    # attack accepted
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


def figure_exp12() -> None:
    """ASR-delta curves of the four proxy attacks (N=5, five-seed means)."""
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


def figure_continuity() -> dict[str, object]:
    rows = []
    for fname in ("multiseed_exp5_summary.csv", "multiseed_exp5_vit320_summary.csv"):
        rows.extend(read_csv(RQ2 / fname))
    per_model: dict[str, dict[str, list[float]]] = {}
    for r in rows:
        m = {"mlp": "MLP", "resnet": "ResNet-18"}.get(r["model"], "ViT")
        per_model.setdefault(m, {"cra": [], "spac": []})
        per_model[m]["cra"].append(float(r["baseline_e_air_mean"]))
        per_model[m]["spac"].append(float(r["method_c_air_mean"]))
    models = ["MLP", "ResNet-18", "ViT"]
    cra = [sum(per_model[m]["cra"]) / len(per_model[m]["cra"]) for m in models]
    spac = [sum(per_model[m]["spac"]) / len(per_model[m]["spac"]) for m in models]
    ncfg = [len(per_model[m]["cra"]) for m in models]
    assert all(c == 1.0 for c in cra), cra
    assert all(s == 0.0 for s in spac), spac

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.09, 1.85), constrained_layout=True)
    for ax in (ax1, ax2):
        ax.set_axisbelow(True)
    wb = dict(facecolor="white", edgecolor="none", pad=1.2, alpha=0.9)

    x = range(len(models))
    w = 0.34
    ax1.bar([i - w / 2 for i in x], cra, w, color=C_VERM, label="CRA baseline (E)", edgecolor="black", linewidth=0.4)
    ax1.bar([i + w / 2 for i in x], spac, w, color=C_BLUE, label="SPAC", edgecolor="black", linewidth=0.4)
    for i in x:
        ax1.text(i - w / 2, 1.045, "1.000", ha="center", va="bottom", fontsize=7, bbox=wb)
        ax1.text(i + w / 2 + 0.035, 0.025, "0/320", ha="center", va="bottom", fontsize=6.5,
                 color=C_BLUE, bbox=wb)
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(models, fontsize=8)
    ax1.set_ylabel("Injection acceptance (AIR)", labelpad=3)
    ax1.set_ylim(0, 1.42)
    ax1.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax1.set_title("(a) Activation injection: CRA vs. SPAC", pad=6)
    ax1.legend(loc="upper right", ncol=2, frameon=False,
               handlelength=1.2, borderaxespad=0.3, fontsize=7)

    md = (RQ2 / "clause_grid_b5_r2" / "B5_R2.md").read_text(encoding="utf-8")
    grid = {}
    for m in re.finditer(r"^\|\s*(Local[+-]C|F2[+-]C|S[+-]C)\s*\|\s*(\S+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|", md, re.M):
        cfg, scen, n, acc = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
        grid[(cfg, scen)] = (n, acc)
    minus_c = ["Local-C", "F2-C", "S-C"]
    plus_c = ["Local+C", "F2+C", "S+C"]
    cb_wo = sum(grid[(c, "CB")][1] for c in minus_c); cb_wo_n = sum(grid[(c, "CB")][0] for c in minus_c)
    cb_w = sum(grid[(c, "CB")][1] for c in plus_c); cb_w_n = sum(grid[(c, "CB")][0] for c in plus_c)
    ob_local = sum(grid[(c, "OB")][1] for c in ("Local-C", "Local+C")); ob_local_n = sum(grid[(c, "OB")][0] for c in ("Local-C", "Local+C"))
    ob_chain = sum(grid[(c, "OB")][1] for c in ("F2-C", "F2+C", "S-C", "S+C")); ob_chain_n = sum(grid[(c, "OB")][0] for c in ("F2-C", "F2+C", "S-C", "S+C"))
    s5 = sum(grid[(c, "s5-malicious")][1] for c in minus_c + plus_c); s5_n = sum(grid[(c, "s5-malicious")][0] for c in minus_c + plus_c)
    assert (cb_wo, cb_wo_n) == (288, 288) and (cb_w, cb_w_n) == (0, 288)
    assert (ob_local, ob_local_n) == (192, 192) and (ob_chain, ob_chain_n) == (0, 384)
    assert (s5, s5_n) == (576, 576)

    groups = [
        ("Payload", [(cb_wo / cb_wo_n, f"{cb_wo}/{cb_wo_n}", C_VERM),
                     (cb_w / cb_w_n, f"{cb_w}/{cb_w_n}", C_BLUE)]),
        ("Re-sign", [(ob_local / ob_local_n, f"{ob_local}/{ob_local_n}", C_VERM),
                     (ob_chain / ob_chain_n, f"{ob_chain}/{ob_chain_n}", C_BLUE)]),
    ]
    gx = [0, 1.6]
    for (gname, items), cx in zip(groups, gx):
        for (val, txt, col), ox in zip(items, (-0.26, 0.26)):
            ax2.bar(cx + ox, val, 0.38, color=col, edgecolor="black", linewidth=0.4)
            ax2.text(cx + ox + (0.03 if ox > 0 else -0.03), val + 0.055, txt,
                     ha="center", va="bottom", fontsize=6.5, bbox=wb)
    ax2.set_xlim(-0.62, 2.24)
    ax2.set_ylim(0, 1.42)
    ax2.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax2.set_xticks(gx)
    ax2.set_xticklabels([g[0] for g in groups], fontsize=8)
    ax2.set_ylabel("Accepted fraction", labelpad=3)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="black", linewidth=0.4)
               for c in (C_VERM, C_BLUE)]
    ax2.legend(handles, ["weakened scheme", "full scheme"],
               loc="upper center", ncol=2, frameon=False,
               handlelength=1.2, columnspacing=0.8, borderaxespad=0.2, fontsize=6.5)
    ax2.set_title("(b) Clause-level factor grid", pad=6)

    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"figure_continuity.{ext}", dpi=300)
    plt.close(fig)
    return {"models": models, "ncfg": ncfg}


def figure_encoding() -> dict[str, object]:
    c7 = json.loads((RQ3 / "mixed_stack_b3_c7" / "b3_c7_results.json").read_text(encoding="utf-8"))
    edges = sorted(c7["edge_divergence"], key=lambda e: e["edge"])
    qm = [e["QMatch_whole_tensor"] for e in edges]
    assert [round(v, 4) for v in qm] == [0.0156, 0.2266, 0.9297], qm
    arms = {a["arm"]: a for a in c7["legal_frr"]}
    fwd_w1 = arms["all-W1(edges1-3)"]["accepted"] / arms["all-W1(edges1-3)"]["completed_n"]
    fwd_w2 = arms["default-W2(float-channel)"]["accepted"] / arms["default-W2(float-channel)"]["completed_n"]
    assert fwd_w1 == 1.0 and fwd_w2 == 1.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.09, 1.95), constrained_layout=True)
    for ax in (ax1, ax2):
        ax.set_axisbelow(True)
    wb = dict(facecolor="white", edgecolor="none", pad=1.2, alpha=0.9)

    x = range(len(edges))
    w = 0.27
    ax1.bar([i - w for i in x], [fwd_w1] * 3, w, color=C_BLUE, edgecolor="black", linewidth=0.4,
            label="Forwarding (codes)")
    ax1.bar(list(x), [fwd_w2] * 3, w, color=C_SKY, edgecolor="black", linewidth=0.4,
            label="Forwarding (float)")
    ax1.bar([i + w for i in x], qm, w, color=C_VERM, edgecolor="black", linewidth=0.4,
            label="Re-quantization")
    for i, v in enumerate(qm):
        ax1.text(i + 0.36, v + 0.04, f"{v*100:.2f}%", ha="center", va="bottom", fontsize=6.5,
                 bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.9))
    ax1.set_xlim(-0.32, 2.72)
    ax1.set_xticks(list(x))
    ax1.set_xticklabels([f"boundary {e['edge']}\n($M{{=}}{e['M']}$)" for e in edges], fontsize=7.5)
    ax1.set_ylabel("Rate", labelpad=3)
    ax1.set_ylim(0, 1.42)
    ax1.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax1.set_title("(a) Mixed arithmetic stack", pad=6)
    ax1.legend(loc="upper center", ncol=2, frameon=False,
               handlelength=1.0, columnspacing=0.5, handletextpad=0.4, borderaxespad=0.2, fontsize=6.0)

    c6 = json.loads((RQ3 / "within_cell_b3_c6" / "b3_c6_results.json").read_text(encoding="utf-8"))
    pgd = {(a["edge"], a["budget"]): a["harmful4way"] for a in c6["aggregates"] if a["kind"] == "pgd"}
    rnd = {a["edge"]: a["harmful4way"] for a in c6["aggregates"] if a["kind"] == "random-matched"}
    fin = {a["edge"]: a["harmful4way"] for a in c6["aggregates"] if a["kind"] == "a11-final"}
    ident = [a["harmful4way"] for a in c6["aggregates"] if a["kind"] in ("identity", "budget0")]
    assert all(v == 0.0 for v in list(rnd.values()) + list(fin.values()) + ident)
    n = c6["n_per_seed"] * len(c6["seeds"])
    assert n == 96

    groups = [("Boundary 1", [pgd[(1, 10)], pgd[(1, 50)], pgd[(1, 200)]]),
              ("Boundary 2", [pgd[(2, 10)], pgd[(2, 50)], pgd[(2, 200)]]),
              ("Final\nboundary", [0.0, 0.0, fin[3]]),
              ("Random\ncontrol", [0.0, rnd[1], 0.0])]
    colors = [C_SKY, C_ORANGE, C_VERM]
    w = 0.26
    for gi, (gname, vals) in enumerate(groups):
        for bi, v in enumerate(vals):
            xi = gi + (bi - 1) * w
            ax2.bar(xi, v * 100, w, color=colors[bi], edgecolor="black", linewidth=0.4)
            if v > 0:
                ax2.text(xi, v * 100 + 2.0, f"{round(v * n)}/{n}",
                         ha="center", va="bottom", fontsize=6.3, rotation=90, bbox=wb)
        if all(v == 0 for v in vals):
            ax2.text(gi, 2.0, "0/96", ha="center", va="bottom", fontsize=6.5, bbox=wb)
    ax2.set_xticks(range(len(groups)))
    ax2.set_xticklabels([g[0] for g in groups], fontsize=7.0)
    ax2.set_ylabel("Harmful events (%)", labelpad=3)
    ax2.set_ylim(0, 118)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_title("(b) Optimized within-cell substitution", pad=6)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="black", linewidth=0.4) for c in colors]
    ax2.legend(handles, [f"{b} steps" for b in ("10", "50", "200")],
               loc="upper right", frameon=False,
               handlelength=1.2, borderaxespad=0.3, fontsize=6.8)

    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"figure_encoding.{ext}", dpi=300)
    plt.close(fig)
    return {"qm": qm}


def figure_overhead() -> None:
    ms = read_csv(RQ4 / "multiseed_exp4_summary.csv")
    ov = read_csv(RQ4 / "exp4_overhead.csv")
    ms = [r for r in ms if r["model"] in ("mlp", "resnet")]
    Ns = [int(r["N"]) for r in ms if r["model"] == "mlp"]
    psize = {int(r["N"]): float(r["P_serialized_bytes"]) for r in ov if r["model"] == "mlp"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.09, 2.0), constrained_layout=True)
    for ax in (ax1, ax2):
        ax.set_axisbelow(True)
    wb = dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.9)

    def series(model: str, prefix: str):
        rows = sorted([r for r in ms if r["model"] == model], key=lambda r: int(r["N"]))
        y = [float(r[f"{prefix}_ms_mean"]) for r in rows]
        e = [float(r[f"{prefix}_ms_ci95"]) for r in rows]
        return [int(r["N"]) for r in rows], y, e

    for model, color, marker in [("mlp", C_BLUE, "o"), ("resnet", C_VERM, "s")]:
        label = "MLP" if model == "mlp" else "ResNet-18"
        nx, yp, ep = series(model, "T_plain")
        nx, ya, ea = series(model, "T_auth")
        ax1.errorbar(nx, yp, yerr=ep, color=color, marker=marker, ms=3, lw=1.0, capsize=2, label=label)
        ax1.errorbar(nx, ya, yerr=ea, color=color, marker=marker, ms=3, lw=1.0, ls="--", capsize=2)
    ax1.set_xticks(Ns)
    ax1.set_xlabel("Chain length $N$")
    ax1.set_ylabel("Latency (ms)", labelpad=3)
    ax1.set_ylim(0, 7.6)
    ax1.set_title("(a) Latency, plain vs. authenticated (CI95)", pad=6)
    ax1.legend(loc="upper left", frameon=False,
               handlelength=1.6, borderaxespad=0.3, fontsize=6.8)

    db = [float(r["delta_B_bytes_mean"]) for r in sorted([r for r in ms if r["model"] == "mlp"], key=lambda r: int(r["N"]))]
    ps = [psize[n2] for n2 in Ns]
    w = 0.36
    ax2.bar([i - w / 2 for i in Ns], db, w, color=C_GREEN, edgecolor="black", linewidth=0.4, label="Raw fields $\\Delta B_{\\mathrm{raw}}$")
    ax2.bar([i + w / 2 for i in Ns], ps, w, color=C_ORANGE, edgecolor="black", linewidth=0.4, label="Proof size $|P|$")
    for i, (d, p) in zip(Ns, zip(db, ps)):
        ax2.text(i - 0.36, d + 110, f"{int(d)}", ha="center", va="bottom", fontsize=6.0, bbox=wb)
        ax2.text(i + 0.36, p + 110, f"{int(p)}", ha="center", va="bottom", fontsize=6.0, bbox=wb)
    ax2.set_xticks(Ns)
    ax2.set_xlabel("Chain length $N$")
    ax2.set_ylabel("Bytes", labelpad=3)
    ax2.set_ylim(0, 4800)
    ax2.set_title("(b) Raw field bytes and proof size, $O(N\\eta)$", pad=6)
    ax2.legend(loc="upper left", frameon=False,
               handlelength=1.2, borderaxespad=0.3, fontsize=6.5)

    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"figure_overhead.{ext}", dpi=300)
    plt.close(fig)


def main() -> None:
    figure_exp12()
    r1 = figure_continuity()
    r2 = figure_encoding()
    figure_overhead()
    print("AIR configs per model:", r1["models"], r1["ncfg"])
    print("mixed-stack exact match:", [round(v, 4) for v in r2["qm"]])
    print("All 4 quantitative figures written to", OUT)


if __name__ == "__main__":
    main()
