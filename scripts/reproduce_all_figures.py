"""Build Figures 4–8 from the versioned tables. Use --sync-site to refresh Pages assets."""
from __future__ import annotations

import argparse
import csv
import math
import shutil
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
REPLICATION = RQ3 / "replication_20261225"
SEEDS = {42, 52, 62, 72, 82}
FIGURES = ("figure_exp12_asr_delta", "figure_continuity", "figure_encoding",
           "figure_overhead", "figure9_m5_real_chain")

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
    "svg.hashsalt": "spac-tnsm-20261225",
})


def require(condition, description):
    """Keep publication checks active even under Python optimization."""
    if not condition:
        raise ValueError(f"Inconsistent figure source: {description}")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(OUT / f"{name}.png", dpi=300)
    if name != FIGURES[-1]:
        path = OUT / f"{name}.svg"
        fig.savefig(path, metadata={"Date": None})
        # Matplotlib emits spaces before newlines in long SVG path data.
        lines = path.read_text(encoding="utf-8").splitlines()
        path.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8", newline="\n")
    plt.close(fig)


def validate_cells(rows, per_seed, expected_cells):
    cells = defaultdict(list)
    for row in rows:
        count = int(row["num_samples"])
        successes = count * float(row["ASR_Baseline_A"])
        if count != per_seed or not math.isclose(successes, round(successes), abs_tol=1e-6):
            raise ValueError(f"Invalid denominator for {row}")
        key = (row["model"], int(row["N"]), row["attack"], float(row["delta"]))
        cells[key].append(int(row["seed"]))
    if len(cells) != expected_cells or any(sorted(seeds) != sorted(SEEDS) for seeds in cells.values()):
        raise ValueError("Incomplete or duplicated proxy grid")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def figure_exp12() -> None:
    """ASR-delta curves of the four proxy attacks (N=5, five-seed means)."""
    rows = read_csv(RQ1 / "multiseed_exp1_raw.csv")
    validate_cells(rows, 200, 252)
    require(all(float(r["FAR_Method_C"]) == 0.0 for r in rows), "proxy acceptance")
    agg: dict[tuple[str, str, float], list[float]] = defaultdict(list)
    for r in rows:
        if r["N"] == "5" and r["model"] in ("mlp", "resnet"):
            agg[(r["model"], r["attack"], float(r["delta"]))].append(float(r["ASR_Baseline_A"]))

    vit_rows = read_csv(RQ1 / "exp1_vit_cifar10_full_raw.csv")
    validate_cells(vit_rows, 64, 28)
    require(all(float(r["FAR_SPAC"]) == 0.0 for r in vit_rows), "ViT proxy acceptance")
    for r in vit_rows:
        agg[("vit_cifar10", r["attack"], float(r["delta"]))].append(float(r["ASR_Baseline_A"]))

    deltas = sorted(set(k[2] for k in agg))
    require(deltas == [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0], "tolerance grid")

    attacks = [
        ("single_machine_full_model", "Full-model substitute", C_VERM, 1.6),
        ("random_proxy", "Random proxy", C_SKY, 1.1),
        ("distilled_proxy", "Distilled proxy", C_ORANGE, 1.1),
        ("query_adaptive", "Query-adaptive", C_GREEN, 1.1),
    ]
    panels = [("mlp", "(a) MLP, n=1,000"), ("resnet", "(b) ResNet, n=1,000"), ("vit_cifar10", "(c) ViT, n=320")]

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
            require(len(vals) == 5, "seeds per proxy")
            y = [sum(agg[(model, key, d)]) / len(agg[(model, key, d)]) for d in deltas]
            if key == "single_machine_full_model":
                require(all(v == 1.0 for v in y), "full-model curve")
            ln, = ax.plot(deltas, y, color=color, lw=lw, label=label)
            if ax is axs[0]:
                lines.append(ln)
        ax.set_title(title, pad=4)
        ax.tick_params(labelsize=7)

    axs[0].set_ylabel("ASR (Baseline A)", labelpad=3)
    axs[1].set_xlabel("Output tolerance $\\delta$", labelpad=3)
    fig.legend(lines, [a[1] for a in attacks], loc="outside upper center", ncol=4,
               frameon=False, handlelength=1.4, columnspacing=1.0, fontsize=6.5)

    save(fig, "figure_exp12_asr_delta")


def figure_continuity() -> dict[str, object]:
    rows = []
    for fname in ("multiseed_exp5_resnet320_summary.csv", "multiseed_exp5_vit320_summary.csv"):
        rows.extend(read_csv(RQ2 / fname))
    denominators = {int(r["n_seeds"]) * float(r["num_samples_mean"]) for r in rows}
    if denominators != {320} or any(int(r["n_seeds"]) != 5 or float(r["num_samples_std"]) for r in rows):
        raise ValueError("Fig. 5 requires a constant 5 x 64 submissions per cell")
    n_cell = int(denominators.pop())
    expected = {("mlp", 3, 2, s) for s in (0.05, 0.1, 0.2, 0.5)}
    expected.update((m, 5, h, s) for m in ("resnet", "vit")
                    for h in (2, 3, 4) for s in (0.05, 0.1, 0.2))
    actual = {(r["model"], int(r["N"]), int(r["target_hop"]), float(r["strength"])) for r in rows}
    require(actual == expected and len(actual) == len(rows), "injection grid")
    per_model: dict[str, dict[str, list[float]]] = {}
    for r in rows:
        m = {"mlp": "MLP", "resnet": "ResNet", "vit": "ViT"}[r["model"]]
        per_model.setdefault(m, {"cra": [], "spac": []})
        per_model[m]["cra"].append(float(r["baseline_e_air_mean"]))
        per_model[m]["spac"].append(float(r["method_c_air_mean"]))
    models = ["MLP", "ResNet", "ViT"]
    cra = [sum(per_model[m]["cra"]) / len(per_model[m]["cra"]) for m in models]
    spac = [sum(per_model[m]["spac"]) / len(per_model[m]["spac"]) for m in models]
    ncfg = [len(per_model[m]["cra"]) for m in models]
    require(ncfg == [4, 9, 9], "injection configurations")
    require(all(c == 1.0 for c in cra), "baseline E rates")
    require(all(s == 0.0 for s in spac), "SPAC rates")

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
        ax1.text(i + w / 2 + 0.035, 0.025, f"0/{n_cell}", ha="center", va="bottom", fontsize=6.5,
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
    meta = json.loads((RQ2 / "clause_grid_b5_r2/b5_r2_results.json").read_text(encoding="utf-8"))
    require(sum(n for n, _ in grid.values()) == meta["n_submissions"] == 5184, "clause submissions")
    minus_c = ["Local-C", "F2-C", "S-C"]
    plus_c = ["Local+C", "F2+C", "S+C"]
    cb_wo = sum(grid[(c, "CB")][1] for c in minus_c); cb_wo_n = sum(grid[(c, "CB")][0] for c in minus_c)
    cb_w = sum(grid[(c, "CB")][1] for c in plus_c); cb_w_n = sum(grid[(c, "CB")][0] for c in plus_c)
    ob_local = sum(grid[(c, "OB")][1] for c in ("Local-C", "Local+C")); ob_local_n = sum(grid[(c, "OB")][0] for c in ("Local-C", "Local+C"))
    ob_chain = sum(grid[(c, "OB")][1] for c in ("F2-C", "F2+C", "S-C", "S+C")); ob_chain_n = sum(grid[(c, "OB")][0] for c in ("F2-C", "F2+C", "S-C", "S+C"))
    s5 = sum(grid[(c, "s5-malicious")][1] for c in minus_c + plus_c); s5_n = sum(grid[(c, "s5-malicious")][0] for c in minus_c + plus_c)
    require((cb_wo, cb_wo_n) == (288, 288) and (cb_w, cb_w_n) == (0, 288), "continuity cells")
    require((ob_local, ob_local_n) == (192, 192) and (ob_chain, ob_chain_n) == (0, 384), "order cells")
    require((s5, s5_n) == (576, 576), "negative control")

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
    ax2.legend(handles, ["clause absent", "clause present"],
               loc="upper center", ncol=2, frameon=False,
               handlelength=1.2, columnspacing=0.8, borderaxespad=0.2, fontsize=6.5)
    ax2.set_title("(b) Clause-level factor grid", pad=6)

    save(fig, "figure_continuity")
    return {"models": models, "ncfg": ncfg}


def figure_encoding() -> dict[str, object]:
    c7 = json.loads((RQ3 / "mixed_stack_b3_c7" / "b3_c7_results.json").read_text(encoding="utf-8"))
    edges = sorted(c7["edge_divergence"], key=lambda e: e["edge"])
    qm = [e["QMatch_whole_tensor"] for e in edges]
    require([round(v, 4) for v in qm] == [0.0156, 0.2266, 0.9297], "original C7 counts")
    replication = json.loads((REPLICATION / "s/b3_c7.json").read_text(encoding="utf-8"))
    require(replication["scheme"] == "s" and not replication["fails"], "C7 run")
    updated = sorted(replication["edge_divergence"], key=lambda e: e["edge"])
    require(all(e["n"] == 128 for e in edges + updated), "C7 image count")
    require([e["M"] for e in edges] == [e["M"] for e in updated] == [8192, 2048, 10], "C7 shapes")
    require([round(e["QMatch_whole_tensor"] * e["n"]) for e in updated] == [126, 128, 121],
            "replicated C7 counts")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.09, 2.05), constrained_layout=True)
    wb = dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.95)
    x = list(range(3))
    for dx, values, label, color in [
        (-0.18, qm, "Original F2", C_BLUE),
        (0.18, [r["QMatch_whole_tensor"] for r in updated], "Repeat S", C_ORANGE),
    ]:
        counts = [round(rate * 128) for rate in values]
        ax1.bar([i + dx for i in x], counts, 0.32, color=color, edgecolor="black", linewidth=0.4, label=label)
        for i, count in enumerate(counts):
            ax1.text(i + dx, count + 3, str(count), ha="center", fontsize=7)
    ax1.set_xticks(x, [f"Edge {r['edge']}\nM={r['M']}" for r in edges])
    ax1.set_ylim(0, 170)
    ax1.set_yticks([0, 32, 64, 96, 128])
    ax1.set_ylabel("Whole-tensor matches")
    ax1.set_title("(a) Cross-stack agreement (n=128)")
    ax1.legend(loc="upper center", ncol=2, frameon=False, columnspacing=.9,
               handlelength=1.2, fontsize=6.5)
    # Only measured budgets appear as bars. Controls belong in the caption.
    c6 = json.loads((RQ3 / "within_cell_b3_c6" / "b3_c6_results.json").read_text(encoding="utf-8"))
    pgd = {(a["edge"], a["budget"]): a["harmful4way"] for a in c6["aggregates"] if a["kind"] == "pgd"}
    rnd = {a["edge"]: a["harmful4way"] for a in c6["aggregates"] if a["kind"] == "random-matched"}
    fin = {a["edge"]: a["harmful4way"] for a in c6["aggregates"] if a["kind"] == "a11-final"}
    ident = [a["harmful4way"] for a in c6["aggregates"] if a["kind"] in ("identity", "budget0")]
    require(all(v == 0.0 for v in list(rnd.values()) + list(fin.values()) + ident), "C6 controls")
    n = c6["n_per_seed"] * len(c6["seeds"])
    require(n == 96 and all(a["n"] == n for a in c6["aggregates"]), "C6 population")
    require(set(rnd) == {1, 2} and set(fin) == {3} and len(ident) == 4, "C6 control coverage")
    clean = [r for r in c6["pareto_w1"] if r["stratum"] == "all"]
    require({r["edge"] for r in clean} == {1, 2, 3}
            and all(r["w1_accepted_and_correct"] == r["n_w1"] == n for r in clean),
            "separate W1 clean checks")

    groups = [("Boundary 1", [pgd[(1, 10)], pgd[(1, 50)], pgd[(1, 200)]]),
              ("Boundary 2", [pgd[(2, 10)], pgd[(2, 50)], pgd[(2, 200)]])]
    colors = [C_SKY, C_ORANGE, C_VERM]
    w = 0.26
    for gi, (gname, vals) in enumerate(groups):
        for bi, v in enumerate(vals):
            xi = gi + (bi - 1) * w
            count = round(v * n)
            ax2.bar(xi, count, w, color=colors[bi], edgecolor="black", linewidth=0.4)
            if v > 0:
                ax2.text(xi, count + 2.0, str(count),
                         ha="center", va="bottom", fontsize=6.5, bbox=wb)
    ax2.set_xticks(range(len(groups)))
    ax2.set_xticklabels([g[0] for g in groups], fontsize=7.0)
    ax2.set_ylabel("Harmful events", labelpad=3)
    ax2.set_ylim(0, 110)
    ax2.set_yticks([0, 24, 48, 72, 96])
    ax2.set_title("(b) Float substitution (F2, n=96)", pad=6)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="black", linewidth=0.4) for c in colors]
    ax2.legend(handles, [f"{b} steps" for b in ("10", "50", "200")],
               loc="upper right", frameon=False,
               handlelength=1.2, borderaxespad=0.3, fontsize=6.8)

    save(fig, "figure_encoding")
    return {"qm": qm}


def figure_overhead() -> None:
    ms = read_csv(RQ4 / "generation_20261225/summary.csv")
    ms = [r for r in ms if r["model"] in ("mlp", "resnet")]
    Ns = sorted(int(r["N"]) for r in ms if r["model"] == "mlp")
    require(Ns == [3, 5, 10] and all(int(r["n_seeds"]) == 5 for r in ms), "timing grid")
    psize = {int(r["N"]): float(r["P_serialized_bytes_mean"]) for r in ms if r["model"] == "mlp"}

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
        label = "MLP" if model == "mlp" else "ResNet"
        nx, yp, ep = series(model, "T_plain")
        nx, ya, ea = series(model, "T_auth")
        ax1.errorbar(nx, yp, yerr=ep, color=color, marker=marker, ms=3, lw=1.0, capsize=2, label=label)
        ax1.errorbar(nx, ya, yerr=ea, color=color, marker=marker, ms=3, lw=1.0, ls="--", capsize=2)
    ax1.set_xticks(Ns)
    ax1.set_xlabel("Chain length $N$")
    ax1.set_ylabel("Latency (ms)", labelpad=3)
    ax1.set_ylim(0, 4.5)
    ax1.set_title("(a) Latency, plain vs. authenticated (CI95)", pad=6)
    ax1.legend(loc="upper left", frameon=False,
               handlelength=1.6, borderaxespad=0.3, fontsize=6.8)

    db = [float(r["delta_B_raw_bytes_mean"]) for r in sorted([r for r in ms if r["model"] == "mlp"], key=lambda r: int(r["N"]))]
    ps = [psize[n2] for n2 in Ns]
    for row in ms:
        require(float(row["delta_B_raw_bytes_mean"]) == 128 * int(row["N"]), "raw fields")
        require(int(row["num_samples"]) == 200, "generation sample count")
        meta = float(row["delta_B_protocol_bytes_mean"])
        size = float(row["P_serialized_bytes_mean"])
        require(meta == float(row["z_bytes_mean"]) + float(row["proof_items_bytes_mean"]), "metadata bytes")
        require(size == meta + float(row["y_bytes_mean"]), "output bytes")
        require(size == psize[int(row["N"])], "proof size across models")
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

    save(fig, "figure_overhead")


def figure_chain():
    """R023-R026: identical FP32 transport, different digest settings."""
    rows = sorted(read_csv(RQ4 / "m6_m5_real_chain_table.csv"), key=lambda r: r["run_id"])
    source = {r["run_id"]: r for r in read_csv(RQ4 / "m5_4070_multiseed_summary.csv")}
    require([r["run_id"] for r in rows] == ["R023", "R024", "R025", "R026"], "three-host run IDs")
    labels = []
    for row in rows:
        run = row["run_id"]
        raw = source[run]
        require(all(row[k] == raw[k] for k in ("purpose", "model", "encoding", "worker_chain")),
                f"identity of {run}")
        for key in ("delta_T_ms", "delta_B_protocol_bytes", "delta_B_end_to_end_bytes", "P_serialized_bytes",
                    "network_stack_overhead_bytes", "QMatch", "FRR", "accept_rate", "num_samples"):
            require(math.isclose(float(row[key]), float(raw[key + "_mean"]), abs_tol=1e-6), f"three-host means for {run}, {key}")
        require(int(raw["n_seeds"]) == int(row["seeds_covered"]) == 5, "three-host seeds")
        require(float(row["accept_rate"]) == float(row["QMatch"]) == 1 and float(row["FRR"]) == 0, "three-host outcomes")
        model = "CNN" if row["model"] == "small_cnn" else "MLP"
        codec = "INT8" if row["encoding"].startswith("int8") else "FP16"
        labels.append(f"{run}\n{model} {codec}")
    dt = [float(r["delta_T_ms"]) for r in rows]
    ci = [float(source[r["run_id"]]["delta_T_ms_ci95"]) for r in rows]
    meta = [float(r["delta_B_protocol_bytes"]) for r in rows]
    framing = [float(r["network_stack_overhead_bytes"]) for r in rows]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.8, 2.0), constrained_layout=True)
    x = range(len(rows))
    for axis in (ax, bx):
        axis.set_xticks(list(x), labels, fontsize=6.6)
        axis.set_axisbelow(True)
        axis.grid(axis="x", visible=False)
    ax.bar(x, dt, .64, color=C_BLUE, yerr=ci, error_kw={"capsize": 3, "elinewidth": .8})
    ax.axhline(0, color="black", linewidth=.6)
    ax.set_ylim(-1.3, 10.7)
    ax.set_ylabel("Chain increment (ms)")
    ax.set_title("(a) Mean and archived 95% interval")
    bx.bar(x, meta, .64, color=C_BLUE, label="Metadata")
    bx.bar(x, framing, .64, bottom=meta, color=C_SKY, label="Framing")
    bx.set_ylim(0, 3760)
    bx.set_title("(b) Incremental application traffic")
    bx.set_ylabel("Bytes per session")
    bx.legend(ncol=2, loc="upper center", frameon=False, handlelength=1.2)
    for i, row in enumerate(rows):
        total = float(row["delta_B_end_to_end_bytes"])
        require(math.isclose(total, meta[i] + framing[i], abs_tol=.001), "application byte breakdown")
        ax.text(i, dt[i]+ci[i]+.45, f"{dt[i]:.3f}", ha="center", fontsize=7)
        bx.text(i, total+70, f"{total:,.0f}", ha="center", fontsize=7)
    save(fig, FIGURES[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sync-site", action="store_true")
    args = parser.parse_args()
    figure_exp12()
    figure_continuity()
    figure_encoding()
    figure_overhead()
    figure_chain()
    if args.sync_site:
        site = REPO_ROOT / "site-assets"
        for name in FIGURES[:-1]:
            shutil.copyfile(OUT / f"{name}.svg", site / f"{name}.svg")
        chain = FIGURES[-1] + ".png"
        shutil.copyfile(OUT / chain, site / "figures" / chain)
    print("Built Figures 4–8 in", OUT)


if __name__ == "__main__":
    main()
