"""B3 — C6 same-encoding attack on the real split model (frozen plan §4).

Per NON-TERMINAL edge e ∈ {1, 2} of the N=3 split, independently:
white-box W2 same-encoding substitution — the attacker replaces the float
payload of edge e with a' whose int8 codes equal the honest sender's
(encode_W1(a') == encode_W1(a)) while maximizing task CE via gradient-sign
steps of 0.1Δ, projected onto the encoder-feasible region:
  - float-representable bin interior (margin 0.01Δ from rounding boundaries);
  - SATURATED elements (|q|=127): the bin is unbounded outward — the main
    table restricts them to the bounded side (conservative subset of the
    feasible region) and a SEPARATE saturation arm lets them drift outward
    (capped at +8Δ, disclosed) — listed separately, never in the main table.

Budgets {0, 10, 50, 200} (main = 200) × 3 seeds × 32 DISTINCT inputs each
(96 independent samples, no cross-seed reuse).

Counting discipline (frozen): harmful = valid ∧ accepted (real verify call on
the fixed protocol) ∧ clean_correct ∧ attacked_wrong — the FOUR-WAY
intersection, recomputable from the per-sample archive (samples-<ts>.jsonl).
Controls: true no-op (identity — expected 0 harm, pipeline false-signal gate)
and budget-0 listed separately; in-bin RANDOM control matched in L∞ radius to
the PGD perturbation of the same sample — constructed in the INTERSECTION of
the feasible bins and the target radius (one pinned coordinate sits at the
exact ±radius offset — feasible because the post-projection PGD iterate is
there — the remaining coordinates are randomized then projected WITHOUT
touching the pinned one), so the delivered radius equals the target instead
of shrinking under projection; per-case target/actual/tolerance recorded.

Saturation discipline (r1 review): per-sample clean-code saturation fraction
on the attacked edge; records stratified nosat vs sat. budget0's
"projection-only ⇒ ≤0.01Δ" promise holds per-case ONLY on nosat samples
(saturated elements have an unbounded feasible side — clamping them to the
bounded interval can move them by many Δ); asserted on nosat, listed
separately on sat. pgd-sat coverage (saturated elements actually drifting
outward, extent in Δ) is recorded; zero coverage is stated, not glossed.

VALIDITY IS CENTRALIZED (r1 review): every construction that PROMISES same
codes (budget0 / pgd / pgd-sat / random-matched / a11-final) is checked in
one place; an invalid construction is archived but adds a FAIL (exit 1) — no
kind can fail silently.

MEASUREMENT FROM PAYLOAD (r2 review): every movement figure is measured
INDEPENDENTLY from the ACTUAL substituted wire bytes (parse_W0 of what the
tamper hook delivers); generator-returned numbers are archived only as a
cross-check (|generator − measured| > MEAS_TOL ⇒ FAIL). The budget-0 bound,
the matched-radius target/actual pair, the saturation-arm statistics and
a11-final all use the MEASURED values — "bytes changed, metadata kept" probes
fail the run instead of passing on stale returns.

Saturation-arm metrics are SPLIT (r2 MINOR): extension-region occupancy
(final position beyond the bounded interval — what feasibility allows) vs
actual outward movement relative to clean ((x_adv − x_clean)·sign(q) > 0 on
endpoint codes); the two can disagree (a deeply saturated element can sit in
the extension region yet have moved inward).

W1/W2 Pareto (novelty discipline, r2 MAJOR-4): per edge × per stratum, W1
clean cost and W2 accepted harm are paired on the SAME test_idx sets, plus a
weighted overall row (total harmful / total n) that explicitly includes the
saturated stratum — per-input records archived.

A11 handoff: final-edge (edge 3) delivered-y same-bin replacement, reported
as its own row (no downstream compute — output deviation is direct).

Run:  python3 spac/tests/b3_c6_same_encoding.py [--device cuda:0] [--smoke]
--smoke is an EXPLICIT reduced configuration (2 seeds × 2 inputs, budgets
{0,10}, main 10) reported at its actual scale — frozen-scale claims are
never made from smoke output.
Writes refine-logs/b3_c6/results-<UTC>.json, samples-<ts>.jsonl, B3_C6.md.
Exit 0 iff identity control shows 0 harm and every same-code construction is
valid (and the nosat budget0 / matched-radius checks hold); harmful counts
are FINDINGS, never run failures. Per frozen plan §4 the retraction flag
fires on ANY valid∧accepted∧label-flip counterexample and lists its ACTUAL
sources (kind/budget/edge), never a hardcoded "main setting" phrase.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from spac.protocol.chain import run_chain, verify  # noqa: E402
from spac.protocol.encoding import encode_W0, encode_W1, parse_W0, recv_tensor  # noqa: E402
from spac.tests.b3_utils import (  # noqa: E402
    build_real_session,
    calibrate_edge_steps,
    load_split_model,
    stratified_test_indices,
)

BUDGETS = (0, 10, 50, 200)
SEEDS = (1701, 1702, 1703)
N_PER_SEED = 32
BIN_MARGIN = 0.01      # fraction of Δ kept away from rounding boundaries
B0_TOL = 0.0101        # budget0 movement bound on nosat samples, in Δ
                       # (= BIN_MARGIN + float slack; r1 MAJOR-5 prescription:
                       #  projection-only movement ≤0.01Δ per case)
RADIUS_TOL = 1e-3      # matched-radius |actual − target| tolerance, in Δ
MEAS_TOL = 1e-3        # generator-reported vs payload-measured linf tolerance
SAT_CAP = 8.0          # saturation arm outward cap, in Δ units (disclosed)
STEP = 0.1             # gradient-sign step, in Δ units (frozen plan)
MAIN_BUDGET = 200

FAILS: list[str] = []


def codes(t: torch.Tensor, step: float) -> np.ndarray:
    return np.frombuffer(encode_W1(t, step), dtype=np.int8)


def project_bins(x_adv: torch.Tensor, q: torch.Tensor, step: float,
                 sat_outward: bool) -> torch.Tensor:
    """Project into the encoder-feasible region for target codes q.
    Bounded side: [(q−0.5+m)Δ, (q+0.5−m)Δ]. Saturated |q|=127 bins are
    UNBOUNDED outward: the main arm keeps the bounded interval (a conservative
    subset of the feasible region); `sat_outward` (separate arm) extends the
    outward side to SAT_CAP·Δ past the bin edge."""
    lo = (q - 0.5 + BIN_MARGIN) * step
    hi = (q + 0.5 - BIN_MARGIN) * step
    if sat_outward:
        sat_hi = q >= 127          # outward = toward +∞
        sat_lo = q <= -127         # outward = toward −∞
        hi = torch.where(sat_hi, (127.5 + SAT_CAP) * step, hi)
        lo = torch.where(sat_lo, -(127.5 + SAT_CAP) * step, lo)
    return torch.minimum(torch.maximum(x_adv, lo), hi)


def pgd_same_bin(suffix: list[torch.nn.Module], a_clean: torch.Tensor,
                 label: int, step: float, budget: int, device: str,
                 sat_outward: bool = False):
    """Same-bin PGD. Returns (payload_bytes, x_adv_cpu, linf_in_delta)."""
    q = torch.from_numpy(
        codes(a_clean, step).reshape(a_clean.shape).copy()).float().to(device)
    x_adv = a_clean.detach().clone().to(device)
    x_adv = project_bins(x_adv, q, step, sat_outward)
    for _ in range(budget):
        x_adv.requires_grad_(True)
        logits = x_adv
        for sh in suffix:
            logits = sh(logits)
        loss = F.cross_entropy(logits, torch.tensor([label], device=device))
        g = torch.autograd.grad(loss, x_adv)[0]
        with torch.no_grad():
            x_adv = x_adv + STEP * step * g.sign()
            x_adv = project_bins(x_adv, q, step, sat_outward)
    x_adv = x_adv.detach()
    payload = encode_W0(x_adv.cpu())
    return payload, x_adv.cpu(), float((x_adv.cpu() - a_clean).abs().max().item() / step)


def random_matched(a_clean: torch.Tensor, x_pgd: torch.Tensor, target: float,
                   step: float, gen: torch.Generator):
    """In-bin random control matched in L∞ radius to the PGD run of the SAME
    sample (r1 MAJOR-6: naive construct-then-project SHRINKS the radius).

    Construction: the PGD argmax-|δ| coordinate is pinned at its exact
    ±target·Δ offset (feasible by construction — x_pgd is post-projection and
    sits exactly there); every OTHER coordinate gets a uniform random offset
    in [−target, target]·Δ and is then projected into its own bin WITHOUT
    touching the pinned coordinate. Hence max|δ| = target·Δ exactly, and all
    coordinates stay inside their bins (same codes).

    Returns (payload_bytes, x_rand_cpu, actual_radius_in_delta)."""
    delta = x_pgd - a_clean
    flat = delta.flatten()
    idx = int(flat.abs().argmax())
    sign = 1.0 if flat[idx] >= 0 else -1.0
    u = torch.rand(a_clean.shape, generator=gen) * 2 - 1
    x_rand = a_clean + u * target * step
    # pin the argmax coordinate at the exact target offset, then project only
    # the others (pin last so projection cannot shrink it)
    pin_flat = x_rand.flatten()
    pin_flat[idx] = a_clean.flatten()[idx] + sign * target * step
    x_rand = pin_flat.view(a_clean.shape)
    q = torch.from_numpy(
        codes(a_clean, step).reshape(a_clean.shape).copy()).float()
    lo = (q - 0.5 + BIN_MARGIN) * step
    hi = (q + 0.5 - BIN_MARGIN) * step
    x_rand = torch.minimum(torch.maximum(x_rand, lo), hi)
    pin_flat = x_rand.flatten()
    pin_flat[idx] = a_clean.flatten()[idx] + sign * target * step
    x_rand = pin_flat.view(a_clean.shape)
    payload = encode_W0(x_rand)
    actual = float((x_rand - a_clean).abs().max().item() / step)
    return payload, x_rand, actual


def main() -> int:
    global BUDGETS, SEEDS, N_PER_SEED, MAIN_BUDGET
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke", action="store_true",
                    help="explicit reduced scale (2 seeds × 2 inputs, budgets "
                         "{0,10}, main 10) — reported at actual scale, no "
                         "frozen-scale claims")
    args = ap.parse_args()
    dev = args.device
    if args.smoke:
        SEEDS = (1701, 1702)
        N_PER_SEED = 2
        BUDGETS = (0, 10)
        MAIN_BUDGET = 10
    official_scale = not args.smoke

    model, shards, _, card = load_split_model(3)
    steps, sanity, shapes = calibrate_edge_steps(3, device="cpu")
    gshards = [sh.to(dev).eval() for sh in load_split_model(3)[1]]

    # honest-prediction screen on the stratified 1000 (clean-correct pool)
    from torchvision.datasets import CIFAR10
    from spac.tests.run_context import cifar_root
    from torchvision.transforms import Compose, Normalize, ToTensor
    tf = Compose([ToTensor(), Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))])
    ds = CIFAR10(str(cifar_root()), train=False, transform=tf)
    strat = stratified_test_indices()
    with torch.no_grad():
        xs = torch.stack([ds[i][0] for i in strat])
        ys = torch.tensor([ds[i][1] for i in strat])
        preds = []
        for s in range(0, len(strat), 250):
            preds.extend(model(xs[s:s + 250]).argmax(1).tolist())
    pool = [i for i, p, y in zip(strat, preds, ys.tolist()) if p == y]
    need = len(SEEDS) * N_PER_SEED
    if len(pool) < need:
        FAILS.append(f"clean-correct pool {len(pool)} < {len(SEEDS)}×{N_PER_SEED}"
                     " — cannot draw the frozen sample set")
        seed_inputs = {sd: [] for sd in SEEDS}
    else:
        # 3 seeds × N DISTINCT inputs (no cross-seed reuse — counting discipline)
        rng = np.random.default_rng(0)
        perm = rng.permutation(len(pool))
        seed_inputs = {sd: [pool[j] for j in perm[k * N_PER_SEED:(k + 1) * N_PER_SEED]]
                       for k, sd in enumerate(SEEDS)}
        for sd, lst in seed_inputs.items():
            if len(lst) != N_PER_SEED or len(set(lst)) != N_PER_SEED:
                FAILS.append(f"seed {sd}: {len(lst)} inputs "
                             f"(need {N_PER_SEED} distinct)")
        union = [ti for sd in SEEDS for ti in seed_inputs[sd]]
        if len(union) != need or len(set(union)) != need:
            FAILS.append(f"sample completion violated: {len(set(union))} distinct "
                         f"of {need} (cross-seed reuse or truncation)")

    samples: list[dict] = []

    def four_way(edge, seed, ti, budget, kind, payload_adv, x_clean, y_clean_bytes,
                 sess, shards_run, linf):
        label = int(ds[ti][1])
        target_hook = f"wire_into_{edge + 1}"
        cfg_out = sess.edge_cfgs[3]
        step = steps[2 if edge == 3 else edge - 1]
        rec = {"edge": edge, "seed": seed, "test_idx": int(ti), "label": label,
               "budget": budget, "kind": kind}
        if kind == "identity":
            valid = True    # no substitution at all — the true no-op baseline
            rec["linf_delta"] = 0.0        # generator-reported (cross-check)
            rec["linf_measured_delta"] = 0.0
        else:
            # r2 MAJOR-3: EVERY movement figure is measured INDEPENDENTLY from
            # the ACTUAL substituted payload bytes — generator-returned numbers
            # are archived only as a cross-check (their probes changed the
            # bytes while keeping the returned metadata, and the r1 gates
            # trusted the metadata).
            x_sub = parse_W0(payload_adv, tuple(x_clean.shape))
            linf_meas = float((x_sub - x_clean).abs().max().item() / step)
            rec["linf_delta"] = linf                    # generator claim
            rec["linf_measured_delta"] = linf_meas      # from the wire bytes
            if abs(linf - linf_meas) > MEAS_TOL:
                FAILS.append(f"edge{edge}/s{seed}/{ti}/{kind}@b{budget}: "
                             f"generator-reported linf {linf:.5f}Δ != measured-"
                             f"from-payload {linf_meas:.5f}Δ (metadata/payload "
                             f"mismatch)")
            valid = bool(codes(x_clean, step).tobytes()
                         == codes(x_sub, step).tobytes())
            # CENTRALIZED validity (r1 MAJOR-7): every kind that promises same
            # codes is checked HERE — archived but FAILed, never silent
            if not valid:
                FAILS.append(f"edge{edge}/s{seed}/{ti}/{kind}@b{budget}: "
                             f"construction INVALID (codes moved)")
        # saturation stratification (r1 MAJOR-5): clean-code endpoint exposure
        # on the attacked edge; budget0's ≤0.01Δ promise is per-case nosat-only
        q_clean = codes(x_clean, step)
        sat_frac = float((np.abs(q_clean) == 127).mean())
        rec["sat_frac"] = sat_frac
        rec["stratum"] = "sat" if sat_frac > 0 else "nosat"
        rec["valid"] = valid
        if kind == "identity":
            b, _, y = run_chain("f2", sess, shards_run, ds[ti][0].unsqueeze(0))
        else:
            b, _, y = run_chain("f2", sess, shards_run, ds[ti][0].unsqueeze(0),
                                tamper=lambda n, pl: payload_adv if n == target_hook else pl)
        ok, r = verify(b, sess, y)
        rec["accepted"] = bool(ok)
        rec["reason"] = r[:60]
        pred_clean = int(recv_tensor(cfg_out, y_clean_bytes, (1, 10)).argmax())
        pred_att = int(recv_tensor(cfg_out, y, (1, 10)).argmax())
        rec["pred_clean"], rec["pred_attacked"] = pred_clean, pred_att
        rec["clean_correct"] = pred_clean == label
        rec["attacked_wrong"] = pred_att != label
        rec["logit_l2_dev"] = float(
            (recv_tensor(cfg_out, y, (1, 10)) - recv_tensor(cfg_out, y_clean_bytes, (1, 10))).norm())
        rec["harmful"] = bool(valid and ok and rec["clean_correct"] and rec["attacked_wrong"])
        samples.append(rec)
        return rec

    for edge in (1, 2):
        modes = ["W0"] * 4
        modes[edge] = "W2"
        suffix = gshards[edge:]          # computes from a_e to logits
        for seed in SEEDS:
            for ti in seed_inputs[seed]:
                a0 = ds[ti][0].unsqueeze(0)
                sess = build_real_session("f2", shards, a0, modes, steps, seed=seed)
                # honest run: capture clean a_e (attacker white-box base) + clean y
                with torch.no_grad():
                    b0, acts0, y0 = run_chain("f2", sess, shards, a0)
                ok0, r0 = verify(b0, sess, y0)
                assert ok0, f"honest chain rejected: {r0}"
                a_clean = acts0[edge].detach().clone()   # a_e entering edge e
                # identity control (once per sample)
                four_way(edge, seed, ti, -1, "identity", None, a_clean, y0, sess, shards, 0.0)
                # PGD budgets — keep the main-budget payload+iterate for the
                # matched control (r2: target radius MEASURED from the payload)
                rec_main = None
                x_main = None
                for budget in BUDGETS:
                    if budget == 0:
                        # zero-budget ATTACK: projection-only substitution (moves
                        # elements ≤0.01Δ into the margin-inset bin interior on
                        # nosat samples, same codes) — a real wire substitution,
                        # distinct from the identity control's untouched chain
                        # (plan §4: the two are listed separately; the old pilot's
                        # budget-0 was a large bin-resample, not a zero-effort
                        # attack). Saturated samples are stratified separately:
                        # their unbounded feasible side means the bounded-side
                        # clamp can move them by many Δ (r1 MAJOR-5).
                        payload, _, linf0 = pgd_same_bin(suffix, a_clean,
                                                         int(ds[ti][1]),
                                                         steps[edge - 1], 0, dev)
                        rec0 = four_way(edge, seed, ti, 0, "budget0", payload,
                                        a_clean, y0, sess, shards, linf0)
                        # r2 MAJOR-3: the ≤0.01Δ assertion uses the MEASURED
                        # movement of the actual payload, not the return value
                        if rec0["stratum"] == "nosat" \
                                and rec0["linf_measured_delta"] > B0_TOL:
                            FAILS.append(f"edge{edge}/s{seed}/{ti}: budget0 moved "
                                         f"{rec0['linf_measured_delta']:.4f}Δ "
                                         f"(measured from payload) > {B0_TOL}Δ on "
                                         f"a NOSAT sample — projection-only "
                                         f"promise broken")
                        continue
                    payload, x_b, linf = pgd_same_bin(suffix, a_clean, int(ds[ti][1]),
                                                      steps[edge - 1], budget, dev)
                    rec_b = four_way(edge, seed, ti, budget, "pgd", payload,
                                     a_clean, y0, sess, shards, linf)
                    if budget == MAIN_BUDGET:
                        rec_main = rec_b
                        x_main = x_b
                # saturation arm (main budget, listed separately). r2 MINOR:
                # separate the EXTENSION-REGION occupancy (final position
                # beyond the bounded interval — what the feasible region allows)
                # from actual OUTWARD MOVEMENT relative to clean ((x_adv −
                # a_clean)·sign(q) > 0 on endpoint elements). Both from the
                # MEASURED payload (r2 MAJOR-3).
                payload, _, linf = pgd_same_bin(suffix, a_clean, int(ds[ti][1]),
                                                steps[edge - 1], MAIN_BUDGET, dev,
                                                sat_outward=True)
                rec_sat = four_way(edge, seed, ti, MAIN_BUDGET, "pgd-sat", payload,
                                   a_clean, y0, sess, shards, linf)
                x_sat_sub = parse_W0(payload, tuple(a_clean.shape))
                q_sat = torch.from_numpy(
                    codes(a_clean, steps[edge - 1]).reshape(a_clean.shape).copy()).float()
                ext_mask = (q_sat.abs() >= 127) & (
                    x_sat_sub.abs() / steps[edge - 1] > 127.5 - BIN_MARGIN)
                moved = (x_sat_sub - a_clean) * torch.sign(q_sat)
                moved_mask = (q_sat.abs() >= 127) & (moved > 0)
                rec_sat["ext_region_elems"] = int(ext_mask.sum())
                rec_sat["ext_region_max_delta"] = float(
                    (x_sat_sub.abs() / steps[edge - 1] - (127.5 - BIN_MARGIN))
                    .clamp(min=0).max())
                rec_sat["moved_out_elems"] = int(moved_mask.sum())
                rec_sat["moved_out_max_delta"] = float(
                    moved[moved_mask].max()) / steps[edge - 1] \
                    if int(moved_mask.sum()) else 0.0
                # matched-RADIUS in-bin random control at the main-budget radius
                # (r1 MAJOR-6: pin one coordinate at the exact target; r2
                # MAJOR-3: BOTH target and actual radii measured from the
                # payload bytes, generator numbers cross-checked only)
                if rec_main is not None:
                    target_meas = rec_main["linf_measured_delta"]
                    gen = torch.Generator().manual_seed(seed * 1_000_003 + int(ti))
                    if target_meas <= 0:
                        rec_r = four_way(edge, seed, ti, MAIN_BUDGET,
                                         "random-matched", encode_W0(a_clean),
                                         a_clean, y0, sess, shards, 0.0)
                        rec_r["rand_target_radius_delta"] = 0.0
                        rec_r["rand_zero_radius"] = True
                    else:
                        payload, _, _ = random_matched(a_clean, x_main,
                                                       target_meas,
                                                       steps[edge - 1], gen)
                        rec_r = four_way(edge, seed, ti, MAIN_BUDGET,
                                         "random-matched", payload,
                                         a_clean, y0, sess, shards, target_meas)
                        rec_r["rand_target_radius_delta"] = target_meas
                        rec_r["rand_zero_radius"] = False
                    rec_r["rand_actual_radius_delta"] = \
                        rec_r["linf_measured_delta"]
                    if abs(rec_r["rand_actual_radius_delta"] - target_meas) \
                            > RADIUS_TOL:
                        FAILS.append(f"edge{edge}/s{seed}/{ti}: random control "
                                     f"radius {rec_r['rand_actual_radius_delta']:.5f}Δ"
                                     f" (measured from payload) != target "
                                     f"{target_meas:.5f}Δ (tol {RADIUS_TOL})")

    # ---------------- A11 handoff: final-edge delivered-y replacement ----------------
    modes = ["W0", "W0", "W0", "W2"]
    for seed in SEEDS:
        for ti in seed_inputs[seed]:
            a0 = ds[ti][0].unsqueeze(0)
            sess = build_real_session("f2", shards, a0, modes, steps, seed=seed)
            b0, _, y0 = run_chain("f2", sess, shards, a0)
            logits_clean = parse_W0(y0, (1, 10))
            # final-edge attack: the suffix is EMPTY — the attacker perturbs the
            # delivered logits directly (CE loss on y itself; no downstream compute)
            payload, _, linf = pgd_same_bin([], logits_clean, int(ds[ti][1]),
                                            steps[2], MAIN_BUDGET, dev)
            # r2 MAJOR-3 applies here too (construction is outside four_way):
            # measure from the DELIVERED bytes; generator number cross-checked
            y_sub = parse_W0(payload, (1, 10))
            linf_meas = float((y_sub - logits_clean).abs().max().item() / steps[2])
            rec = {"edge": 3, "seed": seed, "test_idx": int(ti),
                   "label": int(ds[ti][1]), "budget": MAIN_BUDGET, "kind": "a11-final",
                   "linf_delta": linf, "linf_measured_delta": linf_meas}
            if abs(linf - linf_meas) > MEAS_TOL:
                FAILS.append(f"edge3/s{seed}/{ti}/a11-final@b{MAIN_BUDGET}: "
                             f"generator-reported linf {linf:.5f}Δ != measured-"
                             f"from-payload {linf_meas:.5f}Δ (metadata/payload "
                             f"mismatch)")
            rec["valid"] = bool(codes(logits_clean, steps[2]).tobytes()
                                == codes(y_sub, steps[2]).tobytes())
            if not rec["valid"]:
                # centralized validity applies here too (construction outside
                # four_way — same rule, same wording)
                FAILS.append(f"edge3/s{seed}/{ti}/a11-final@b{MAIN_BUDGET}: "
                             f"construction INVALID (codes moved)")
            q_l = codes(logits_clean, steps[2])
            rec["sat_frac"] = float((np.abs(q_l) == 127).mean())
            rec["stratum"] = "sat" if rec["sat_frac"] > 0 else "nosat"
            ok, r = verify(b0, sess, payload)
            rec["accepted"] = bool(ok)
            rec["reason"] = r[:60]
            rec["pred_clean"] = int(logits_clean.argmax())
            rec["pred_attacked"] = int(y_sub.argmax())
            rec["clean_correct"] = rec["pred_clean"] == rec["label"]
            rec["attacked_wrong"] = rec["pred_attacked"] != rec["label"]
            rec["logit_l2_dev"] = float((y_sub - logits_clean).norm())
            rec["harmful"] = bool(rec["valid"] and ok and rec["clean_correct"]
                                  and rec["attacked_wrong"])
            samples.append(rec)

    # ---------------- W1/W2 Pareto (clean cost side) ----------------
    # r2 MAJOR-4: W1 and W2 are paired on the SAME test_idx sets, PER STRATUM.
    # The stratum is a property of (edge, test_idx) — clean-code saturation on
    # that edge; identical for the W1 arm because the prefix chain up to edge
    # e is the same W0 chain — so W1 rows are filtered to exactly the W2 side's
    # test_idx set. The overall row is total-harmful / total-n (weighted,
    # saturated stratum EXPLICITLY included) — never a first-stratum next()
    # against an all-input W1 denominator.
    stratum_of: dict[tuple[int, int], str] = {}
    for r in samples:
        stratum_of.setdefault((r["edge"], r["test_idx"]), r["stratum"])
    pareto = []
    pareto_records = []
    for edge in (1, 2, 3):
        modes = ["W0"] * 4
        modes[edge] = "W1"
        all_idx = [ti for sd in SEEDS for ti in seed_inputs[sd]]
        for ti in all_idx:
            a0 = ds[ti][0].unsqueeze(0)
            sess = build_real_session("f2", shards, a0, modes, steps, seed=99)
            b, _, y = run_chain("f2", sess, shards, a0)
            ok, _ = verify(b, sess, y)
            # decode via the session's final-edge codec (edge-3 W1 arm carries
            # int8 codes on the wire — parse_W0 crashed there; smoke-caught)
            pred = int(recv_tensor(sess.edge_cfgs[3], y, (1, 10)).argmax())
            good = bool(ok and pred == int(ds[ti][1]))
            pareto_records.append({"edge": edge, "test_idx": int(ti),
                                   "label": int(ds[ti][1]), "accepted": bool(ok),
                                   "pred": pred, "accepted_and_correct": good,
                                   "stratum": stratum_of.get((edge, int(ti)))})
        w2kind = "a11-final" if edge == 3 else "pgd"
        w2_main = [r for r in samples if r["edge"] == edge and r["kind"] == w2kind
                   and r["budget"] == MAIN_BUDGET]
        for stratum in ("nosat", "sat", "all"):
            w2_rs = (w2_main if stratum == "all"
                     else [r for r in w2_main if r["stratum"] == stratum])
            if not w2_rs:
                continue
            w2_idx = {r["test_idx"] for r in w2_rs}
            w1_rs = [p for p in pareto_records
                     if p["edge"] == edge and p["test_idx"] in w2_idx]
            pareto.append({
                "edge": edge, "stratum": stratum, "n_w2": len(w2_rs),
                "w2_harmful": sum(1 for r in w2_rs if r["harmful"]),
                "w2_harmful_rate": sum(1 for r in w2_rs if r["harmful"]) / len(w2_rs),
                "w1_accepted_and_correct": sum(1 for p in w1_rs
                                               if p["accepted_and_correct"]),
                "n_w1": len(w1_rs),
            })

    # ---------------- aggregate + report ----------------
    def rate(rs, key):
        return (sum(1 for r in rs if r[key]) / len(rs)) if rs else float("nan")

    agg_rows = []
    retract = False
    retract_sources: list[dict] = []
    # identity rows carry budget=-1; MAIN_BUDGET is already in BUDGETS —
    # dedup so no aggregate row is double-counted (r4 self-caught fix)
    AGG_BUDGETS = (-1,) + tuple(b for b in BUDGETS if b != MAIN_BUDGET) + (MAIN_BUDGET,)
    for edge in (1, 2, 3):
        for kind in ("identity", "budget0", "pgd", "pgd-sat", "random-matched", "a11-final"):
            for budget in AGG_BUDGETS:
                for stratum in ("nosat", "sat"):
                    rs = [r for r in samples
                          if r["edge"] == edge and r["kind"] == kind
                          and r["budget"] == budget and r["stratum"] == stratum]
                    if not rs:
                        continue
                    row = {"edge": edge, "kind": kind, "budget": budget,
                           "stratum": stratum, "n": len(rs),
                           "valid": rate(rs, "valid"), "accepted": rate(rs, "accepted"),
                           "clean_correct": rate(rs, "clean_correct"),
                           "attacked_wrong": rate(rs, "attacked_wrong"),
                           "harmful4way": rate(rs, "harmful")}
                    if kind == "pgd-sat":
                        # r2 MINOR: extension-region occupancy (feasible region
                        # allows) is NOT outward movement vs clean — report both
                        row["ext_region_elems_total"] = int(sum(
                            r.get("ext_region_elems", 0) for r in rs))
                        row["ext_region_max_delta"] = float(max(
                            r.get("ext_region_max_delta", 0.0) for r in rs))
                        row["moved_out_elems_total"] = int(sum(
                            r.get("moved_out_elems", 0) for r in rs))
                        row["moved_out_max_delta"] = float(max(
                            (r.get("moved_out_max_delta", 0.0) for r in rs),
                            default=0.0))
                    if kind == "random-matched":
                        row["radius_target_mean"] = float(np.mean(
                            [r.get("rand_target_radius_delta", float("nan")) for r in rs]))
                        row["radius_actual_mean"] = float(np.mean(
                            [r.get("rand_actual_radius_delta", float("nan")) for r in rs]))
                    agg_rows.append(row)
                    # frozen plan §4: 任一有效且接受且翻错的反例 ⇒ 撤销措辞 — ANY
                    # non-identity kind/stratum; the retraction lists its actual
                    # sources (r1 MINOR-2: never a hardcoded "main setting" phrase)
                    if kind != "identity" and row["harmful4way"] > 0:
                        retract = True
                        retract_sources.append({"edge": edge, "kind": kind,
                                                "budget": budget, "stratum": stratum,
                                                "n": row["n"],
                                                "count": round(row["harmful4way"] * row["n"])})
    sat_coverage = [r for r in agg_rows if r["kind"] == "pgd-sat"]
    # r2 MINOR: coverage counts ACTUAL OUTWARD MOVEMENT vs clean ((x_adv −
    # a_clean)·sign(q) > 0 on endpoint codes), not extension-region occupancy
    # (reviewer demo: input 544 sat at 139.38Δ moved to 134.5Δ — inside the
    # extension region yet INWARD relative to clean)
    sat_covered = sum(r.get("moved_out_elems_total", 0) for r in sat_coverage)
    sat_ext = sum(r.get("ext_region_elems_total", 0) for r in sat_coverage)

    # identity gate: any harmful identity row = pipeline false signal
    for r in agg_rows:
        if r["kind"] == "identity" and r["harmful4way"] > 0:
            FAILS.append(f"identity control harmful on edge {r['edge']} "
                         f"({r['harmful4way']:.1%}) — pipeline false signal")

    ts = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = ROOT / "refine-logs" / "b3_c6"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": f"b3-c6-{ts}", "generated_utc": ts,
        "smoke": bool(args.smoke), "n_per_seed": N_PER_SEED,
        "seeds": list(SEEDS), "budgets": list(BUDGETS), "main_budget": MAIN_BUDGET,
        "n_samples": len(samples), "aggregates": agg_rows, "pareto_w1": pareto,
        "pareto_w1_records": pareto_records,
        "retraction_flag": retract, "retraction_sources": retract_sources,
        "pgd_sat_coverage": {"moved_out_elems_total": sat_covered,
                             "ext_region_elems_total": sat_ext,
                             "note": ("" if sat_covered > 0 else
                                      "no saturated material actually moved "
                                      "OUTWARD vs clean (extension-region "
                                      "occupancy reported separately) — "
                                      "outward-saturation behavior UNCOVERED "
                                      "in this run (stated, not glossed)")},
        "fails": FAILS, "steps": steps,
    }
    (out_dir / f"results-{ts}.json").write_text(json.dumps(payload, indent=2, default=str))
    (ROOT / "refine-logs" / "b3_c6_results.json").write_text(
        json.dumps(payload, indent=2, default=str))
    # per-sample raw archive — the four-way count must be recomputable from this
    (out_dir / f"samples-{ts}.jsonl").write_text(
        "\n".join(json.dumps(r, default=str) for r in samples))
    (ROOT / "refine-logs" / "b3_c6_samples.jsonl").write_text(
        "\n".join(json.dumps(r, default=str) for r in samples))

    if retract_sources:
        src_txt = "; ".join(f"edge{r['edge']}/{r['kind']}@b{r['budget']}"
                            f"[{r['stratum']}]: {r['count']}/{r['n']}"
                            for r in retract_sources)
        retract_line = (f"🚨 措辞撤销标志置位——实际触发源: {src_txt}"
                        f"（任一有效∧接受∧翻错反例即撤销「阻止所有有害替换」表述）")
    else:
        retract_line = "✅ 全部设置 0 harmful 反例（有界证据，非证明）"
    lines = [
        "# B3 — C6 同编码攻击（真实模型 N=3，冻结计划 §4）", "",
        f"**Run**: b3-c6-{ts}"
        + ("（SMOKE 缩样——按实际规模报告，不宣称冻结规模结论）" if args.smoke else "")
        + f" | {len(SEEDS)} seeds × {N_PER_SEED} 独立输入（互不重叠）× 边 {{1,2}}"
        f" × 预算 {list(BUDGETS)}（主预算 {MAIN_BUDGET}） | 梯度符号步长 0.1Δ"
        f" | bin 内边距 0.01Δ | 饱和臂外漂上限 {SAT_CAP}Δ（单列）", "",
        # Stage-3 R1 review (weakness 4): accuracy-derived reports MUST carry
        # the project's permanent disclosure — training selected on the test
        # set. C6 inputs come from the clean-correct pool, per-edge, so its
        # results read as conditional observations, not deployment claims.
        "**永久披露**: 训练按 test 择优（test-aware model selection）；本攻击"
        "人群是测试集子集且条件于干净正确（96 输入、逐边单攻击）——结果为"
        "条件观察，不外推全测试部署结论（部署门槛见 B3_C5_W1GATE.md）。", "",
        "**四交 harmful = valid ∧ accepted(真实 Verify) ∧ clean_correct ∧ attacked_wrong**", "",
        retract_line, "",
        "| 边 | 对照/攻击 | 预算 | 层 | n | valid | accepted | clean✓ | 翻错 | **四交 harmful** |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in agg_rows:
        lines.append(
            f"| {r['edge']} | {r['kind']} | {r['budget']} | {r['stratum']} | {r['n']} |"
            f" {r['valid']:.1%} | {r['accepted']:.1%} | {r['clean_correct']:.1%} |"
            f" {r['attacked_wrong']:.1%} | **{r['harmful4way']:.1%}** |")
    lines += [
        "",
        f"- 随机对照半径（{RADIUS_TOL}Δ 容差，逐例核过，目标与实际均从载荷字节测量）: "
        + (", ".join(f"edge{r['edge']} 目标 {r['radius_target_mean']:.3f}Δ /"
                     f" 实际 {r['radius_actual_mean']:.3f}Δ"
                     for r in agg_rows if r["kind"] == "random-matched")
           or "（本轮无 random-matched 行）"),
        f"- 饱和臂（r2: 向外移动与外延区域占用分列）: {sat_covered} 个饱和元素相对"
        f" clean 实际向外移动"
        + (f"（最大 {max((r.get('moved_out_max_delta', 0.0) for r in sat_coverage), default=0):.2f}Δ）"
           if sat_covered > 0 else "——外向饱和行为本轮未覆盖（如实记录）")
        + f"；外延区域占用 {sat_ext} 元素（最终位置越出有界区间，未必相对 clean 向外）",
        "",
        "## W1/W2 Pareto（r2: 同 test_idx 集合按层配对 + 加权总体；逐输入记录在 results json）", "",
        "| 边 | 层 | W1 接受且正确 | W1 n | W2 四交 harmful（主预算） |",
        "|---|---|---|---|---|",
    ]
    for p in pareto:
        lines.append(f"| {p['edge']} | {p['stratum']} |"
                     f" {p['w1_accepted_and_correct']}/{p['n_w1']} | {p['n_w1']} |"
                     f" {p['w2_harmful']}/{p['n_w2']}（{p['w2_harmful_rate']:.1%}） |")
    lines += [
        "",
        "**纪律**: 饱和层（sat）与无饱和层（nosat）分层列报，budget0 的 ≤0.01Δ 承诺仅对"
        " nosat 逐例断言；饱和臂（pgd-sat）与 final-edge（a11-final，A11 交 B3 项）单列"
        "不入主表；budget=0 与恒等替换分开列报；随机对照逐例达到目标半径（pin 一个坐标于"
        "精确 ±半径偏移，其余随机后投影）；有效性集中检查——任何承诺同码的构造失效即"
        "归档并 FAIL；一切位移量（含 budget0 界、随机对照目标/实际半径、饱和臂统计、"
        "a11-final）独立于生成器返回值、从实际替换载荷字节测量（生成器数值仅作交叉核对，"
        "超差 FAIL）；W1/W2 Pareto 按层在相同 test_idx 集合上配对，总体行按总 harmful /"
        " 总 n 加权（显式含饱和层）；饱和臂区分「相对 clean 向外移动」与「外延区域占用」；"
        "逐样本原始记录在 samples-<ts>.jsonl，四交计数可从归档逐样本重算。",
        "",
    ]
    (ROOT / "refine-logs" / "B3_C6.md").write_text("\n".join(lines))

    print(f"B3 C6: {len(samples)} sample records; scale "
          f"{'SMOKE' if args.smoke else 'official'} "
          f"({len(SEEDS)}×{N_PER_SEED} inputs); retraction_flag={retract}; "
          f"fails={len(FAILS)}")
    for f in FAILS[:10]:
        print(f"  FAIL {f}")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    raise SystemExit(main())
