"""B3 — C8 near-boundary two-mode FRR audit (paper-phase run; plan v2 P4.20).

Question: do near-boundary activations false-reject under (a) the reference
FORWARDING protocol (u minted from the RECEIVED bytes) vs (b) receiver-side
re-derivation of the authenticated codes under different receiver arithmetic
— and does near-boundary selection move the two modes apart?

Populations (frozen selection rule, archived per input — ALL 10,000 scores
are archived so bottom-300 membership is reproducible):
  NEAR = the 300 full-test (10,000) inputs with the SMALLEST min-element
         boundary distance (in Delta, over output edges 1-2 of the reference
         CPU-fp32 honest execution, frozen per-edge steps) — deterministic
         rank, ties by test index;
  ORD  = the standard stratified 30/class x 10 population (C5's legal-FRR
         population) for contrast.

Mode (a) forwarding (GATE = 0 honest verifier rejects at official scale):
full run_chain + verify, arms {all-W0, all-W1, default-W2} x {NEAR, ORD}.
EXECUTION ERRORS are counted and archived separately from verifier rejects
and fail the run at ANY scale. The all-W1 arm's delivered payload is read
out per input ONLY when the chain executed (no stale-payload reuse).
The architectural claim under test: the failure class is eliminated because
the receiver mints u from the received bytes instead of re-deriving them.

Mode (b) re-derivation (MEASUREMENT, not a gate; per-edge code-mismatch
measurement — NOT an independent chain re-execution through Verify): sender =
reference CPU-fp32 activations per population (captured ONCE, archived, and
reused for both the measurement and the npz); the receiver re-derives the
authenticated codes by decoding the wire payload -> casting through the
receiver arithmetic {cpu-fp32, cpu-fp16, cuda-fp16} -> casting back to fp32
-> re-encoding; an input "digest-mismatches" when ANY element code flips.
Variants: W1 payload (int8 codes, dequant -> cast -> re-encode) and W2 payload
(floats, parse -> cast -> re-encode). Reported as element flip rate AND
input-level mismatch rate (FRR_b) with rule-of-three 95% bounds, plus PER-INPUT
flip counts archived. cpu-fp32 is the identity control. A cuda receiver arm
that cannot run is recorded as a MISSING arm, never faked.

Accuracy effect (descriptive): Plain vs all-W1 deployment readout predictions
on BOTH populations, from the mode-(a) all-W1 chains' delivered payloads;
Plain predictions are archived per input (review round fix: the table must be
reproducible from the archive alone). Permanent disclosure: checkpoint
selected on test; paired descriptive only.

The OLD submission's near-boundary FRR of 0.35-0.50 stays visible BESIDE these
results in the paper — kept, not reinterpreted, and mode (b) is NOT presented
as a numerical reproduction or established explanation of that figure (the
quantities differ: per-edge any-element code mismatch under a stated rule vs
end-to-end rejection).

Imported check propagation: boundary_distance_selfcheck() reports through
b3_c5_numeric.FAILS; those failures are propagated into this run's gate.

--smoke: 3/class ORD, top-30 NEAR, receiver arms {cpu-fp32, cpu-fp16} only.
Official gates are NOT claimed at smoke scale.

Run:  python3 spac/tests/b3_c8_nearfrr.py [--device cuda:0] [--smoke]
Writes refine-logs/<scheme>/b3_c8/{results,selection,samples,perinput-b,plain}-<UTC>
.json[l] (+fixed copy), acts-<UTC>.npz, B3_C8.md. Exit semantics (review
round 2): 0 = completed execution, gates pass; 1 = completed execution with
a frozen-gate failure; 2 = INCOMPLETE execution (any chain/readout/mode-(b)
execution error at any scale, or a missing mode-b receiver arm at official
scale) — partial evidence is archived before the nonzero exit. A forwarding
row's official gate is evaluated only when EVERY requested input has a
completed verifier decision (missing descriptive readouts stay separate:
they are not honest rejects and do not gate the forwarding row, but they do
mark the accuracy phase and the run incomplete). The missing receiver arm is
always named by its ARITHMETIC (cuda-fp16) with the requested device
recorded separately — the cpu-fp16 receiver executes regardless of --device.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from spac.protocol.chain import run_chain, verify  # noqa: E402
from spac.protocol.encoding import (  # noqa: E402
    encode_W0,
    encode_W1,
    parse_W0,
    recv_tensor,
)
from spac.tests import b3_c5_numeric as _c5  # noqa: E402
from spac.tests.run_context import runtime
from spac.tests.b3_utils import (  # noqa: E402
    CKPT,
    build_real_session,
    calibrate_edge_steps,
    load_split_model,
    sha256_file,
    stratified_test_indices,
)
from spac.tests.b3_c5_numeric import (  # noqa: E402
    FROZEN_STRIDES,
    actual_stage_strides,
    actual_structure,
    boundary_distance,
    boundary_distance_selfcheck,
    codes_of,
    eval_accuracy,
    test_dataset,
)

NEAR_N = 300            # frozen: bottom-300 by min boundary distance
ORD_PER_CLASS = 30      # frozen: stratified 30/class x 10 (C5 population)
SMOKE_NEAR_N = 30
SMOKE_PER_CLASS = 3

FAILS: list[str] = []
NOTES: list[str] = []
MISSING_ARMS: list[str] = []


def fail(msg: str) -> None:
    FAILS.append(msg)


def cp_upper_95(k: int, n: int):
    """One-sided 95% Clopper-Pearson upper bound for k events in n trials
    (reported for cells with honest rejects; None if scipy is unavailable —
    rule-of-three remains the 0-event case)."""
    try:
        from scipy import stats  # noqa: PLC0415
    except ImportError:
        return None
    if n <= 0:
        return None
    if k >= n:
        return 1.0
    return float(stats.beta.ppf(0.95, k + 1, n - k))


def select_near(ds, shards, steps, near_n: int, batch: int = 250):
    """Rank the full test set by min-element boundary distance (Delta) over
    output edges 1-2 of the reference cpu-fp32 execution; return (top-n
    selection, ALL 10,000 scores). Streaming: only per-input mins are kept,
    never the full activations."""
    mins: list[float] = []
    arg_edge: list[int] = []
    n_edges = 2
    with torch.no_grad():
        for s in range(0, 10000, batch):
            xs = torch.stack([ds[i][0] for i in range(s, min(s + batch, 10000))])
            x = xs
            for j, sh in enumerate(shards[:n_edges]):
                x = sh(x)
                if j < n_edges:
                    bd = boundary_distance((x / steps[j]).flatten(1))
                    m = bd.min(dim=1).values
                    if j == 0:
                        cur_min, cur_edge = m.clone(), torch.ones_like(m, dtype=torch.long)
                    else:
                        upd = m < cur_min
                        cur_min = torch.where(upd, m, cur_min)
                        cur_edge = torch.where(upd, torch.full_like(cur_edge, j + 1),
                                               cur_edge)
            mins.extend(cur_min.tolist())
            arg_edge.extend(cur_edge.tolist())
    order = sorted(range(len(mins)), key=lambda i: (mins[i], i))[:near_n]
    sel = [{"test_idx": int(i), "min_boundary_dist_delta": mins[i],
            "argmin_edge": int(arg_edge[i])} for i in order]
    all_scores = [{"test_idx": int(i), "min_boundary_dist_delta": mins[i],
                   "argmin_edge": int(arg_edge[i])} for i in range(len(mins))]
    return sel, all_scores


def capture_two_edges(shards, indices, batch: int = 250):
    """Reference cpu-fp32 activations on output edges 1-2 for the given
    indices (captured ONCE per population; reused for mode (b) and the npz).
    Ordering: rows follow the given index list exactly."""
    ds = test_dataset()
    e1s, e2s = [], []
    with torch.no_grad():
        for s in range(0, len(indices), batch):
            xs = torch.stack([ds[i][0] for i in indices[s:s + batch]])
            a1 = shards[0](xs)
            a2 = shards[1](a1)
            e1s.append(a1.cpu())
            e2s.append(a2.cpu())
    return torch.cat(e1s), torch.cat(e2s)


def rederive_codes(codes_np: np.ndarray, shape, step: float, dev: str,
                   half: bool) -> np.ndarray:
    """Receiver-side re-derivation of W1 authenticated codes: decode the wire
    payload (dequant), cast through the receiver arithmetic, cast back to
    fp32, re-encode. cpu-fp32 is the identity control (roundtrip)."""
    t = torch.from_numpy(codes_np.astype(np.float32) * step).reshape(shape)
    if dev.startswith("cuda"):
        t = t.to(dev)
    if half:
        t = t.to(torch.float16)
    t = t.to("cpu").to(torch.float32)
    return np.frombuffer(encode_W1(t.unsqueeze(0) if t.dim() else t, step),
                         dtype=np.int8)


def rederive_codes_w2(payload: bytes, shape, step: float, dev: str,
                      half: bool) -> np.ndarray:
    """W2 variant: the wire carries floats; the receiver parses, casts through
    its arithmetic, and re-encodes the lossy int8 projection."""
    t = parse_W0(payload, shape)
    if dev.startswith("cuda"):
        t = t.to(dev)
    if half:
        t = t.to(torch.float16)
    t = t.to("cpu").to(torch.float32)
    return np.frombuffer(encode_W1(t, step), dtype=np.int8)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--scheme", choices=("s", "f2"), default="s",
                    help="recursive state (s, manuscript) or predecessor tag (f2, historical control)")
    args = ap.parse_args()
    logs = ROOT / "refine-logs" / args.scheme
    if args.smoke:
        logs = logs / "smoke"
    dev = args.device
    near_n = SMOKE_NEAR_N if args.smoke else NEAR_N
    per_class = SMOKE_PER_CLASS if args.smoke else ORD_PER_CLASS
    official = not args.smoke

    # ---------------- 1. asset verification (C5 gate reuse) ----------------
    model, shards3, _, card = load_split_model(3)
    sha = sha256_file(CKPT)
    if sha != card["checkpoint"]["sha256"]:
        fail(f"checkpoint sha256 mismatch: {sha[:16]}…")
    strides = actual_stage_strides(model)
    structure = actual_structure(model)
    if strides != FROZEN_STRIDES:
        fail(f"loaded strides {strides} != frozen {FROZEN_STRIDES}")
    boundary_distance_selfcheck()
    FAILS.extend(f"[c5-imported] {m}" for m in _c5.FAILS)  # propagation (review fix 1)

    # ---------------- 2. frozen calibration + sanity ----------------
    steps, sanity, shapes = calibrate_edge_steps(3, device="cpu")
    for i, s in enumerate(sanity, start=1):
        if s["utilization"] < 8 or s["roundtrip"] < 0.99:
            fail(f"quant_sanity edge {i}: {s}")

    # ---------------- 3. populations (frozen selection) --------------------
    ds = test_dataset()
    near_sel, all_scores = select_near(ds, shards3, steps, near_n)
    near_idx = [r["test_idx"] for r in near_sel]
    ord_idx = stratified_test_indices(per_class=per_class)
    populations = {"NEAR": near_idx, "ORD": ord_idx}

    # ---------------- 4. mode (a): forwarding protocol (gate) --------------
    arms = [(["W0"] * 4, "all-W0"),
            (["W0", "W1", "W1", "W1"], "all-W1(edges1-3)"),
            (["W0", "W2", "W2", "W2"], "default-W2(float-channel)")]
    fwd_rows = []
    chain_records = []
    readout_preds: dict[tuple, int] = {}
    for pop_name, idx in populations.items():
        for modes, name in arms:
            n_ok = n_rej = n_exc = n_ro = 0
            reasons: dict[str, int] = {}
            for k, ti in enumerate(idx):
                a0 = ds[ti][0].unsqueeze(0)
                kind = "accept"
                try:  # session construction runs the real shards (shape
                    # probing) — a compute failure there is an execution
                    # error with a record, never outside the archive
                    # (review round 2 fix)
                    sess = build_real_session(args.scheme, shards3, a0, modes, steps,
                                              seed=800 + k)
                    b, _, y = run_chain(args.scheme, sess, shards3, a0)
                    ok, r = verify(b, sess, y)
                    if not ok:
                        kind = "reject"
                except Exception as e:  # noqa: BLE001 — crashes are NOT honest rejects
                    ok, r = False, f"EXC {type(e).__name__}: {e}"
                    kind = "error"
                n_ok += int(ok)
                if not ok:
                    if kind == "error":
                        n_exc += 1
                    else:
                        n_rej += 1
                    reasons[r[:60]] = reasons.get(r[:60], 0) + 1
                rec = {"population": pop_name, "test_idx": int(ti),
                       "label": int(ds[ti][1]), "arm": name,
                       "accepted": bool(ok), "outcome": kind, "reason": r[:80]}
                # W1 readout ONLY from a payload this input's chain delivered
                # (review fix: no stale-y reuse after a failed chain).
                # A readout failure is an EXECUTION error: counted, failing
                # the run at any scale and marking the accuracy phase
                # incomplete — but NOT an honest verifier reject and NOT a
                # forwarding-gate outcome (review round 2 fix).
                if name == "all-W1(edges1-3)" and kind != "error":
                    try:
                        readout = recv_tensor(sess.edge_cfgs[3], y,
                                              tuple(sess.edge_shapes[3]))
                        pred = int(readout.argmax(dim=1)[0])
                        rec["pred_w1_readout"] = pred
                        readout_preds[(pop_name, ti)] = pred
                    except Exception as e:  # noqa: BLE001
                        rec["pred_w1_readout"] = None
                        rec["readout_error"] = f"{type(e).__name__}: {e}"
                        rec["outcome"] = "error"
                        n_ro += 1
                elif name == "all-W1(edges1-3)":
                    rec["pred_w1_readout"] = None
                chain_records.append(rec)
            # execution errors are NOT completed verifier decisions (review
            # round 3 fix): the denominator counts decided inputs only
            completed = n_ok + n_rej
            complete = completed == len(idx)
            # Official gate requires EVERY requested input's completed
            # verifier decision (review round 2 fix). Missing readouts stay
            # OUT of this completeness test: they are not verifier outcomes.
            upper = 3.0 / len(idx) if (complete and n_rej == 0) else None
            fwd_rows.append({"population": pop_name, "arm": name, "n": len(idx),
                             "requested_n": len(idx), "completed_n": completed,
                             "accepted": n_ok, "rejected_honest": n_rej,
                             "execution_errors": n_exc,
                             "readout_errors": n_ro,
                             "rule_of_three_95pct_upper": upper,
                             "clopper_pearson_95pct_upper":
                                 (None if (n_rej == 0 or not complete)
                                  else cp_upper_95(n_rej, len(idx))),
                             "conditional_bound_completed_inputs":
                                 (3.0 / completed if (not complete and n_rej == 0
                                                      and completed > 0) else None),
                             "frozen_gate_evaluated": bool(official and complete),
                             "reasons": reasons})
            if n_rej > 0 and official:
                fail(f"forwarding FRR {pop_name}/{name}: {n_rej}/{len(idx)} "
                     f"honest verifier rejects (gate: 0 at official scale)")
            if n_exc > 0:  # incomplete execution fails the run at ANY scale
                fail(f"forwarding FRR {pop_name}/{name}: {n_exc}/{len(idx)} "
                     f"execution errors — incomplete execution is not a gate "
                     f"outcome (smoke included)")
            if n_ro > 0:  # readout execution errors: run incomplete, accuracy
                # phase incomplete — but NOT verifier rejects / gate outcomes
                fail(f"forwarding {pop_name}/{name}: {n_ro}/{len(idx)} readout "
                     f"execution errors — accuracy phase incomplete; run marked "
                     f"incomplete (separate from verifier rejects and the "
                     f"forwarding gate)")
            if n_rej == 0 and n_exc == 0 and not official:
                NOTES.append(f"forwarding FRR smoke scale {pop_name}/{name} "
                             f"n={len(idx)} — frozen gate NOT evaluated")

    # ---------------- 5. mode (b): re-derivation (measurement) -------------
    recv_specs = [("cpu", False, "cpu-fp32"), ("cpu", True, "cpu-fp16")]
    # Review round 2 fix: the missing arm is named by its ARITHMETIC
    # (cuda-fp16) with the requested device recorded separately — cpu-fp16
    # always executes regardless of --device; and a usable-looking device
    # name is validated by an actual allocation/compute/transfer probe on
    # the SELECTED ordinal, not by global cuda.is_available() alone.
    cuda_ok = False
    if dev.startswith("cuda") and torch.cuda.is_available():
        try:
            _p = torch.zeros(64, device=dev).to(torch.float16)
            _p = (_p * 2).cpu()      # compute on the selected ordinal + D2H
            del _p
            cuda_ok = True
        except Exception as e:  # noqa: BLE001 — ordinal may be unusable
            MISSING_ARMS.append(
                f"mode-b receiver cuda-fp16 (requested device {dev!r} failed "
                f"validation: {type(e).__name__}: {e})")
    else:
        MISSING_ARMS.append(
            f"mode-b receiver cuda-fp16 (no usable CUDA device; requested "
            f"--device {dev!r})")
    if cuda_ok:
        recv_specs.append((dev, True, f"{dev}-fp16"))
        NOTES.append(f"mode-b cuda receiver arm executed on {dev} (fp16)")
    else:
        NOTES.append("mode-b receiver cuda-fp16 arm NOT EXECUTED — reported "
                     "as missing, never faked (cpu-fp32 / cpu-fp16 ran)")
    if official and MISSING_ARMS:
        fail(f"official run incomplete: missing mode-b arms {MISSING_ARMS} "
             f"(A9 minimum coverage: cpu-fp32, cpu-fp16, cuda-fp16)")

    _, shards_ref, _, _ = load_split_model(3)
    rd_rows = []
    rd_per_input = []
    acts_by_pop: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    mode_b_errors = 0
    for pop_name, idx in populations.items():
        try:
            a1, a2 = capture_two_edges(shards_ref, idx)   # captured ONCE, reused
        except Exception as e:  # noqa: BLE001 — preserve earlier evidence
            fail(f"mode-b {pop_name}: activation capture execution error "
                 f"({type(e).__name__}: {e}) — rows omitted, run incomplete")
            mode_b_errors += 1
            continue
        acts_by_pop[pop_name] = (a1, a2)
        acts = {1: a1, 2: a2}
        for edge in (1, 2):
            step = steps[edge - 1]
            sender_w1 = torch.stack(
                [torch.from_numpy(codes_of(x.unsqueeze(0), step).copy())
                 for x in acts[edge]])                      # (n, M) int8
            sender_w2_payload = [encode_W0(x.unsqueeze(0)) for x in acts[edge]]
            for rdev, half, rlabel in recv_specs:
                for wire in ("W1", "W2"):
                    try:  # mode-(b) execution errors are INCOMPLETE
                        # execution, not FRR gate failures; completed cells
                        # are preserved (review round 2 fix)
                        flips_elem = 0
                        mism = 0
                        total_elem = 0
                        for j in range(len(idx)):
                            if wire == "W1":
                                sent = sender_w1[j].numpy()
                                red = rederive_codes(sent, sent.shape, step,
                                                     rdev, half)
                            else:
                                pl = sender_w2_payload[j]
                                shape = acts[edge][j].shape
                                sent = np.frombuffer(
                                    encode_W1(acts[edge][j].unsqueeze(0), step),
                                    dtype=np.int8)
                                red = rederive_codes_w2(pl, shape, step,
                                                        rdev, half)
                            ne = int((sent != red).sum())
                            flips_elem += ne
                            total_elem += sent.size
                            mism += int(ne > 0)
                            rd_per_input.append({
                                "population": pop_name,
                                "test_idx": int(idx[j]),
                                "edge": edge, "wire": wire, "receiver": rlabel,
                                "flips_elem": ne, "n_elem": int(sent.size),
                                "mismatch": bool(ne)})
                        upper = 3.0 / len(idx) if mism == 0 else 1.0
                        rd_rows.append({
                            "population": pop_name, "edge": edge, "wire": wire,
                            "receiver": rlabel, "n": len(idx),
                            "element_flip_rate": flips_elem / total_elem,
                            "input_mismatch": mism,
                            "FRR_b": mism / len(idx),
                            "rule_of_three_95pct_upper": upper,
                        })
                    except Exception as e:  # noqa: BLE001
                        fail(f"mode-b {pop_name}/e{edge}/{wire}/{rlabel} "
                             f"execution error ({type(e).__name__}: {e}) — "
                             f"row omitted, run incomplete")
                        mode_b_errors += 1

    # ---------------- 6. accuracy effect (descriptive, from (a) chains) ----
    acc_rows = []
    plain_records = []
    plain_errors = 0
    for pop_name, idx in populations.items():
        have = [ti for ti in idx if (pop_name, ti) in readout_preds]
        n_missing = len(idx) - len(have)
        if not have:
            acc_rows.append({"population": pop_name, "requested_n": len(idx),
                             "completed_n": 0, "missing_readouts": n_missing,
                             "note": "no executed all-W1 readouts — accuracy "
                                     "row omitted"})
            continue
        # Plain predictions for EXACTLY the same indices (archived per input).
        # A Plain-phase failure is an EXECUTION error (review round 3 fix):
        # everything gathered so far is still archived below, the accuracy
        # phase is marked incomplete, and the run exits 2.
        try:
            acc_plain_pop, preds_plain_pop, _ = eval_accuracy(model, have, "cpu")
        except Exception as e:  # noqa: BLE001
            fail(f"accuracy {pop_name}: plain-evaluation execution error "
                 f"({type(e).__name__}: {e}) — accuracy row omitted, run "
                 f"incomplete")
            plain_errors += 1
            acc_rows.append({"population": pop_name, "requested_n": len(idx),
                             "completed_n": 0, "missing_readouts": n_missing,
                             "note": "plain-evaluation execution error — "
                                     "accuracy row omitted"})
            continue
        for ti, p in zip(have, preds_plain_pop):
            plain_records.append({"population": pop_name, "test_idx": int(ti),
                                  "label": int(ds[ti][1]), "pred_plain": int(p)})
        preds_w1 = [readout_preds[(pop_name, ti)] for ti in have]
        labels = [int(ds[ti][1]) for ti in have]
        acc_w1 = float(np.mean([p == l for p, l in zip(preds_w1, labels)]))
        agree = float(np.mean([a == b for a, b in zip(preds_w1, preds_plain_pop)])) * 100
        row = {
            "population": pop_name,
            "requested_n": len(idx), "completed_n": len(have),
            "missing_readouts": n_missing,
            "n": len(have),
            "plain_acc": acc_plain_pop, "w1_readout_acc": acc_w1,
            "drop_pp": (acc_plain_pop - acc_w1) * 100,
            "pred_agreement_pct": agree, "descriptive": True,
        }
        if n_missing:
            NOTES.append(f"accuracy {pop_name}: {n_missing}/{len(idx)} inputs "
                         "missing executed W1 readouts — row covers the "
                         "completed subset only")
        acc_rows.append(row)

    # ---------------- report ----------------
    # Exit semantics (review round 2): 2 = INCOMPLETE execution (chain /
    # readout / mode-b errors at any scale, or missing official mode-b
    # arms); 1 = completed run with frozen-gate failure; 0 = completed,
    # gates pass. Archives below are written in every case.
    exec_errors_total = (sum(r["execution_errors"] for r in fwd_rows)
                         + sum(r["readout_errors"] for r in fwd_rows)
                         + mode_b_errors + plain_errors)
    if exec_errors_total > 0 or (official and MISSING_ARMS):
        status, exit_code = "INCOMPLETE (execution errors / missing arms)", 2
    elif not FAILS:
        status, exit_code = "EXECUTED", 0
    else:
        status, exit_code = "EXECUTED (gate failure)", 1

    ts = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = logs / "b3_c8"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "scheme": args.scheme, "environment": runtime(dev),
        "run_id": f"c8-nearfrr-{ts}", "generated_utc": ts, "status": status,
        "smoke": bool(args.smoke), "requested_device": dev,
        "selection_rule": ("bottom-N of full test 10,000 by min-element boundary "
                           "distance (Delta) over output edges 1-2, reference "
                           "cpu-fp32, frozen steps; ties by test index"),
        "populations": {"NEAR": [int(i) for i in near_idx],
                        "ORD": [int(i) for i in ord_idx],
                        "ordering": "row order of every archived table/array "
                                    "follows these index lists exactly"},
        "seeds": {"mode_a_forwarding": "800+k (k = 0..n-1 per population)"},
        "missing_arms": MISSING_ARMS,
        "asset": {"sha256": sha, "strides_loaded_model": strides,
                  "structure": structure},
        "calibration": {"steps": steps, "sanity": sanity,
                        "shapes": [list(s) for s in shapes]},
        "near_selection": near_sel,
        "forwarding_frr": fwd_rows, "rederivation_frr": rd_rows,
        "accuracy_descriptive": acc_rows,
        "notes": NOTES, "fails": FAILS,
    }
    (out_dir / f"results-{ts}.json").write_text(json.dumps(payload, indent=2, default=str))
    (logs / "b3_c8_results.json").write_text(
        json.dumps(payload, indent=2, default=str))
    (out_dir / f"selection-{ts}.json").write_text(
        json.dumps({"near_top": near_sel, "all_10000_scores": all_scores}))
    (out_dir / f"samples-{ts}.jsonl").write_text(
        "\n".join(json.dumps(r) for r in chain_records))
    (out_dir / f"perinput-b-{ts}.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rd_per_input))
    (out_dir / f"plain-{ts}.jsonl").write_text(
        "\n".join(json.dumps(r) for r in plain_records))
    npz = {}
    for pop_name in populations:  # reuse the SAME captures mode (b) used
        if pop_name not in acts_by_pop:   # capture failed — no rows to archive
            continue
        a1, a2 = acts_by_pop[pop_name]
        npz[f"{pop_name}_e1"] = a1.numpy()
        npz[f"{pop_name}_e2"] = a2.numpy()
    np.savez_compressed(out_dir / f"acts-{ts}.npz", **npz)

    gates_ok = not FAILS
    lines = [
        "# B3 — C8 近边界双模式 FRR 审计（论文阶段定向补测；计划 v2 P4.20）", "",
        f"**Scheme** {args.scheme.upper()}", "",
        f"**Run**: c8-nearfrr-{ts}{' (SMOKE 缩样)' if args.smoke else ''}"
        f" | 选群规则: 全测试 10,000 按最小边界距(Δ)升序取底 {near_n}（参考 cpu-fp32，"
        f"边 1–2，冻结 Δ） | ORD = 分层 {per_class}/类", "",
        f"**门禁**: {'✅ 全过' if gates_ok else '❌ ' + '; '.join(FAILS)}", "",
        "## 模式 (a) 转发协议（u 由收到的字节铸造；门槛 = 0 诚实拒 ∧ 0 执行错误）", "",
        "| 人群 | 臂 | n | 接受 | 诚实拒 | 执行错误 | 95% 上界 | 正式门槛 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in fwd_rows:
        if r["frozen_gate_evaluated"]:
            gate = ("评估（0 拒 → 上界 ≤1%）" if r["rejected_honest"] == 0
                    else "评估（有诚实拒 → 门槛失败）")
        elif r["completed_n"] < r["requested_n"] or r["execution_errors"]:
            gate = "**未评估**（执行不完整——非门槛结果）"
        else:
            gate = "**未评估**（smoke）"
        ub = "—" if r["rule_of_three_95pct_upper"] is None \
            else f"{r['rule_of_three_95pct_upper']:.3%}"
        lines.append(f"| {r['population']} | {r['arm']} | {r['requested_n']} |"
                     f" {r['accepted']} | {r['rejected_honest']} |"
                     f" {r['execution_errors']} | {ub} | {gate} |")
    lines += ["", "## 模式 (b) 接收端独立重推导（**逐边码失配测量，非经 Verify 的链重执行**；逐元素翻转率 / 输入级 FRR_b）", "",
              "| 人群 | 边 | 线上 | 接收端算术 | 元素翻转率 | 输入级失配 | FRR_b | 95% 上界 |",
              "|---|---|---|---|---|---|---|---|"]
    for r in rd_rows:
        lines.append(f"| {r['population']} | {r['edge']} | {r['wire']} |"
                     f" {r['receiver']} | {r['element_flip_rate']:.2e} |"
                     f" {r['input_mismatch']}/{r['n']} | {r['FRR_b']:.3%} |"
                     f" {r['rule_of_three_95pct_upper']:.3%} |")
    lines += ["", "## 精度效应（描述性；来自 (a) all-W1 链的交付读出；Plain 预测逐输入归档）", "",
              "| 人群 | n | Plain acc | all-W1 读出 acc | 降幅 | 一致率 |",
              "|---|---|---|---|---|---|"]
    for r in acc_rows:
        if r.get("n", 0) == 0:
            lines.append(f"| {r['population']} | 0 | — | — | — | {r.get('note', '')} |")
            continue
        lines.append(f"| {r['population']} | {r['n']} | {r['plain_acc']:.4f} |"
                     f" {r['w1_readout_acc']:.4f} | {r['drop_pp']:.3f}pp |"
                     f" {r['pred_agreement_pct']:.2f}% |")
    lines += [""] + [f"> {n}" for n in NOTES] + [
        "",
        "**与旧文关系**: 旧投稿的近边界 FRR 0.35–0.50 在论文中与本表**并列保留**"
        "（不改写、不重解释）；模式 (b) 是逐边码失配测量（规则已述），"
        "**不是**该历史数字的数值复现或成因确立。cpu-fp32 重推导为恒等对照。",
        "",
        "**永久披露**: 训练按 test 择优；精度差为已观察人群上的描述性配对差。",
        "",
        "**归档**: selection json（全部 10,000 逐输入选群分数 + top-N）；"
        "samples jsonl（逐链判定 + 读出）；perinput-b jsonl（模式 (b) 逐输入翻转"
        "计数与元素分母）；plain jsonl（Plain 逐输入预测）；acts npz（两人群 × "
        "边 1–2 参考激活，与模式 (b) 所用同一次捕获）——全部表格可从归档重算。"
        "公开种子公式入 results；hop 密钥不归档。",
        "",
    ]
    (logs / "B3_C8.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"C8 near-boundary FRR: status {status} "
          f"({'smoke' if args.smoke else 'official'}); "
          f"gates {'PASS' if gates_ok else 'FAIL'}")
    for r in fwd_rows:
        print(f"  (a) {r['population']}/{r['arm']}: {r['accepted']}/"
              f"{r['requested_n']} (err {r['execution_errors']}, "
              f"ro-err {r['readout_errors']})")
    for r in rd_rows:
        print(f"  (b) {r['population']}/e{r['edge']}/{r['wire']}/{r['receiver']}:"
              f" FRR_b={r['FRR_b']:.3%}")
    for f in FAILS:
        print(f"  FAIL {f}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
