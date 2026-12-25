"""B3 — C7 mixed-stack chain audit (paper-phase targeted run; plan v2 P4.19).

Question: does the audited protocol run END-TO-END across a mixed execution
stack — hop-1 GPU-fp32 -> hop-2 CPU-fp32 -> hop-3 CPU-fp16 — with measured
per-edge code divergence and end-to-end acceptance?

Three measurements, kept separate (never merged into one "compatibility" number):
  (1) per-edge divergence vs the homogeneous CPU-fp32 reference (dev 128,
      batch=1): code drift eps (steps), crossing rate, whole-tensor QMatch —
      C5-(2) formulas; MEASUREMENT rows, not gates;
  (2) end-to-end legal FRR (stratified 30/class x 10 = 300, batch=1): full
      run_chain + verify over the mixed-stack wrapped shards, arms {all-W1,
      default-W2}; GATE = 0 honest verifier rejects (same shape as C5-(1)).
      EXECUTION ERRORS are counted and archived separately from verifier
      rejects and fail the run at ANY scale (an incomplete execution is not a
      gate outcome);
  (3) split-vs-Plain accuracy delta (stratified subset): Plain CPU-fp32 vs the
      mixed-stack all-W1 deployment readout (recv_tensor of the delivered
      final payload) — DESCRIPTIVE paired difference on the checkpoint-selected
      test population (permanent disclosure), NOT a gate. Harmful flip =
      Plain-correct AND mixed-wrong (review round fix: the old definition
      counted mixed-correct/Plain-wrong).

HopWrapper is the hop's device contract: receive -> decode (cpu fp32) ->
move/cast to (device, dtype) -> compute -> return float32-cpu. The fp16->fp32
output cast is exact, so wire encoding sees the true fp16 results. Parameters
live on the wrapper's inner shard; mu is registered over the WRAPPED module
tree (names carry the `inner.` prefix — self-consistent registration binding
the deployed parameters; noted in the report).

Boundary honesty: this run covers exactly ONE GPU-fp32 -> CPU-fp32 -> CPU-fp16
execution boundary. NPU/CANN-class backends remain open and are NOT claimed.
WITHOUT a CUDA device the run is NOT EXECUTED: it writes a status-not-executed
report and exits 1 — no CPU stand-in rows, no mixed-stack claims.

Imported check propagation: boundary_distance_selfcheck() reports through
b3_c5_numeric.FAILS; those failures are propagated into this run's gate
(review round fix — the caller previously ignored them).

--smoke runs an explicitly reduced configuration (3/class FRR + dev 16 +
stratified 200 accuracy), reported as smoke scale; the frozen gates are NOT
claimed. Smoke populations remain stratified (round-robin across classes).

Run:  python3 spac/tests/b3_c7_mixedstack.py --device cuda:0 [--smoke]
Writes refine-logs/<scheme>/b3_c7/{results,samples}-<UTC>.jsonl/json (+fixed copies),
acts-<UTC>.npz, B3_C7.md. Exit semantics (review round 2): 0 = completed
execution, gates pass; 1 = NOT EXECUTED (no usable CUDA device — including a
selected ordinal that fails the allocation/compute/transfer probe — or
placement failure) or completed execution with a frozen-gate failure;
2 = INCOMPLETE execution (any execution error — session construction, chain,
or readout — at ANY scale); partial evidence is archived before the nonzero
exit. An FRR row's official gate is evaluated only when EVERY requested input
has a completed verifier decision; otherwise the row marks the gate
unevaluated and the official-population bound unavailable (a conditional
bound over completed inputs, with its own denominator, is reported
separately). The accuracy delta is PAIRED: both arms' accuracies are computed
on the identical surviving pairs (requested vs completed populations
reported; zero completed pairs omits the table).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from spac.protocol.chain import run_chain, verify  # noqa: E402
from spac.protocol.encoding import recv_tensor  # noqa: E402
from spac.tests import b3_c5_numeric as _c5  # noqa: E402
from spac.tests.run_context import runtime
from spac.tests.b3_utils import (  # noqa: E402
    CKPT,
    DEV_N,
    build_real_session,
    calibrate_edge_steps,
    data_batches,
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

FRR_PER_CLASS = 30      # frozen: 10 classes x 30 = 300 stratified inputs
SMOKE_PER_CLASS = 3
SMOKE_DEV_N = 16
SMOKE_ACC_N = 200

FAILS: list[str] = []
NOTES: list[str] = []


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


def probe_cuda_device(dev: str):
    """Validate the SELECTED ordinal end-to-end: allocation + compute + D2H
    transfer on that exact device (review round 2 fix: a well-formed name with
    an unusable ordinal previously escaped with no archive)."""
    t = torch.zeros(64, device=dev)
    (t + 1).sum().item()
    t.cpu()
    del t


def stratified_subset(per_class_all: list[int], n_wanted: int, labels) -> list[int]:
    """Round-robin across classes over a class-ordered stratified index list,
    so any prefix-length subset stays stratified (review round fix: a plain
    prefix of the class-ordered list contained only the first classes)."""
    by_class: dict[int, list[int]] = {}
    for idx in per_class_all:
        by_class.setdefault(int(labels[idx]), []).append(idx)
    order = sorted(by_class)
    out: list[int] = []
    round_ = 0
    while len(out) < n_wanted:
        progressed = False
        for c in order:
            if round_ < len(by_class[c]) and len(out) < n_wanted:
                out.append(by_class[c][round_])
                progressed = True
        if not progressed:
            break
        round_ += 1
    return out


class HopWrapper(nn.Module):
    """Device contract of a deployed hop: the chain hands every hop a CPU
    float32 tensor (decoded from the wire); the hop computes on ITS OWN
    (device, dtype) and returns float32-cpu (fp16->fp32 is exact)."""

    def __init__(self, shard: nn.Module, device: str, dtype: torch.dtype):
        super().__init__()
        self.inner = shard.to(device)
        if dtype is not torch.float32:
            self.inner = self.inner.to(dtype)
        self.device = device
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xx = x.to(self.device)
        if self.dtype is not torch.float32:
            xx = xx.to(self.dtype)
        out = self.inner(xx)
        return out.detach().to("cpu").to(torch.float32)


def mixed_stack(shards, device: str) -> list[HopWrapper]:
    """Frozen C7 placement: hop-1 GPU-fp32, hop-2 CPU-fp32, hop-3 CPU-fp16."""
    dt = torch.float16
    return [HopWrapper(shards[0], device, torch.float32),
            HopWrapper(shards[1], "cpu", torch.float32),
            HopWrapper(shards[2], "cpu", dt)]


def capture_acts(wrapped, indices) -> list[torch.Tensor]:
    """batch=1 per-sample forward through the wrapped stack; returns
    [edge1_acts, edge2_acts, edge3_acts], each (n, ...)."""
    edges = [[], [], []]
    for xb, _ in data_batches(list(indices), batch=1, device="cpu"):
        x = xb
        for i, sh in enumerate(wrapped):
            x = sh(x)
            if i < 3:
                edges[i].append(x.detach().clone())
    return [torch.cat(chunks) for chunks in edges]


def write_not_executed(logs: Path, scheme: str, ts: str, reason: str, payload_extra: dict) -> int:
    """Honest no-run report: status NOT EXECUTED, no measurement rows."""
    out_dir = logs / "b3_c7"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"scheme": scheme, "run_id": f"c7-mixedstack-{ts}", "generated_utc": ts,
               "status": "NOT EXECUTED", "reason": reason, **payload_extra}
    (out_dir / f"results-{ts}.json").write_text(json.dumps(payload, indent=2, default=str))
    (logs / "b3_c7_results.json").write_text(
        json.dumps(payload, indent=2, default=str))
    (logs / "B3_C7.md").write_text(
        f"# B3 — C7 混合栈链审计\n\n**Run**: c7-mixedstack-{ts}\n\n"
        f"**状态**: ❌ NOT EXECUTED — {reason}\n\n（无任何测量行；不宣称任何边界覆盖。）\n", encoding="utf-8")
    print(f"C7 mixed-stack: NOT EXECUTED — {reason}")
    return 1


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
    ts = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    if not dev.startswith("cuda") or not torch.cuda.is_available():
        return write_not_executed(
            logs, args.scheme, ts, f"no usable CUDA device (requested {dev!r}, "
                f"cuda available={torch.cuda.is_available()})",
            {"smoke": bool(args.smoke)})
    try:
        probe_cuda_device(dev)
    except Exception as e:  # noqa: BLE001 — selected ordinal may be unusable
        return write_not_executed(
            logs, args.scheme, ts, f"CUDA device probe on {dev!r} failed: {type(e).__name__}: {e}",
            {"smoke": bool(args.smoke)})

    per_class = SMOKE_PER_CLASS if args.smoke else FRR_PER_CLASS
    dev_n = SMOKE_DEV_N if args.smoke else DEV_N
    acc_n = SMOKE_ACC_N if args.smoke else 1000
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

    # ---------------- 3. mixed-stack wrapper + reference captures ----------
    try:  # placement on the selected device can fail — that is NOT EXECUTED,
        # with an archive (review round 2 fix: previously escaped with none)
        wrapped = mixed_stack(shards3, dev)
    except Exception as e:  # noqa: BLE001
        return write_not_executed(
            logs, args.scheme, ts, f"mixed-stack placement on {dev!r} failed: {type(e).__name__}: {e}",
            {"smoke": bool(args.smoke), "asset_sha256": sha, "fails": list(FAILS)})
    stack_desc = [{"hop": i + 1, "device": w.device, "dtype": str(w.dtype).split(".")[-1]}
                  for i, w in enumerate(wrapped)]
    NOTES.append("HopWrapper registers parameters under `inner.` — mu is bound "
                 "over the wrapped (deployed) module tree, self-consistent "
                 "between registration and proofs")
    dev_idx = list(range(1024, 1024 + dev_n))
    try:
        acts_mixed = capture_acts(wrapped, dev_idx)
        _, shards_ref, _, _ = load_split_model(3)   # homogeneous cpu-fp32 reference
        acts_ref = capture_acts(shards_ref, dev_idx)
    except Exception as e:  # noqa: BLE001 — divergence capture failure
        return write_not_executed(
            logs, args.scheme, ts, f"activation capture failed ({type(e).__name__}: {e}) — "
                f"partial run NOT claimed as measurement",
            {"smoke": bool(args.smoke), "asset_sha256": sha, "fails": list(FAILS),
             "stack": stack_desc})

    # ---------------- 4. (1) per-edge divergence (measurement) -------------
    xdiv_rows = []
    for e in (1, 2, 3):
        step = steps[e - 1]
        ref = acts_ref[e - 1]
        oth = acts_mixed[e - 1]
        eps = ((ref / step).flatten(1) - (oth / step).flatten(1)).abs()
        cr_ref = torch.stack([torch.from_numpy(codes_of(a.unsqueeze(0), step).copy())
                              for a in ref])
        cr_oth = torch.stack([torch.from_numpy(codes_of(a.unsqueeze(0), step).copy())
                              for a in oth])
        cross = (cr_ref != cr_oth)
        sat_any = (cr_ref.abs() == 127).any(dim=1) | (cr_oth.abs() == 127).any(dim=1)
        nosat = ~sat_any
        qf = (ref / step).flatten(1)
        bdist = boundary_distance(qf)
        xdiv_rows.append({
            "edge": e, "M": int(eps.shape[1]), "n": int(eps.shape[0]),
            "mean_eps_steps": float(eps.mean()), "max_eps_steps": float(eps.max()),
            "crossing_marginal": float(cross.float().mean()),
            "crossing_count": int(cross.sum()),
            "QMatch_whole_tensor": float((~cross.any(dim=1)).float().mean()),
            "QMatch_nonsat_samples": (float((~cross.any(dim=1))[nosat].float().mean())
                                      if int(nosat.sum()) else None),
            "boundary_dist_delta_mean": float(bdist.mean()),
            "boundary_dist_delta_min": float(bdist.min()),
        })

    # ---------------- 5. (2) end-to-end legal FRR (gate) -------------------
    ds = test_dataset()
    frr_idx = stratified_test_indices(per_class=per_class)
    arms = [(["W0", "W1", "W1", "W1"], "all-W1(edges1-3)"),
            (["W0", "W2", "W2", "W2"], "default-W2(float-channel)")]
    frr_rows = []
    frr_records = []
    for modes, name in arms:
        n_ok = n_rej = n_exc = 0
        reasons: dict[str, int] = {}
        for k, ti in enumerate(frr_idx):
            a0 = ds[ti][0].unsqueeze(0)
            kind = "accept"
            try:  # session construction runs the real shards (shape probing) —
                # a compute failure there is an execution error, never silently
                # outside the record (review round 2 fix)
                sess = build_real_session(args.scheme, wrapped, a0, modes, steps,
                                          seed=700 + k)
                b, _, y = run_chain(args.scheme, sess, wrapped, a0)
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
            frr_records.append({"test_idx": int(ti), "label": int(ds[ti][1]),
                                "arm": name, "accepted": bool(ok),
                                "outcome": kind, "reason": r[:80]})
        # execution errors are NOT completed verifier decisions (review
        # round 3 fix): the denominator counts decided inputs only
        completed = n_ok + n_rej
        complete = completed == len(frr_idx)
        # Official gate requires EVERY requested input to have a completed
        # verifier decision (review round 2 fix: the flag was set from --smoke
        # alone, so an incomplete row still claimed the full-population bound)
        upper = 3.0 / len(frr_idx) if (complete and n_rej == 0) else None
        frr_rows.append({"arm": name, "stack": "mixed", "n": len(frr_idx),
                         "requested_n": len(frr_idx), "completed_n": completed,
                         "accepted": n_ok, "rejected_honest": n_rej,
                         "execution_errors": n_exc,
                         "rule_of_three_95pct_upper": upper,
                         "clopper_pearson_95pct_upper":
                             (None if (n_rej == 0 or not complete)
                              else cp_upper_95(n_rej, len(frr_idx))),
                         "conditional_bound_completed_inputs":
                             (3.0 / completed if (not complete and n_rej == 0
                                                  and completed > 0) else None),
                         "frozen_gate_evaluated": bool(official and complete),
                         "reasons": reasons})
        if n_rej > 0 and official:
            fail(f"legal FRR {name}: {n_rej}/{len(frr_idx)} honest verifier rejects "
                 f"(gate: 0 of {len(frr_idx)} at official scale)")
        if n_exc > 0:  # incomplete execution fails the run at ANY scale
            fail(f"legal FRR {name}: {n_exc}/{len(frr_idx)} execution errors — "
                 f"incomplete execution is not a gate outcome (smoke included)")
        if n_rej == 0 and n_exc == 0 and not official:
            NOTES.append(f"FRR smoke scale n={len(frr_idx)} ({name}) — frozen "
                         "0-reject gate NOT evaluated at smoke scale")

    # ---------------- 6. (3) accuracy delta (descriptive) ------------------
    strat_idx = stratified_subset(stratified_test_indices(), acc_n,
                                  np.array([int(ds[i][1]) for i in range(10000)]))
    # mixed_stack() moved shards3[0]'s params to the GPU IN PLACE — the parent
    # `model` shares those parameter objects, so it is no longer CPU-runnable.
    # Load a fresh CPU copy of the same frozen checkpoint for the Plain arm
    # (identical weights; smoke-caught aliasing crash at model.stem).
    model_plain, _, _, _ = load_split_model(3)
    acc_plain = None
    preds_plain = None
    # Plain-phase failure is an EXECUTION error (review round 3 fix):
    # everything gathered above is still archived below, the accuracy phase
    # is marked incomplete, and the run exits 2 — the paired table is omitted.
    plain_errors = 0
    try:
        acc_plain, preds_plain, _ = eval_accuracy(model_plain, strat_idx, "cpu")
    except Exception as e:  # noqa: BLE001
        fail(f"accuracy plain-evaluation execution error "
             f"({type(e).__name__}: {e}) — paired accuracy table omitted, "
             f"run incomplete")
        plain_errors += 1
    acc_rows = []
    acc_records = []
    n_ok_pred = n_exc_pred = 0
    for k, ti in enumerate(strat_idx if preds_plain is not None else []):
        a0 = ds[ti][0].unsqueeze(0)
        pred = None
        kind = "accept"
        try:  # session construction included (review round 2 fix)
            sess = build_real_session(args.scheme, wrapped, a0,
                                      ["W0", "W1", "W1", "W1"], steps,
                                      seed=900 + k)
            b, _, y = run_chain(args.scheme, sess, wrapped, a0)
            ok, r = verify(b, sess, y)
            if not ok:  # verify-reject labels the row (review round 3 fix):
                # outcome must not stay "accept" alongside a rejection reason
                # — descriptive only, no accuracy-phase gate is added
                kind = "reject"
            readout = recv_tensor(sess.edge_cfgs[3], y, tuple(sess.edge_shapes[3]))
            pred = int(readout.argmax(dim=1)[0])
        except Exception as e:  # noqa: BLE001 — crash = missing row, never stale reuse
            ok, r = False, f"EXC {type(e).__name__}: {e}"
            kind = "error"
            n_exc_pred += 1
        n_ok_pred += int(ok)
        acc_records.append({"test_idx": int(ti), "label": int(ds[ti][1]),
                            "pred_plain": int(preds_plain[k]),
                            "pred_mixed_w1": pred, "verify_accepted": bool(ok),
                            "outcome": kind, "reason": r[:80]})
    if n_exc_pred:
        fail(f"accuracy readout: {n_exc_pred}/{len(strat_idx)} execution errors — "
             f"paired accuracy table incomplete")
    pairs = [(r["pred_mixed_w1"], r["pred_plain"], r["label"])
             for r in acc_records if r["pred_mixed_w1"] is not None]
    if not pairs:  # zero completed pairs — no table, no NaN means
        note = ("plain-evaluation execution error — paired table omitted"
                if preds_plain is None
                else "0 completed pairs — paired table omitted")
        acc_rows.append({"population": f"stratified-{acc_n}-roundrobin",
                         "requested_n": len(strat_idx), "completed_n": 0,
                         "note": note})
    else:
        preds_mixed = [p for p, _, _ in pairs]
        preds_plain_p = [b for _, b, _ in pairs]
        labels_p = [l for _, _, l in pairs]
        # PAIRED comparison (review round 2 fix): both accuracies on the SAME
        # surviving pairs — the full-population Plain number is archived
        # separately with its own denominator, never subtracted from a
        # surviving-pair mixed accuracy
        acc_plain_paired = float(np.mean([b == l for b, l in
                                          zip(preds_plain_p, labels_p)]))
        acc_mixed = float(np.mean([p == l for p, l in zip(preds_mixed, labels_p)]))
        agree = float(np.mean([a == b for a, b in zip(preds_mixed, preds_plain_p)])) * 100
        flips = int(np.sum([a != b for a, b in zip(preds_mixed, preds_plain_p)]))
        harmful = int(np.sum([(b == l) and (a != b)  # Plain-correct AND mixed-wrong
                              for a, b, l in zip(preds_mixed, preds_plain_p, labels_p)]))
        acc_rows.append({
            "population": f"stratified-{acc_n}-roundrobin-requested/"
                          f"{len(pairs)}-completed",
            "requested_n": len(strat_idx), "completed_n": len(pairs),
            "missing": len(strat_idx) - len(pairs),
            "plain_acc_paired_cpu_fp32": acc_plain_paired,
            "plain_acc_full_eval": acc_plain,
            "plain_acc_full_eval_n": len(strat_idx),
            "mixed_w1_readout_acc": acc_mixed,
            "drop_pp": (acc_plain_paired - acc_mixed) * 100,
            "pred_agreement_pct": agree, "flips": flips, "harmful_flips": harmful,
            "verify_accepted": n_ok_pred, "descriptive": True,
        })
        if len(pairs) < len(strat_idx):
            NOTES.append(f"accuracy: {len(strat_idx) - len(pairs)} inputs missing "
                         "mixed readouts — row covers the completed pairs only "
                         "(not necessarily stratified after missing samples)")

    # ---------------- report ----------------
    # Exit semantics (review round 2): 2 = INCOMPLETE execution (any execution
    # error at any scale) — distinct from 1 = completed run with a frozen-gate
    # failure; 0 = completed, gates pass. Partial evidence is archived below
    # in every case.
    exec_errors_total = (sum(r["execution_errors"] for r in frr_rows)
                         + n_exc_pred + plain_errors)
    if exec_errors_total > 0:
        status, exit_code = "INCOMPLETE (execution errors)", 2
    elif not FAILS:
        status, exit_code = "EXECUTED", 0
    else:
        status, exit_code = "EXECUTED (gate failure)", 1

    out_dir = logs / "b3_c7"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "scheme": args.scheme, "environment": runtime(dev),
        "run_id": f"c7-mixedstack-{ts}", "generated_utc": ts, "status": status,
        "smoke": bool(args.smoke),
        "populations": {"frr": f"stratified {per_class}/class x 10 = {len(frr_idx)}",
                        "divergence": f"train[{1024}:{1024 + dev_n}] (dev {dev_n})",
                        "accuracy": f"stratified round-robin {len(pairs)} of 1000",
                        "frr_indices": [int(i) for i in frr_idx],
                        "accuracy_indices": [int(i) for i in strat_idx]},
        "seeds": {"frr": "700+k (k = 0..n-1)", "accuracy": "900+k (k = 0..n-1)"},
        "stack": stack_desc,
        "asset": {"sha256": sha, "strides_loaded_model": strides,
                  "structure": structure,
                  # full-population Plain eval with its EXPLICIT denominator
                  # (review round 2 fix: was acc_stratified1000_plain, which
                  # mislabeled the 200-input smoke observation)
                  "acc_plain_full_eval": acc_plain,
                  "acc_plain_full_eval_n": len(strat_idx)},
        "calibration": {"steps": steps, "sanity": sanity,
                        "shapes": [list(s) for s in shapes]},
        "edge_divergence": xdiv_rows, "legal_frr": frr_rows,
        "accuracy_descriptive": acc_rows,
        "notes": NOTES, "fails": FAILS,
    }
    (out_dir / f"results-{ts}.json").write_text(json.dumps(payload, indent=2, default=str))
    (logs / "b3_c7_results.json").write_text(
        json.dumps(payload, indent=2, default=str))
    (out_dir / f"samples-{ts}.jsonl").write_text(
        "\n".join(json.dumps(r) for r in frr_records + acc_records))
    npz = {}
    for e in (1, 2, 3):
        npz[f"ref_cpu-fp32_e{e}"] = acts_ref[e - 1].numpy()
        npz[f"mixed_e{e}"] = acts_mixed[e - 1].numpy()
    np.savez_compressed(out_dir / f"acts-{ts}.npz", **npz)

    gates_ok = not FAILS
    stack_s = " → ".join(f"hop{s['hop']}·{s['device']}·{s['dtype']}" for s in stack_desc)
    lines = [
        "# B3 — C7 混合栈链审计（论文阶段定向补测；计划 v2 P4.19）", "",
        f"**Scheme** {args.scheme.upper()}", "",
        f"**Run**: c7-mixedstack-{ts}{' (SMOKE 缩样——正式门槛不宣称通过)' if args.smoke else ''}"
        f" | 栈: {stack_s} | Δ 冻结自 train[:1024]（与 C5 同源）", "",
        f"**人群**: FRR 分层 {per_class}/类 × 10 = {len(frr_idx)}；发散 dev {dev_n}"
        f"（train[1024:{1024 + dev_n}]）；精度分层轮转 {len(pairs)}/1000", "",
        f"**门禁**: {'✅ 全过' if gates_ok else '❌ ' + '; '.join(FAILS)}", "",
        f"- 资产: sha256 {sha[:16]}…；加载模型实测 strides {strides}；"
        f"校准步长 Δ/边: {' '.join('%.4g' % s for s in steps)}",
        f"- HopWrapper: μ 绑定包装后（部署形态）模块树（参数名带 `inner.` 前缀，"
        f"注册与证明自洽）；fp16→fp32 输出转换无损，线上编码看到真实 fp16 结果",
        f"- 边界：本运行仅覆盖一条 GPU-fp32→CPU-fp32→CPU-fp16 执行边界；"
        f"NPU/CANN 类后端仍为开放边界，不作宣称", "",
        f"## (1) 逐边码漂移 vs 同构 CPU-fp32 参考（dev {dev_n}，batch=1；测量非门禁）", "",
        "| 边 | M | ε̄(步) | εmax | 跨界率 | QMatch | QMatch(无饱和) | 边界距(Δ) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in xdiv_rows:
        qn = "—" if r["QMatch_nonsat_samples"] is None else f"{r['QMatch_nonsat_samples']:.4f}"
        lines.append(f"| {r['edge']} | {r['M']} | {r['mean_eps_steps']:.2e} |"
                     f" {r['max_eps_steps']:.2e} | {r['crossing_marginal']:.2e} |"
                     f" {r['QMatch_whole_tensor']:.4f} | {qn} |"
                     f" μ{r['boundary_dist_delta_mean']:.3f}/min{r['boundary_dist_delta_min']:.3f} |")
    lines += ["", f"## (2) 端到端合法 FRR（分层 {per_class}/类 × 10 = {len(frr_idx)}，batch=1；门槛 = 0 诚实拒 ∧ 0 执行错误）", "",
              "| 臂 | n | 接受 | 诚实拒 | 执行错误 | 95% 上界 | 正式门槛 |", "|---|---|---|---|---|---|---|"]
    for r in frr_rows:
        if r["frozen_gate_evaluated"]:
            gate = ("评估（0 拒 → 上界 ≤1%）" if r["rejected_honest"] == 0
                    else "评估（有诚实拒 → 门槛失败）")
        elif r["completed_n"] < r["requested_n"] or r["execution_errors"]:
            gate = "**未评估**（执行不完整——非门槛结果）"
        else:
            gate = "**未评估**（smoke 规模，不宣称通过）"
        ub = "—" if r["rule_of_three_95pct_upper"] is None \
            else f"{r['rule_of_three_95pct_upper']:.3%}"
        lines.append(f"| {r['arm']} | {r['requested_n']} |"
                     f" {r['accepted']} | {r['rejected_honest']} |"
                     f" {r['execution_errors']} | {ub} | {gate} |")
    lines += ["", f"## (3) 精度差（分层轮转请求 {len(strat_idx)}；**配对**——两臂同一存活对集；描述性，非门槛；有害翻转 = Plain 对 ∧ 混合栈错）", "",
              "| 人群 | Plain acc (配对, cpu-fp32) | 混合栈 all-W1 读出 acc | 降幅 | 一致率 | 翻转 | 有害翻转 |",
              "|---|---|---|---|---|---|---|"]
    for r in acc_rows:
        if r.get("completed_n", 0) == 0:
            lines.append(f"| {r['population']} | — | — | — | — | — | — |"
                         f" {r.get('note', '')} |")
            continue
        lines.append(f"| {r['population']} | {r['plain_acc_paired_cpu_fp32']:.4f} |"
                     f" {r['mixed_w1_readout_acc']:.4f} | {r['drop_pp']:.3f}pp |"
                     f" {r['pred_agreement_pct']:.2f}% | {r['flips']} | {r['harmful_flips']} |")
    lines += [""] + [f"> {n}" for n in NOTES] + [
        "",
        "**永久披露**: 训练按 test 择优——绝对精度受污染；Plain↔混合栈之差为已观察"
        "测试人群上的描述性配对差（两臂共用受污染测试集，不保证泛化偏差自动抵消）。",
        "",
        "**归档**: samples jsonl 逐输入（FRR 判定 + 精度读出，含 outcome 分类与"
        "Plain 预测）；acts npz 原始逐样本激活（参考/混合 × 边 1–3）——(1) 表全部"
        "统计可从归档重算；results JSON 存人群索引与公开种子公式（hop 密钥不归档）。",
        "",
    ]
    (logs / "B3_C7.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"C7 mixed-stack: status {status} ({'smoke' if args.smoke else 'official'}); "
          f"gates {'PASS' if gates_ok else 'FAIL'}; "
          + "; ".join(f"{r['arm']}:{r['accepted']}/{r['requested_n']}"
                      f"(err {r['execution_errors']})" for r in frr_rows)
          + (f"; acc delta {acc_rows[0]['drop_pp']:.3f}pp"
             if acc_rows and acc_rows[0].get("completed_n", 0) else
             "; acc table omitted"))
    for f in FAILS:
        print(f"  FAIL {f}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
