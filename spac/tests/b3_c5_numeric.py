"""B3 — C5 asset verification + numerical-compatibility audit (frozen plan §4).

Two numerical questions kept SEPARATE (plan):
  ① same-wire adjacent-end authentication — W0/W1 honest chains accept (legal
    FRR, batch=1, real model, 300 stratified inputs = 30 per class, 95% upper
    ≤ 1% gate at official scale);
  ② cross-device / cross-precision INDEPENDENT recompute — CPU-FP32 reference
    vs GPU-FP32 / GPU-FP16 at scale multipliers {1, 1/2, 1/4} of the frozen
    calibration step, batch=1 (frozen main line): per-edge code drift ε,
    crossing marginal, SA-1 phase distribution, SA-2 lag-1 dependence,
    whole-tensor QMatch vs product reference (1−2ε/Δ)^M and union reference
    max(0, 1−Σ2ε/Δ). Arm labels carry the ACTUAL device/dtype/batch; when no
    CUDA device is selected the device arms are recorded NOT EXECUTED (never
    faked). Raw per-sample reference/other activations are archived (npz) so
    every reported statistic — including per-component boundary distances and
    saturation splits (QMatch_all vs QMatch over saturation-free samples) —
    is recomputable from the archive.

M_eff fitted corrections are EXPLORATORY ONLY, with a held-out validation
(half the dev split); if it shows no predictive power it is reported as cut.

Asset gate checks the checkpoint sha AND the ACTUAL loaded model's stage
strides — the FULL (height, width) pair of every stage-entry conv AND its
shortcut (r1: card string alone passed a (1,2,2) mutant; r2: first-component
only passed a (2,1) width mutant). Boundary distances are computed to the
RTN half-integer decision boundaries, with endpoint codes measured against
their single inner boundary ±126.5Δ (r2: the r1 formula was inverted).

Data freeze: calibration=train[:1024], dev=train[1024:1152], eval=stratified
test 1000 (permanent disclosure: training selected on the test set).

--smoke runs an explicitly reduced configuration (30 FRR inputs, reported as
smoke scale — the frozen 95%-upper gate is NOT claimed at smoke scale).

Run:  python3 spac/tests/b3_c5_numeric.py [--device cuda:0] [--smoke]
Writes refine-logs/<scheme>/b3_c5/results-<UTC>.json (+copy), samples-<UTC>.jsonl
(per-input eval predictions + split errors), frr-<UTC>.jsonl (per-input FRR
verdicts), acts-<UTC>.npz (raw per-sample edge activations per arm),
B3_C5.md. Exit 0 iff the engineering gates pass (sha / real strides / sanity
/ split ≤1pp / FRR 0 rejects). QMatch/SA rows are measurements, not gates.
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
from spac.protocol.encoding import encode_W1  # noqa: E402
from spac.tests.run_context import runtime
from spac.tests.b3_utils import (  # noqa: E402
    CKPT,
    DEV_N,
    MEAN,
    STD,
    data_batches,
    load_split_model,
    build_real_session,
    calibrate_edge_steps,
    sha256_file,
    stratified_test_indices,
)

FRR_PER_CLASS = 30      # frozen: 10 classes × 30 = 300 stratified inputs
SMOKE_PER_CLASS = 3     # --smoke: 10 × 3 = 30, reported as smoke scale
FROZEN_STRIDES = ((2, 2), (2, 2), (2, 2))   # full (height, width) per stage

FAILS: list[str] = []
NOTES: list[str] = []


def fail(msg: str) -> None:
    FAILS.append(msg)


def test_dataset():
    from torchvision.datasets import CIFAR10
    from spac.tests.run_context import cifar_root
    from torchvision.transforms import Compose, Normalize, ToTensor
    tf = Compose([ToTensor(), Normalize(MEAN, STD)])
    return CIFAR10(str(cifar_root()), train=False, transform=tf)


def eval_accuracy(model, indices, device, batch=250):
    """Accuracy + per-sample predictions AND logits on the given test indices."""
    model.eval()
    ds = test_dataset()
    preds: list[int] = []
    logits_all: list[torch.Tensor] = []
    n = 0
    correct = 0
    with torch.no_grad():
        for s in range(0, len(indices), batch):
            idx = indices[s:s + batch]
            xs = torch.stack([ds[i][0] for i in idx]).to(device)
            ys = torch.tensor([ds[i][1] for i in idx]).to(device)
            out = model(xs)
            logits_all.append(out.cpu())
            p = out.argmax(1)
            preds.extend(p.tolist())
            correct += int((p == ys).sum())
            n += len(idx)
    return correct / n, preds, torch.cat(logits_all)


def _stride_tuple(s) -> tuple[int, int]:
    """Full (height, width) stride of a conv — r2 review: reading only the
    first component let a (2,1) width mutant through the gate."""
    if isinstance(s, (tuple, list)):
        return (int(s[0]), int(s[1]) if len(s) > 1 else int(s[0]))
    return (int(s), int(s))


def actual_stage_strides(model) -> tuple[tuple[int, int], ...]:
    """Full (h, w) strides of the LOADED model's stage-entry convs (r1: check
    the real model, not the card string; r2: BOTH axes, not just height)."""
    return tuple(_stride_tuple(st[0].conv1.stride)
                 for st in (model.stage1, model.stage2, model.stage3))


def actual_structure(model) -> dict:
    """Archivable structure facts: per-stage conv1 AND shortcut full strides
    (r2: shortcut checked too — an asymmetric mutant must fail the gate)."""
    rows = []
    for name, st in (("stage1", model.stage1), ("stage2", model.stage2),
                     ("stage3", model.stage3)):
        blk = st[0]
        sc = blk.shortcut
        if isinstance(sc, torch.nn.Identity):
            sc_str = None
        else:
            sc_str = _stride_tuple(sc[0].stride)
            if sc_str != _stride_tuple(blk.conv1.stride):
                fail(f"{name}: shortcut stride {sc_str} != conv1 stride "
                     f"{_stride_tuple(blk.conv1.stride)} (frozen structure has "
                     f"them equal)")
        rows.append({"stage": name,
                     "conv1_stride_hw": list(_stride_tuple(blk.conv1.stride)),
                     "shortcut_stride_hw": (list(sc_str) if sc_str else "identity"),
                     "blocks": len(st)})
    return {"stages": rows, "atoms": len(model.atoms())}


def forward_edges(shards, x0, device, half=False):
    """Forward through shards capturing per-hop output activations a_1..a_N."""
    acts = []
    x = x0.to(device)
    if half:
        x = x.half()
    with torch.no_grad():
        for sh in shards:
            x = sh(x)
            acts.append(x.detach().float().cpu())
    return acts


def codes_of(a: torch.Tensor, step: float) -> np.ndarray:
    return np.frombuffer(encode_W1(a, step), dtype=np.int8)


def boundary_distance(qf: torch.Tensor) -> torch.Tensor:
    """Distance (in Δ) to the nearest RTN DECISION boundary (r2 review).

    Non-saturated codes: boundaries sit at half-integers — x/Δ = 0 is the
    CENTER of bin 0 (distance 0.5), 0.49 is 0.01 from the 0.5 boundary. The
    r1 formula `0.5 − |frac − 0.5|` measured distance-to-CENTER and was
    exactly inverted.
    Endpoint codes (|q| = 127): the OUTER side is unbounded, so the only real
    boundary is the inner one at ±126.5Δ — distance |x/Δ| − 126.5 (may exceed
    0.5; a periodic-boundary formula is wrong there)."""
    frac = qf % 1.0
    non_sat = (frac - 0.5).abs()
    endpoint = qf.abs() - 126.5
    return torch.where(qf.abs() >= 126.5, endpoint, non_sat)


def boundary_distance_selfcheck() -> None:
    """Known-value controls (r2 prescription): center, near-half-integer, and
    saturated points on both signs."""
    cases = [  # x/Δ value -> expected distance in Δ
        (0.0, 0.5), (0.49, 0.01), (0.51, 0.01), (-0.3, 0.2), (126.4, 0.1),
        (127.3, 0.8), (139.38, 12.88), (-127.0, 0.5), (-131.2, 4.7),
    ]
    for val, want in cases:
        got = float(boundary_distance(torch.tensor([val]))[0])
        # 1e-4 slack: the inputs themselves are float32 (126.4 → 126.40000153),
        # so ulp-level deviation is expected — an inverted formula is off by
        # ~0.5Δ and 1e-4 still catches it decisively
        if abs(got - want) > 1e-4:
            fail(f"boundary_distance self-check: x/Δ={val} gave {got}, want {want}")


def capture_per_sample(arm_dev: str, half: bool) -> list[torch.Tensor]:
    """batch=1 capture (frozen main line): per-sample forward through a fresh
    model copy on the ACTUAL arm device; returns [edge1_acts, edge2_acts],
    each (DEV_N, C, H, W)."""
    _, shards_a, _, _ = load_split_model(3)
    for sh in shards_a:
        sh.to(arm_dev).eval()
        if half:
            sh.half()
    edges = [[], []]
    for xb, _ in data_batches(list(range(1024, 1024 + DEV_N)), batch=1,
                              device=arm_dev):
        acts = forward_edges(shards_a, xb, arm_dev, half=half)
        for e in range(2):
            edges[e].append(acts[e])
    return [torch.cat(chunks) for chunks in edges]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke", action="store_true",
                    help="explicit reduced scale (reported as smoke; the "
                         "frozen 95%%-upper FRR gate is NOT claimed)")
    ap.add_argument("--scheme", choices=("s", "f2"), default="s",
                    help="recursive state (s, manuscript) or predecessor tag (f2, historical control)")
    args = ap.parse_args()
    logs = ROOT / "refine-logs" / args.scheme
    if args.smoke:
        logs = logs / "smoke"
    dev = args.device
    per_class = SMOKE_PER_CLASS if args.smoke else FRR_PER_CLASS
    official_frr_scale = per_class == FRR_PER_CLASS

    # ---------------- 1. asset verification ----------------
    model, shards3, meta, card = load_split_model(3)
    sha = sha256_file(CKPT)
    if sha != card["checkpoint"]["sha256"]:
        fail(f"checkpoint sha256 mismatch: {sha[:16]}… != card {card['checkpoint']['sha256'][:16]}…")
    card_strides = tuple((int(c), int(c)) for c in card["resnet"]["stage_strides"])
    strides = actual_stage_strides(model)
    structure = actual_structure(model)
    if strides != FROZEN_STRIDES:
        fail(f"LOADED model stage strides {strides} != frozen {FROZEN_STRIDES} "
             f"(asset gate checks the real model's FULL (h,w), not the card)")
    if card_strides != FROZEN_STRIDES:
        fail(f"card stage strides {card_strides} != frozen {FROZEN_STRIDES}")
    strat_idx = stratified_test_indices()
    acc_plain, preds_plain, logits_plain = eval_accuracy(model, strat_idx, "cpu")
    acc_first1000, _, _ = eval_accuracy(model, list(range(1000)), "cpu")
    NOTES.append(f"strides verified on the loaded model: {strides} (card "
                 f"{card_strides}); stratified-1000 acc {acc_plain:.4f} "
                 f"(card's 0.8490 was first-1000; first-1000 here "
                 f"{acc_first1000:.4f}); permanent disclosure: training "
                 f"selected on test")

    # ---------------- 2. calibration + quant sanity ----------------
    steps, sanity, shapes = calibrate_edge_steps(3, device="cpu")
    for i, s in enumerate(sanity, start=1):
        if s["utilization"] < 8 or s["roundtrip"] < 0.99:
            fail(f"quant_sanity edge {i}: {s}")
    boundary_distance_selfcheck()

    # ---------------- 3. split consistency N in {3,5,10} vs Plain ----------------
    split_rows = []
    ds = test_dataset()
    labels_plain = [ds[i][1] for i in strat_idx]
    sample_rows = [{"test_idx": int(i), "label": int(y), "pred_plain": int(p)}
                   for i, y, p in zip(strat_idx, labels_plain, preds_plain)]
    for n in (3, 5, 10):
        _, shards_n, _, _ = load_split_model(n)
        seq = torch.nn.Sequential(*[m for sh in shards_n for m in sh.children()])
        acc_n, preds_n, logits_n = eval_accuracy(seq, strat_idx, "cpu")
        drop_pp = (acc_plain - acc_n) * 100
        agree_pct = float(np.mean([a == b for a, b in zip(preds_n, preds_plain)])) * 100
        max_err = float((logits_n - logits_plain).abs().max())
        split_rows.append({"N": n, "acc": acc_n, "drop_pp": drop_pp,
                           "pred_agreement_with_plain_pct": agree_pct,
                           "max_abs_logit_err_vs_plain": max_err})
        for k, r in enumerate(sample_rows):
            r[f"pred_N{n}"] = int(preds_n[k])
            r[f"max_logit_err_N{n}"] = float(
                (logits_n[k] - logits_plain[k]).abs().max())
        if drop_pp > 1.0:
            fail(f"split N={n} accuracy drop {drop_pp:.3f}pp > 1pp gate")

    # ---------------- 4. legal FRR (question ①, batch=1, 30/class) ----------------
    frr_idx = stratified_test_indices(per_class=per_class)
    # composition pinned (r1 MAJOR-1): exactly per_class per class, unique
    per_class_counts: dict[int, int] = {}
    for i in frr_idx:
        per_class_counts[ds[i][1]] = per_class_counts.get(ds[i][1], 0) + 1
    if len(frr_idx) != 10 * per_class or sorted(per_class_counts) != list(range(10)) \
            or any(v != per_class for v in per_class_counts.values()) \
            or len(set(frr_idx)) != len(frr_idx):
        fail(f"FRR composition wrong: n={len(frr_idx)}, per-class={per_class_counts} "
             f"(frozen: 10 × {FRR_PER_CLASS})")
    frr_rows = []
    frr_records = []
    for modes, name in ((["W0"] * 4, "all-W0"), (["W0", "W1", "W1", "W1"], "all-W1(edges1-3)")):
        n_ok = n_rej = n_err = 0
        reject_reasons: dict[str, int] = {}
        for k, ti in enumerate(frr_idx):
            a0 = ds[ti][0].unsqueeze(0)
            sess = build_real_session(args.scheme, shards3, a0, modes, steps, seed=300 + k)
            try:
                b, _, y = run_chain(args.scheme, sess, shards3, a0)
                ok, r = verify(b, sess, y)
            except Exception as e:  # noqa: BLE001 — honest crashes are failures
                ok, r = False, f"EXC {type(e).__name__}: {e}"
            n_ok += int(ok)
            if not ok:
                n_rej += 1
                reject_reasons[r[:60]] = reject_reasons.get(r[:60], 0) + 1
            frr_records.append({"test_idx": int(ti), "label": int(ds[ti][1]),
                                "arm": name, "accepted": bool(ok),
                                "reason": r[:80]})
        upper = 3.0 / len(frr_idx) if n_rej == 0 else 1.0
        row = {"arm": name, "n": len(frr_idx), "per_class": per_class,
               "accepted": n_ok, "rejected": n_rej,
               "rule_of_three_95pct_upper": upper,
               "frozen_gate_evaluated": bool(official_frr_scale),
               "reasons": reject_reasons}
        if n_rej > 0:
            fail(f"legal FRR {name}: {n_rej}/{len(frr_idx)} honest rejects "
                 f"(gate: 0 of {10 * FRR_PER_CLASS} → 95% upper ≤ 1%)")
        if n_rej == 0 and not official_frr_scale:
            NOTES.append(f"FRR smoke scale n={len(frr_idx)} (0-reject 95% upper "
                         f"= {upper:.2%}) — frozen ≤1% gate NOT evaluated at "
                         f"smoke scale; no pass is claimed for it")
        frr_rows.append(row)

    # ---------------- 5. cross-device recompute audit (question ②, batch=1) ----
    arm_specs = [("cpu", False, "cpu-fp32")]
    gpu_note = None
    if dev.startswith("cuda"):
        arm_specs += [(dev, False, f"{dev}-fp32"), (dev, True, f"{dev}-fp16")]
    else:
        gpu_note = (f"--device {dev}: device arms NOT EXECUTED (no CUDA device "
                    f"selected) — reported as missing, never faked as gpu rows")
        NOTES.append(gpu_note)
    arm_acts: dict[str, list[torch.Tensor] | None] = {}
    for arm_dev, half, label in arm_specs:
        try:
            arm_acts[label] = capture_per_sample(arm_dev, half)
        except Exception as e:  # noqa: BLE001
            NOTES.append(f"{label} arm CRASHED ({type(e).__name__}: {e}) — "
                         "recorded as a finding, not a run failure")
            arm_acts[label] = None

    xdev_rows = []
    for mult in (1.0, 0.5, 0.25):
        for arm_dev, half, arm in arm_specs[1:]:
            if arm_acts[arm] is None:
                continue
            for e in (1, 2):
                step = steps[e - 1] * mult
                ref = arm_acts["cpu-fp32"][e - 1]          # (128, C,H,W)
                oth = arm_acts[arm][e - 1]
                eps = ((ref / step).flatten(1) - (oth / step).flatten(1)).abs()
                cr_ref = torch.stack([torch.from_numpy(
                    codes_of(a.unsqueeze(0), step).copy()) for a in ref])
                cr_oth = torch.stack([torch.from_numpy(
                    codes_of(a.unsqueeze(0), step).copy()) for a in oth])
                cross = (cr_ref != cr_oth)
                # saturation split (r1 MAJOR-4): codes at ±127 have unbounded
                # feasible regions — QMatch mixes behaviors unless split
                sat_ref = cr_ref.abs() == 127
                sat_any = (sat_ref.any(dim=1) | (cr_oth.abs() == 127).any(dim=1))
                nosat = ~sat_any
                qmatch_all = float((~cross.any(dim=1)).float().mean())
                qmatch_nosat = float((~cross.any(dim=1))[nosat].float().mean()) \
                    if int(nosat.sum()) else None
                # per-component boundary distance of the REFERENCE (in Δ) —
                # r2-corrected formula (half-integer boundaries; endpoint
                # codes use |x/Δ| − 126.5, no periodic wrap)
                qf = (ref / step).flatten(1)
                bdist = boundary_distance(qf)
                frac = qf % 1.0
                # SA-1: fractional-phase uniformity of the REFERENCE arm
                hist = torch.histc(frac, bins=10, min=0.0, max=1.0) / frac.numel()
                sa1_gap = float((hist - 0.1).abs().max())
                # SA-2: lag-1 crossing dependence (memory order, per sample)
                c = cross.float()
                p = float(c.mean())
                p_adj = float((c[:, :-1] * c[:, 1:]).mean()) if c.shape[1] > 1 else 0.0
                dep = p_adj / (p * p) if p > 0 and p < 1 else float("nan")
                prod_ref = torch.clamp(1 - 2 * eps, min=0).prod(dim=1)
                union_ref = torch.clamp(1 - 2 * eps.sum(dim=1), min=0)
                xdev_rows.append({
                    "arm": arm, "device_actual": arm_dev,
                    "dtype": "float16" if half else "float32", "batch": 1,
                    "scale_mult": mult, "edge": e,
                    "M": int(eps.shape[1]), "mean_eps_steps": float(eps.mean()),
                    "max_eps_steps": float(eps.max()),
                    "crossing_marginal": p, "crossing_count": int(cross.sum()),
                    "QMatch_whole_tensor": qmatch_all,
                    "QMatch_nonsat_samples": qmatch_nosat,
                    "n_nonsat_samples": int(nosat.sum()),
                    "n_sat_samples": int(sat_any.sum()),
                    "sat_elem_frac_ref": float(sat_ref.float().mean()),
                    "boundary_dist_delta_mean": float(bdist.mean()),
                    "boundary_dist_delta_min": float(bdist.min()),
                    "product_ref_mean": float(prod_ref.mean()),
                    "union_ref_mean": float(union_ref.mean()),
                    "sa1_phase_max_dev": sa1_gap, "sa2_lag1_dep_ratio": dep,
                })

    # ---------------- 6. M_eff exploratory fit + held-out validation ----------------
    meff_rows = []
    half = DEV_N // 2
    for arm_dev, halfp, arm in arm_specs[1:]:
        if arm_acts[arm] is None:
            continue
        for e in (1, 2):
            step = steps[e - 1]
            ref = arm_acts["cpu-fp32"][e - 1]
            oth = arm_acts[arm][e - 1]
            eps = ((ref / step).flatten(1) - (oth / step).flatten(1)).abs()
            ebar = (2 * eps).mean(dim=1)
            cr_r = torch.stack([torch.from_numpy(codes_of(a.unsqueeze(0), step).copy())
                                for a in ref])
            cr_o = torch.stack([torch.from_numpy(codes_of(a.unsqueeze(0), step).copy())
                                for a in oth])
            qm = (~(cr_r != cr_o).any(dim=1)).float()
            p_obs = float(qm[:half].mean())
            base = float(ebar[:half].mean())
            if not (0 < base < 1) or p_obs <= 0 or p_obs >= 1:
                meff_rows.append({"arm": arm, "edge": e, "status": "UNFITTABLE",
                                  "p_obs": p_obs, "base": base})
                continue
            m_eff = float(np.log(p_obs) / np.log(1 - base))
            pred = torch.clamp(1 - ebar[half:], min=1e-12) ** m_eff
            obs = qm[half:]
            order = torch.argsort(pred)
            bins = []
            for q in range(4):
                sel = order[q * (len(order) // 4):(q + 1) * (len(order) // 4)]
                bins.append({"pred_mean": float(pred[sel].mean()),
                             "obs_mean": float(obs[sel].mean())})
            pb = np.array([b["pred_mean"] for b in bins])
            ob = np.array([b["obs_mean"] for b in bins])
            corr = float(np.corrcoef(pb, ob)[0, 1]) if len(bins) > 1 else float("nan")
            meff_rows.append({"arm": arm, "edge": e, "M_eff": m_eff,
                              "heldout_bins": bins, "heldout_corr": corr,
                              "predictive": bool(corr >= 0.3)})

    # ---------------- report ----------------
    ts = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = logs / "b3_c5"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "scheme": args.scheme, "environment": runtime(dev),
        "run_id": f"b3-c5-{ts}", "generated_utc": ts,
        "smoke": bool(args.smoke),
        "asset": {"sha256": sha, "strides_loaded_model": strides,
                  "strides_card": card_strides, "structure": structure,
                  "acc_stratified1000": acc_plain, "acc_first1000": acc_first1000},
        "calibration": {"steps": steps, "sanity": sanity, "shapes": [list(s) for s in shapes]},
        "split_consistency": split_rows, "legal_frr": frr_rows,
        "cross_device": xdev_rows, "m_eff_exploratory": meff_rows,
        "device_arms_not_executed": bool(gpu_note), "notes": NOTES, "fails": FAILS,
    }
    (out_dir / f"results-{ts}.json").write_text(json.dumps(payload, indent=2, default=str))
    (logs / "b3_c5_results.json").write_text(
        json.dumps(payload, indent=2, default=str))
    (out_dir / f"samples-{ts}.jsonl").write_text(
        "\n".join(json.dumps(r) for r in sample_rows))
    (out_dir / f"frr-{ts}.jsonl").write_text(
        "\n".join(json.dumps(r) for r in frr_records))
    # raw per-sample activations (r1 MAJOR-4): every QMatch/ε/boundary/saturation
    # statistic above is recomputable from this archive
    npz = {f"cpu-fp32_e{e}": arm_acts["cpu-fp32"][e - 1].numpy() for e in (1, 2)}
    for arm in list(arm_acts)[1:]:
        if arm_acts[arm] is not None:
            for e in (1, 2):
                npz[f"{arm}_e{e}"] = arm_acts[arm][e - 1].numpy()
    npz["logits_plain"] = logits_plain.numpy()
    np.savez_compressed(out_dir / f"acts-{ts}.npz", **npz)

    gates_ok = not FAILS
    lines = [
        "# B3 — C5 资产核验 + 数值兼容审计", "",
        f"**Scheme** {args.scheme.upper()}", "",
        f"**Run**: b3-c5-{ts}{' (SMOKE 缩样——正式门槛不宣称通过)' if args.smoke else ''} |"
        f" 资产: frozen ResNet 实测 strides {strides} | calibration=train[:1024] |"
        f" dev=train[1024:1152] | eval=stratified test 1000 | 数值主臂 batch=1", "",
        f"**门禁**: {'✅ 全过' if gates_ok else '❌ ' + '; '.join(FAILS)}", "",
        f"- 资产: sha256 {sha[:16]}… （对卡 {card['checkpoint']['sha256'][:16]}…）；"
        f"加载模型实测 strides {strides}（资产门禁核真实模型而非卡字符串）；"
        f"stratified-1000 acc {acc_plain:.4f}；**永久披露**: 训练按 test 择优",
        f"- 校准步长 Δ/边: {' '.join('%.4g' % s for s in steps)}", "",
        "## 拆分一致性（工程门槛 ≤1pp）", "",
        "| N | acc | 相对 Plain 降幅 | 与 Plain 预测一致率 | 最大 logit 误差 |", "|---|---|---|---|---|",
    ]
    for r in split_rows:
        lines.append(f"| {r['N']} | {r['acc']:.4f} | {r['drop_pp']:.3f}pp |"
                     f" {r['pred_agreement_with_plain_pct']:.2f}% |"
                     f" {r['max_abs_logit_err_vs_plain']:.2e} |")
    lines += ["", "## ① 合法 FRR（同线认证，batch=1，30/类 × 10 = 300）", "",
              "| 臂 | n | 接受 | 拒绝 | 95% 上界 | 正式门槛 |", "|---|---|---|---|---|---|"]
    for r in frr_rows:
        gate = ("评估（0 拒 → 上界 ≤1%）" if r["frozen_gate_evaluated"]
                else "**未评估**（smoke 规模，不宣称通过）")
        lines.append(f"| {r['arm']} | {r['n']} | {r['accepted']} | {r['rejected']} |"
                     f" {r['rule_of_three_95pct_upper']:.3%} | {gate} |")
    lines += ["", "## ② 跨设备/精度独立重算（dev 128，batch=1；QMatch 为测量非门禁）", "",
              "| 臂(实测) | Δ倍率 | 边 | M | ε̄(步) | 跨界率 | QMatch | QMatch(无饱和样本) | 乘积参考 | 并参考 | 边界距(Δ) | SA-1 | SA-2 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in xdev_rows:
        qn = "—" if r["QMatch_nonsat_samples"] is None else f"{r['QMatch_nonsat_samples']:.4f}"
        lines.append(
            f"| {r['arm']} | ×{r['scale_mult']} | {r['edge']} | {r['M']} |"
            f" {r['mean_eps_steps']:.2e} | {r['crossing_marginal']:.2e} |"
            f" {r['QMatch_whole_tensor']:.4f} | {qn} |"
            f" {r['product_ref_mean']:.2e} | {r['union_ref_mean']:.2e} |"
            f" μ{r['boundary_dist_delta_mean']:.3f}/min{r['boundary_dist_delta_min']:.3f} |"
            f" {r['sa1_phase_max_dev']:.3f} | {r['sa2_lag1_dep_ratio']:.2f} |")
    if gpu_note:
        lines += ["", f"**⚠️ {gpu_note}**"]
    lines += ["", "## M_eff（仅探索性；held-out 验证，无预测力即砍）", "",
              "| 臂 | 边 | M_eff | held-out corr | 判定 |", "|---|---|---|---|---|"]
    for r in meff_rows:
        if "M_eff" in r:
            lines.append(f"| {r['arm']} | {r['edge']} | {r['M_eff']:.1f} |"
                         f" {r['heldout_corr']:.3f} |"
                         f" {'保留' if r['predictive'] else '砍（无预测力）'} |")
        else:
            lines.append(f"| {r['arm']} | {r['edge']} | — | — | 不可拟合 |")
    lines += [""] + [f"> {n}" for n in NOTES] + [
        "",
        "**归档**: samples/frr jsonl 逐输入（ID/label/预测/误差/判定）；"
        f"acts-{ts}.npz 原始逐样本激活（各臂×边）——QMatch/ε/边界距离/饱和切分均可从归档重算。",
        "",
    ]
    (logs / "B3_C5.md").write_text("\n".join(lines), encoding="utf-8")

    drop_s = ", ".join(f"N={r['N']}:{r['drop_pp']:.2f}pp" for r in split_rows)
    frr_s = ", ".join(f"{r['arm']}:{r['accepted']}/{r['n']}" for r in frr_rows)
    print(f"B3 C5: gates {'PASS' if gates_ok else 'FAIL'}"
          f"{' (smoke scale)' if args.smoke else ''}; split drops [{drop_s}];"
          f" FRR [{frr_s}]")
    for f in FAILS:
        print(f"  FAIL {f}")
    return 0 if gates_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
