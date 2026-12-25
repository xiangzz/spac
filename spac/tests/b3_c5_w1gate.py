"""B3 — C5 W1 deployment-accuracy gate evaluation.

Stage-3 auto-review-loop Round 1, weakness 4: MINIMAL_PROJECT.md's engineering
gate "relative-to-Plain full-test accuracy drop <= 1pp" was never evaluated on
the W1 wire configuration — the C5 split-consistency table compares the
UNQUANTIZED split vs Plain (0.000pp is split equivalence), and C6's 96-input
results are conditional per-edge observations on the clean-correct subset.
The reviewer's minimum fix allows either marking the gate unexecuted or
evaluating the actual frozen W1 configuration over the full population; this
suite does the latter (no retraining, no sweep — reviewer-sanctioned scope).

Stage-3 Round 2, weakness 4 (scope correction): MINIMAL_PROJECT.md:200 fixes
TASK ACCURACY at the FULL 10,000-input test population; the stratified 1,000
subset is the *safety-eval* population. The default run below evaluates the
stratified 1,000 subset (the population shared with the official C5 report —
reported under its own name, not as "full test"); `--full` evaluates the full
10,000. Reviewer's independent full-test execution (Round 2, review-stage/
round2_fulltest.json) preceded this author-official run and is registered in
the report.

Definition under test (frozen W1 deployment configuration):
  - the exact all-W1(edges1-3) arm from the official C5 legal-FRR run
    (modes ["W0","W1","W1","W1"], the frozen calibration steps recorded in
    refine-logs/<scheme>/b3_c5_results.json, N=3, scheme S by default, batch=1);
  - the deployment prediction is what the client actually receives:
    recv_tensor over the session's registered OUTPUT edge codec applied to the
    chain's final payload y (same pattern as b3_c6_same_encoding.py:301);
  - population: default = frozen stratified test 1,000 (100/class, identical
    to the Plain reference evaluation in b3_c5_numeric.py); --full = ALL
    10,000 test inputs (task-accuracy population per frozen plan :200);
  - PERMANENT DISCLOSURE carried in the report: the training procedure
    selected the model on this test set (test-aware model selection). The
    Plain-vs-W1 difference is a DESCRIPTIVE paired difference on the observed
    test population — both arms share the contaminated set, which does NOT
    guarantee generalization biases cancel.

Gate: acc_plain - acc_w1_deployed <= 1.0 pp. Also records per-input verify
acceptance (informational — the official 0-reject FRR gate remains the
300-input b3_c5 run; this acceptance column is extra evidence, not a
replacement gate) and prediction flips vs Plain.

Run:  python3 spac/tests/b3_c5_w1gate.py [--full]
Writes refine-logs/<scheme>/b3_c5_w1gate/results-<UTC>.json (+fixed copy per mode),
per-input <UTC>.jsonl, B3_C5_W1GATE.md (covering every run found in the
directory). Exit 0 iff the gate passes.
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
from spac.protocol.encoding import recv_tensor  # noqa: E402
from spac.tests.run_context import runtime
from spac.tests.b3_utils import (  # noqa: E402
    load_split_model,
    build_real_session,
    stratified_test_indices,
)

FAILS: list[str] = []
MODES = ["W0", "W1", "W1", "W1"]     # the official C5 arm "all-W1(edges1-3)"
SEED_BASE = 400                       # distinct from C5-FRR (300+k) and C6


def test_dataset():
    from torchvision.datasets import CIFAR10
    from spac.tests.run_context import cifar_root
    from torchvision.transforms import Compose, Normalize, ToTensor
    from spac.tests.b3_utils import MEAN, STD
    tf = Compose([ToTensor(), Normalize(MEAN, STD)])
    return CIFAR10(str(cifar_root()), train=False, transform=tf)


def plain_reference(model, indices, device="cpu", batch=250):
    """Plain (unquantized, unsplit-execution) accuracy + per-input predictions,
    computed exactly as b3_c5_numeric.eval_accuracy does."""
    model.eval()
    ds = test_dataset()
    preds, correct, n = [], 0, 0
    with torch.no_grad():
        for s in range(0, len(indices), batch):
            idx = indices[s:s + batch]
            xs = torch.stack([ds[i][0] for i in idx]).to(device)
            ys = torch.tensor([ds[i][1] for i in idx]).to(device)
            p = model(xs).argmax(1)
            preds.extend(p.tolist())
            correct += int((p == ys).sum())
            n += len(idx)
    return correct / n, preds


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true",
                    help="evaluate the FULL 10,000-input test population "
                         "(task-accuracy population, MINIMAL_PROJECT.md:200) "
                         "instead of the stratified 1,000 safety-eval subset")
    ap.add_argument("--scheme", choices=("s", "f2"), default="s",
                    help="recursive state (s, manuscript) or predecessor tag (f2, historical control)")
    args = ap.parse_args()
    logs = ROOT / "refine-logs" / args.scheme

    # Frozen calibration steps come from the OFFICIAL C5 run — the gate is
    # evaluated on the configuration that was actually deployed there.
    source = logs / "b3_c5_results.json"
    if not source.is_file():
        ap.error(f"First run python spac/tests/b3_c5_numeric.py --device cpu --scheme {args.scheme}")
    official = json.loads(source.read_text(encoding="utf-8"))
    if official.get("scheme") != args.scheme or official["smoke"] or official["fails"]:
        ap.error("Calibration must be a successful full C5 run for the selected scheme.")
    steps = official["calibration"]["steps"]
    if len(steps) != 3 or any(not np.isfinite(s) or s <= 0 for s in steps):
        ap.error(f"official C5 calibration steps unreadable: {steps!r}")

    model, shards3, _, card = load_split_model(3)
    if official["asset"]["sha256"] != card["checkpoint"]["sha256"]:
        ap.error("Calibration checkpoint must match the frozen model card.")
    if args.full:
        population = list(range(10_000))
        pop_name = "full test 10,000 (task-accuracy population, plan :200)"
    else:
        population = stratified_test_indices()
        pop_name = "stratified test 1,000 (safety-eval subset, 100/class)"
    if not args.full and len(population) != 1000:
        FAILS.append(f"stratified population is {len(population)}, expected 1000")
    ds = test_dataset()

    acc_plain, preds_plain = plain_reference(model, population)
    # cross-check the Plain reference against the archived official C5 per-input
    # predictions on the shared stratified subset (guards against reference drift)
    c5_samples = sorted((logs / "b3_c5").glob("samples-*.jsonl"))
    if c5_samples and not args.full:
        arch = [json.loads(l) for l in c5_samples[-1].read_text().splitlines() if l.strip()]
        by_idx = {r["test_idx"]: r["pred_plain"] for r in arch}
        mism = sum(1 for i, p in zip(population, preds_plain) if by_idx.get(i) != p)
        if mism:
            FAILS.append(f"Plain reference disagrees with archived C5 predictions "
                         f"on {mism}/1000 inputs")

    rows = []
    n_acc = 0
    with torch.no_grad():
        for k, ti in enumerate(population):
            a0 = ds[ti][0].unsqueeze(0)
            sess = build_real_session(args.scheme, shards3, a0, MODES, steps,
                                      seed=SEED_BASE + k)
            b, _, y = run_chain(args.scheme, sess, shards3, a0)
            ok, r = verify(b, sess, y)
            n_acc += int(ok)
            pred_w1 = int(recv_tensor(sess.edge_cfgs[3], y, (1, 10)).argmax())
            rows.append({
                "test_idx": int(ti), "label": int(ds[ti][1]),
                "pred_plain": int(preds_plain[k]), "pred_w1_deployed": pred_w1,
                "verify_accepted": bool(ok), "reason": (r or "")[:80],
            })

    acc_w1 = sum(r["pred_w1_deployed"] == r["label"] for r in rows) / len(rows)
    drop_pp = (acc_plain - acc_w1) * 100
    agree = float(np.mean([r["pred_w1_deployed"] == r["pred_plain"] for r in rows])) * 100
    flips = [r for r in rows if r["pred_w1_deployed"] != r["pred_plain"]]
    harmful_flips = [r for r in flips
                     if r["pred_plain"] == r["label"] and r["pred_w1_deployed"] != r["label"]]
    if n_acc != len(rows):
        FAILS.append(f"unexpected honest rejection: {n_acc}/{len(rows)} accepted")
    gate_pass = drop_pp <= 1.0
    if not gate_pass:
        FAILS.append(f"W1 deployment accuracy drop {drop_pp:.3f}pp > 1pp gate")

    gate_pass = gate_pass and not FAILS
    ts = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = logs / "b3_c5_w1gate"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "scheme": args.scheme, "environment": runtime("cpu"),
        "run_id": f"b3-c5w1gate-{ts}", "generated_utc": ts,
        "asset": {"sha256": official["asset"]["sha256"]},
        "population_mode": "full-10000" if args.full else "stratified-1000",
        "purpose": "Paired descriptive accuracy and honest verification on the selected population.",
        "configuration": {
            "arm": "all-W1(edges1-3)", "modes": MODES, "scheme": args.scheme, "N": 3,
            "batch": 1, "calibration_steps": steps,
            "calibration_source": f"official {official['run_id']}",
            "seed_base": SEED_BASE,
            "prediction_readout": "recv_tensor(output edge cfg, final payload y)"
                                  " — what the client receives (C6 pattern)",
        },
        "population": {"n": len(rows), "source": pop_name},
        "plain_reference": {"acc": acc_plain},
        "w1_deployed": {"acc": acc_w1, "drop_pp": drop_pp,
                        "pred_agreement_with_plain_pct": agree,
                        "verify_accepted": n_acc, "verify_total": len(rows),
                        "flips_vs_plain": len(flips),
                        "harmful_flips_plain_correct_to_wrong": len(harmful_flips)},
        "gate": {"threshold_pp": 1.0, "drop_pp": drop_pp, "pass": gate_pass},
        "permanent_disclosure": "training selected the model on this test set "
                                "(test-aware model selection); the Plain-vs-W1 "
                                "difference is a DESCRIPTIVE paired difference "
                                "on the observed test population — shared "
                                "contamination does not guarantee generalization "
                                "biases cancel",
        "fails": FAILS,
    }
    (out_dir / f"results-{ts}.json").write_text(json.dumps(payload, indent=2))
    fixed = ("b3_c5_w1gate_full_results.json" if args.full
             else "b3_c5_w1gate_results.json")
    (logs / fixed).write_text(json.dumps(payload, indent=2))
    (out_dir / f"per-input-{ts}.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows))

    # Report covers every run found in the directory (subset + full).
    all_runs = []
    for rf in sorted(out_dir.glob("results-*.json")):
        try:
            rj = json.loads(rf.read_text())
            all_runs.append(rj)
        except Exception:  # noqa: BLE001 — corrupt sidecar never breaks the gate
            pass
    lines = [
        "# B3 — C5 W1 部署精度门槛", "",
        f"方案 {args.scheme.upper()}。全测试集与分层子集分别列出。", "",
        "| Run | 人群 | Plain acc | W1 部署 acc | 降幅（门槛 ≤1pp） | 一致率 | 翻转 | verify |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for rj in all_runs:
        p = rj["population"]; w = rj["w1_deployed"]
        # legacy R1-era sidecars predate the population_mode field; derive the
        # label from the recorded size so they keep rendering instead of crashing
        mode = rj.get("population_mode") or ("full-10000" if p.get("n") == 10_000
                                             else "stratified-1000")
        lines.append(
            f"| {rj['run_id']} | {p['n']:,}（{('全测试' if mode=='full-10000' else '分层子集')}）"
            f" | {rj['plain_reference']['acc']:.4f} | {w['acc']:.4f} "
            f"| **{w['drop_pp']:.3f}pp {'✅' if rj['gate']['pass'] else '❌'}** "
            f"| {w['pred_agreement_with_plain_pct']:.2f}% "
            f"| {w['flips_vs_plain']}（有害 {w['harmful_flips_plain_correct_to_wrong']}）"
            f" | {w['verify_accepted']}/{w['verify_total']} |")
    lines += [
        "",
        f"- 本 Run: {'✅ 通过' if gate_pass else '❌ ' + '; '.join(FAILS)}；"
        f"人群 = {pop_name}",
        f"- 配置: all-W1(edges1-3)，冻结校准步长 Δ = "
        f"{' '.join('%.4g' % s for s in steps)}（源: 官方 {official['run_id']}）",
        "- 部署预测读出: recv_tensor(输出边 cfg, 最终 payload y)——客户端实际"
        "收到的张量（C6 同款模式；R2 评审者逐行重算零差异确认）",
        f"- 种子: {SEED_BASE}+k（与 C5-FRR 的 300+k、C6 区分）",
        "- 记录完整验证结果，任何诚实拒绝均使本轮检查失败。",
        "",
        "**永久披露**: 训练按 test 择优（test-aware model selection）——绝对精度"
        "受此污染；Plain↔W1 之差是**已观察测试人群上的描述性配对差**（两臂共用"
        "受污染测试集，不保证泛化偏差自动抵消）。",
        "",
        "**归档**: 每运行 per-input jsonl 逐输入（ID/label/Plain 预测/W1 部署"
        "预测/verify 判定）——精度、一致率、翻转均可从归档重算。",
        "",
    ]
    (logs / "B3_C5_W1GATE.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"B3 C5 W1GATE[{pop_name.split('(')[0].strip()}]: "
          f"{'PASS' if gate_pass else 'FAIL'}; "
          f"plain {acc_plain:.4f} -> w1 {acc_w1:.4f} (drop {drop_pp:.3f}pp); "
          f"agree {agree:.2f}%; flips {len(flips)} (harmful {len(harmful_flips)}); "
          f"verify {n_acc}/{len(rows)}")
    for f in FAILS:
        print(f"  FAIL {f}")
    return 0 if gate_pass and not FAILS else 1


if __name__ == "__main__":
    raise SystemExit(main())
