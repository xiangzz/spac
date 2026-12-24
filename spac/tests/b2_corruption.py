"""B2 — static corruption matrix (MINIMAL_PROJECT §7.2 frozen scope).

N=3 and N=5 controllable modules, EVERY static corrupted subset k=0..N-1
(the k=N row is the lose-the-honest-anchor boundary, reported separately and
never counted as evidence). Corrupted nodes run evil shards under their
REGISTERED μ claim (A08 semantics) with honest transport; per subset we
report, for f2 and s:

    verify_accept  — the chain still verifies (expected: boundary accept)
    judge_part     — honest (non-corrupted) hops' participation is fully
                     evidenced by their own mint events (the A10 guarantee)
    judge_order    — those honest events are in path order
    violation      — verify_accept ∧ NOT judge_part  (PPA violation; expect 0;
                     participation ONLY — order failures are counted in their
                     own column, never as PPA, r4 definition)

Position classes for N=5 subsets are labelled (单独前驱 / 单独末端 / 连续中段 /
不连续) exactly as the frozen plan words them. The MINIMAL plan's real-model
N=5 k={0,1,2,4} deployment arm is **NOT implemented** (disclosed, not implied):
this script runs the controlled-module matrix only — the deterministic
backbone that was reviewed and officially run (b2-corrupt-20261006T234417Z).
No `--real` flag exists; wiring a real-model arm would be new post-approval
scope and would require a fresh review round.

Run:  python3 spac/tests/b2_corruption.py
Writes refine-logs/b2_corruption/results-<UTC>.json (+copy), per-input
records-<UTC>.jsonl (r4: FULL-hex per-input archive — sid, corrupted set,
events, proofs, delivered digest, verify + judge verdicts, replayable), and
B2_CORRUPTION.md (conclusion generated from the ACTUAL counts).
"""
from __future__ import annotations

import datetime as _dt
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from spac.protocol.crypto import digest  # noqa: E402
from spac.protocol.chain import run_chain, verify  # noqa: E402
from spac.protocol.judge import judge  # noqa: E402
from spac.tests.session_utils import Affine, build_session, default_input  # noqa: E402

ROWS: list[dict] = []
RECORDS: list[dict] = []


def _ev(events):
    return [{"sid": e.sid.hex(), "i": e.i, "node_id": e.node_id, "seq": e.seq,
             "kind": e.kind, "u": e.u.hex(), "v": e.v.hex(), "ctx": e.ctx.hex()}
            for e in (events or []) if e.kind == "mint"]


def _pf(proofs):
    return [{"i": p.i, "node_id": p.node_id, "mu": p.mu.hex(), "u": p.u.hex(),
             "v": p.v.hex(), "t": p.t.hex(),
             "z": None if p.z is None else p.z.hex()} for p in (proofs or [])]


def classify(N: int, subset: tuple[int, ...]) -> str:
    if not subset:
        return "k=0 (honest)"
    if subset == (1,):
        return "单独前驱"
    if subset == (N,):
        return "单独末端"
    if len(subset) > 1 and list(subset) == list(range(subset[0], subset[-1] + 1)):
        return "连续段" if not (subset[0] == 1 or subset[-1] == N) else "连续含端点"
    return "不连续"


def evil_factor(pos: int) -> float:
    """Fabricated-but-self-consistent compute for a corrupted hop (A08/A10)."""
    return 2.0 + 0.37 * pos


def matrix_rows(N: int, scheme: str, n_inputs: int = 4) -> None:
    shards_base = [nn.Identity()] + [Affine(2.0) for _ in range(N - 2)] + [nn.Identity()]
    positions = list(range(1, N + 1))
    subsets = [c for k in range(0, N) for c in itertools.combinations(positions, k)]
    for subset in subsets:
        subset = tuple(subset)
        n_accept = n_part = n_order = n_viol = n_order_viol = 0
        for t in range(n_inputs):
            a0 = default_input((8 * N,))
            a0 = (a0 * (1.0 + 0.01 * t)).detach().clone()
            sess = build_session(scheme, shards_base, a0, seed=41 + t)
            evil = list(shards_base)
            for pos in subset:
                f = evil_factor(pos)
                evil[pos - 1] = Affine(f) if not isinstance(evil[pos - 1], nn.Identity) else _Scale(f)
            log: list = []
            b, _, y = run_chain(scheme, sess, evil, a0, event_log=log)
            ok, reason = verify(b, sess, y)
            corrupted = {sess.node_ids[p - 1] for p in subset}
            rep = judge(b, sess, log, corrupted=corrupted)
            part_ok = rep.participation_win and not rep.vacuous
            n_accept += int(ok)
            n_part += int(part_ok)
            n_order += int(rep.order_win)
            n_viol += int(ok and not part_ok)                    # PPA: participation only
            n_order_viol += int(ok and part_ok and not rep.order_win)  # separate (r4)
            # r4 MAJOR 6: per-input FULL-hex record — every trial replayable
            RECORDS.append({
                "N": N, "scheme": scheme, "subset": list(subset), "trial": t,
                "sid": sess.sid.hex(), "corrupted": sorted(corrupted),
                "events": _ev(log), "proofs": _pf(b.proofs),
                "delivered_digest": digest(y).hex(),
                "final_output_digest": None if b.final_output_digest is None
                else b.final_output_digest.hex(),
                "verify": {"ok": bool(ok), "reason": reason},
                "judge": {"participation_win": rep.participation_win,
                          "order_win": rep.order_win, "vacuous": rep.vacuous,
                          "detail": {k: str(v) for k, v in rep.detail.items()}},
                "ppa_violation": bool(ok and not part_ok
                                      and set(sess.node_ids) - corrupted),
                "order_violation": bool(ok and part_ok and not rep.order_win),
            })
        ROWS.append({
            "N": N, "scheme": scheme, "subset": list(subset), "k": len(subset),
            "class": classify(N, subset), "trials": n_inputs,
            "verify_accept": n_accept == n_inputs,
            "judge_part": n_part == n_inputs, "judge_order": n_order == n_inputs,
            "violations": n_viol, "order_violations": n_order_viol,
            # r3 review: the pass condition must check EVERY property the
            # report claims — participation AND order (mutating judge's order
            # verdicts alone used to leave this matrix 80/80).
            "pass": (n_viol == 0 and n_accept == n_inputs
                     and n_part == n_inputs and n_order == n_inputs),
            "note": ("boundary accept (A07/A08/A10 family) — honest evidence intact"
                     if subset else "honest baseline row"),
        })
    # k=N boundary: no honest anchor — Judge refuses (vacuous), never a win
    subset = tuple(range(1, N + 1))
    a0 = default_input((8 * N,))
    sess = build_session(scheme, shards_base, a0, seed=41)
    evil = [_Scale(evil_factor(p)) if isinstance(shards_base[p - 1], nn.Identity)
            else Affine(evil_factor(p)) for p in subset]
    log: list = []
    b, _, y = run_chain(scheme, sess, evil, a0, event_log=log)
    ok, reason = verify(b, sess, y)
    rep = judge(b, sess, log, corrupted=set(sess.node_ids))
    RECORDS.append({
        "N": N, "scheme": scheme, "subset": list(subset), "trial": 0,
        "sid": sess.sid.hex(), "corrupted": sorted(sess.node_ids),
        "events": _ev(log), "proofs": _pf(b.proofs),
        "delivered_digest": digest(y).hex(),
        "final_output_digest": None if b.final_output_digest is None
        else b.final_output_digest.hex(),
        "verify": {"ok": bool(ok), "reason": reason},
        "judge": {"participation_win": rep.participation_win,
                  "order_win": rep.order_win, "vacuous": rep.vacuous,
                  "detail": {k: str(v) for k, v in rep.detail.items()}},
        "ppa_violation": False,   # no honest node exists — vacuous, not a violation
        "order_violation": False,
    })
    ROWS.append({
        "N": N, "scheme": scheme, "subset": list(subset), "k": N,
        "class": "k=N 全腐化（空真边界）", "trials": 1,
        "verify_accept": bool(ok), "judge_part": False, "judge_order": False,
        "violations": 0, "order_violations": 0,
        "pass": bool(ok) and rep.vacuous,
        "note": "失去诚实锚点：Judge 显式空真，不计为安全证据也不计违反",
    })


class _Scale(nn.Module):
    def __init__(self, f: float) -> None:
        super().__init__()
        self.f = f

    def forward(self, x):
        return x * self.f


def main() -> int:
    torch.manual_seed(0)
    for N in (3, 5):
        for scheme in ("f2", "s"):
            matrix_rows(N, scheme)

    n_pass = sum(r_["pass"] for r_ in ROWS)
    n_all = len(ROWS)
    n_viol = sum(r_["violations"] for r_ in ROWS)
    n_order_viol = sum(r_["order_violations"] for r_ in ROWS)
    n_inputs_total = len(RECORDS)
    ts = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = ROOT / "refine-logs" / "b2_corruption"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"run_id": f"b2-corrupt-{ts}", "generated_utc": ts, "total": n_all,
               "passed": n_pass, "total_violations": n_viol,
               "total_order_violations": n_order_viol, "rows": ROWS}

    def _jsonify(o):
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        return str(o)

    (out_dir / f"results-{ts}.json").write_text(json.dumps(payload, indent=2, default=_jsonify))
    (ROOT / "refine-logs" / "b2_corruption_results.json").write_text(
        json.dumps(payload, indent=2, default=_jsonify))
    # r4 MAJOR 6: per-input raw archive — every trial individually replayable
    rec_jsonl = "\n".join(json.dumps(r, default=_jsonify) for r in RECORDS)
    (out_dir / f"records-{ts}.jsonl").write_text(rec_jsonl)
    (ROOT / "refine-logs" / "b2_corruption_records.jsonl").write_text(rec_jsonl)

    lines = [
        "# B2 — 静态腐化矩阵（N=3/5 全子集 × f2/s）",
        "",
        f"**Run**: b2-corrupt-{ts} | 腐化节点: 邪恶 shard + 保留注册 μ（A08 语义），"
        "传输诚实 | 判定: Verify 接受（边界）∧ Judge 诚实覆盖 ∧ 有序 | **PPA 违反 = 接受 ∧ 诚实参与无证据**",
        "",
        f"**结果: {n_pass}/{n_all} 行符合预期 | PPA 违反总数 = {n_viol}**",
        "",
        "| N | 方案 | 腐化子集 | k | 位置类 | Verify 接受 | Judge 诚实覆盖 | Judge 有序 | 违反 | 判定 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r_ in ROWS:
        lines.append(
            f"| {r_['N']} | {r_['scheme']} | {r_['subset']} | {r_['k']} | {r_['class']} |"
            f" {'✅' if r_['verify_accept'] else '❌'} |"
            f" {'✅' if r_['judge_part'] else '—' if r_['k'] == r_['N'] else '❌'} |"
            f" {'✅' if r_['judge_order'] else '—' if r_['k'] == r_['N'] else '❌'} |"
            f" {r_['violations']} | {'✅' if r_['pass'] else '❌'} |")
    # conclusions generated from the ACTUAL counts (r3 review: never assert a
    # property the pass condition does not check; r4 MINOR 2: every clause of
    # the conclusion is conditional on the measured counts — no fixed text)
    n_kn = [r_ for r_ in ROWS if r_["k"] < r_["N"]]
    n_accept_ok = sum(r_["verify_accept"] for r_ in n_kn)
    n_part_ok = sum(r_["judge_part"] for r_ in n_kn)
    n_order_ok = sum(r_["judge_order"] for r_ in n_kn)
    concl = []
    if n_viol == 0 and n_part_ok == len(n_kn) and n_order_ok == len(n_kn):
        concl.append(
            "**结论（由实际计数生成；有界证据）**: k≤N−1 的被测静态子集下，腐化节点能自洽通过 "
            f"Verify（{n_accept_ok}/{len(n_kn)} 行边界接受，A07/A08/A10 能力边界——非 PPA 失败），"
            f"且诚实节点的参与证据在全部 {n_part_ok}/{len(n_kn)} 行完整、{n_order_ok}/{len(n_kn)} 行"
            f"有序；**PPA 违反 = {n_viol}，顺序违反单列 = {n_order_viol}**。")
    else:
        concl.append(
            f"**结论（由实际计数生成）**: 与预期不符——边界接受 {n_accept_ok}/{len(n_kn)}，诚实覆盖 "
            f"{n_part_ok}/{len(n_kn)}，有序 {n_order_ok}/{len(n_kn)}，**PPA 违反 = {n_viol}**，"
            f"顺序违反 = {n_order_viol}。上述任何非零/未满计数都是真实发现，不在此掩饰。")
    concl.append(
        f"k=N 边界行 {n_all - len(n_kn)} 条（空真，单列）：全腐化 = 失去诚实锚点，Judge 显式空真，"
        "不作证据。")
    concl.append(
        f"**归档**: records-{ts}.jsonl 逐输入完整非密钥字段（{n_inputs_total} 条：sid/腐化集/事件/"
        "证明全 hex/交付摘要/Verify+Judge 判定）——每条可独立重放。")
    lines += [""] + concl + [""]
    (ROOT / "refine-logs" / "B2_CORRUPTION.md").write_text("\n".join(lines))

    print(f"B2 corruption matrix: {n_pass}/{n_all} rows passed, violations={n_viol}")
    for r_ in ROWS:
        if not r_["pass"]:
            print(f"  FAIL N={r_['N']} {r_['scheme']} subset={r_['subset']}:"
                  f" accept={r_['verify_accept']} part={r_['judge_part']} viol={r_['violations']}")
    return 0 if n_pass == n_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
