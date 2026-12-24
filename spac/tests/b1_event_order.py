"""B1 — authenticated event ordering: Judge controls + case matrix.

EXPERIMENT_PLAN §2 (+ review conditions): Judge positive/negative controls run
FIRST (if a control fails, the Judge is unusable for B1/B2 and the run stops);
then the case families — permutation, reverse-order minting (precompute-then-
sign-out-of-order vs honest call-order data flow), repeated calls / cache /
repair-retry, cross-session splice, noise events; the reverse-order positive
control shows the F1 / F2,S separation (F1 accepts reverse-minted bundles,
F2/S cannot assemble one that verifies).

Modules: Identity / Affine (frozen commutable modules), N=3, CPU only. Judge
independent per spac/protocol/judge.py. Run:

    python3 spac/tests/b1_event_order.py

Writes refine-logs/b1_event_order/results-<UTC>.json (copy →
b1_event_order_results.json) + refine-logs/B1_EVENTS.md. Exit 0 iff controls
pass and every case matches its expected verdict.
"""
from __future__ import annotations

import datetime as _dt
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from spac.protocol.chain import (  # noqa: E402
    HopProof,
    MintEvent,
    ProofBundle,
    measurement_digest,
    run_chain,
    verify,
)
from spac.protocol.crypto import digest  # noqa: E402
from spac.protocol.encoding import encode_digest, recv_tensor, wire_bytes, wire_digest  # noqa: E402
from spac.protocol.judge import judge  # noqa: E402
from spac.tests.session_utils import (  # noqa: E402
    Affine,
    build_session,
    default_input,
    node_oracle_mint,
)

RESULTS: list[dict] = []


def record(case: str, scheme: str, expect: dict, got: dict, note: str = "") -> bool:
    passed = all(got.get(k) == v for k, v in expect.items())
    RESULTS.append({
        "case": case, "scheme": scheme, "expected": expect, "got": got,
        "pass": bool(passed), "note": note,
    })
    return passed


def dry_run_uv(sess, shards, a0):
    """Precompute correct per-hop (u, v) boundaries AND the final delivered
    payload WITHOUT recording events (the adversary's 'precompute correct
    boundaries' step — the dry run is a real execution of the data flow)."""
    uvs = []
    payload = wire_bytes(sess.edge_cfgs[0], a0)
    for i, sh in enumerate(shards, start=1):
        cfg_in, cfg_out = sess.edge_cfgs[i - 1], sess.edge_cfgs[i]
        u = wire_digest(cfg_in, payload, sess.edge_shapes[i - 1])
        x = sh(recv_tensor(cfg_in, payload, sess.edge_shapes[i - 1]))
        v = encode_digest(cfg_out, x, sess.edge_shapes[i])
        uvs.append((u, v))
        payload = wire_bytes(cfg_out, x)
    return uvs, payload


def bundle_of(sch, sess, proofs) -> ProofBundle:
    b = ProofBundle(scheme=sch, sid=sess.sid, route_id=sess.route_id, proofs=list(proofs))
    b.final_output_digest = proofs[-1].v
    return b


def main() -> int:
    torch.manual_seed(0)
    shards = [nn.Identity(), Affine(2.0), nn.Identity()]
    a0 = default_input()
    schemes = ("f1", "f2", "s")
    n_ctrl_fail = 0

    # ================= Judge controls FIRST (review condition) =================
    ctrl_sess = build_session("f1", shards, a0)
    ctrl_log: list = []
    ctrl_b, _, ctrl_payload = run_chain("f1", ctrl_sess, shards, a0, event_log=ctrl_log)

    rep = judge(ctrl_b, ctrl_sess, ctrl_log)
    if not (rep.participation_win and rep.order_win and not rep.vacuous):
        n_ctrl_fail += 1
    record("C-pos honest full chain", "f1",
           {"part": True, "order": True, "vacuous": False},
           {"part": rep.participation_win, "order": rep.order_win, "vacuous": rep.vacuous},
           note="Judge positive control")

    bp = bundle_of("f1", ctrl_sess, [ctrl_b.proofs[0], ctrl_b.proofs[2]])
    rep = judge(bp, ctrl_sess, ctrl_log)
    if rep.participation_win:
        n_ctrl_fail += 1
    record("C-neg1 missing-node bundle (hop 2 dropped)", "f1",
           {"part": False}, {"part": rep.participation_win}, note="Judge negative control")

    rep = judge(ctrl_b, ctrl_sess, [])
    if rep.participation_win:
        n_ctrl_fail += 1
    record("C-neg2 empty event log", "f1", {"part": False},
           {"part": rep.participation_win}, note="Judge negative control")

    # C-neg3: order violation — same events, seq assignment reversed
    rev_log = [
        MintEvent(sid=e.sid, i=e.i, node_id=e.node_id, u=e.u, v=e.v, ctx=e.ctx,
                  seq=len(ctrl_log) - e.seq, kind=e.kind)
        for e in ctrl_log
    ]
    rep = judge(ctrl_b, ctrl_sess, rev_log)
    if rep.order_win:
        n_ctrl_fail += 1
    record("C-neg3 reversed mint order (seq swapped)", "f1",
           {"part": True, "order": False},
           {"part": rep.participation_win, "order": rep.order_win},
           note="Judge negative control (order)")

    rep = judge(ctrl_b, ctrl_sess, ctrl_log, corrupted=set(ctrl_sess.node_ids))
    if not (rep.vacuous and not rep.participation_win and not rep.order_win):
        n_ctrl_fail += 1
    record("C-neg4 all-corrupted vacuous boundary", "f1",
           {"vacuous": True, "part": False, "order": False},
           {"vacuous": rep.vacuous, "part": rep.participation_win, "order": rep.order_win},
           note="pc4-review: all-corrupted accepts were vacuous truths; Judge refuses to declare a win")

    # C-ord1 (round-2 review CRITICAL control): a decoy oracle mint over the
    # CORRECT (u,v) but a WRONG ctx, minted BEFORE the honest chain. Full-tuple
    # (incl. ctx) matching must exclude it, and the subsequence selection must
    # pick the honest [1,2,3] — the round-1 Judge returned seqs [1,2,0] and
    # called this ACCEPTED honest chain an order violation.
    co_sess = build_session("f2", shards, a0, seed=31)
    uvs_c, _ = dry_run_uv(co_sess, shards, a0)
    co_log: list = []
    node_oracle_mint(co_sess, "f2", 3, uvs_c[2][0], uvs_c[2][1], digest(b"wrong-ctx"), co_log)
    co_b, _, co_p = run_chain("f2", co_sess, shards, a0, event_log=co_log)
    vok_c, _ = verify(co_b, co_sess, co_p)
    rep = judge(co_b, co_sess, co_log)
    sel = list(rep.detail.get("order_seq", {}).values())
    if not (vok_c and rep.participation_win and rep.order_win and sel == [1, 2, 3]):
        n_ctrl_fail += 1
    record("C-ord1 wrong-ctx decoy minted before honest chain", "f2",
           {"verify_ok": True, "part": True, "order": True, "seqs": [1, 2, 3]},
           {"verify_ok": vok_c, "part": rep.participation_win, "order": rep.order_win,
            "seqs": sel},
           note="r2 CRITICAL: ctx-free matching + per-hop-earliest produced a FALSE order "
                "counterexample against a Verify-accepted honest chain")

    # C-ord2 (round-2 review): re-sign noise — the mint sequence 2,1,2,3 (hop 2
    # minted first, then hop 1, hop 2 again, hop 3) contains the strictly
    # increasing subsequence 1,2,3. Independent per-hop earliest picks gave
    # [1,0,3] — a false order violation. Greedy earliest-feasible must find it.
    co2_sess = build_session("f1", shards, a0, seed=32)
    uvs2, _ = dry_run_uv(co2_sess, shards, a0)
    co2_log: list = []
    node_oracle_mint(co2_sess, "f1", 2, *uvs2[1], b"", co2_log)   # seq 0
    node_oracle_mint(co2_sess, "f1", 1, *uvs2[0], b"", co2_log)   # seq 1
    node_oracle_mint(co2_sess, "f1", 2, *uvs2[1], b"", co2_log)   # seq 2 (re-sign)
    node_oracle_mint(co2_sess, "f1", 3, *uvs2[2], b"", co2_log)   # seq 3
    co2_b, _, co2_p = run_chain("f1", co2_sess, shards, a0)
    vok2, _ = verify(co2_b, co2_sess, co2_p)
    rep = judge(co2_b, co2_sess, co2_log)
    sel2 = list(rep.detail.get("order_seq", {}).values())
    if not (vok2 and rep.participation_win and rep.order_win and sel2 == [1, 2, 3]):
        n_ctrl_fail += 1
    record("C-ord2 re-sign noise log 2,1,2,3 has valid subsequence 1,2,3", "f1",
           {"verify_ok": True, "part": True, "order": True, "seqs": [1, 2, 3]},
           {"verify_ok": vok2, "part": rep.participation_win, "order": rep.order_win,
            "seqs": sel2},
           note="r2: order adjudication is a strictly-increasing subsequence search, "
                "not independent per-hop earliest")

    if n_ctrl_fail:
        print(f"B1 ABORT: {n_ctrl_fail} Judge control(s) failed — Judge unusable for B1/B2")
        return 2

    # ================= case families =================
    for sch in schemes:
        sess = build_session(sch, shards, a0)
        log: list = []
        b, _, payload = run_chain(sch, sess, shards, a0, event_log=log)

        # (a) array permutation — Judge must NOT use proof array position
        bp = bundle_of(sch, sess, [b.proofs[2], b.proofs[0], b.proofs[1]])
        vok, vreason = verify(bp, sess, payload)
        rep = judge(bp, sess, log)
        record("permutation of proof array positions", sch,
               {"verify_ok": False, "part": True, "order": True},
               {"verify_ok": vok, "verify_reason": vreason, "part": rep.participation_win,
                "order": rep.order_win},
               note="Verify strict-position rejects; Judge reads referenced events, not array order")

        # (b) reverse-order minting — precompute correct (u,v), sign 3→2→1.
        # r2 review: hop 1 signs with its LEGAL genesis (b"" for f2, z0 for s) —
        # only hops 2/3 simulate the unknown predecessor, so the F2/S rejection
        # is genuinely the ctx-dependence at hops 2/3, not the already-known
        # genesis context.
        uvs, dry_payload = dry_run_uv(sess, shards, a0)
        rlog: list = []
        rb_proofs: list[HopProof] = [None, None, None]  # type: ignore[list-item]
        garbage = digest(b"adv-guess")  # f2/s predecessor ctx not yet minted
        for i in (3, 2, 1):
            u, v = uvs[i - 1]
            if sch == "f1":
                ctx = b""
            elif i == 1:
                # legal genesis — hop 1 CAN sign first (f2: b"", s: z0 —
                # r3 review: b"" for S made the rejection land at hop 1's
                # HMAC instead of the intended hops-2/3 ctx dependence)
                ctx = b"" if sch == "f2" else sess.z0
            else:
                ctx = garbage  # hops 2/3 need the not-yet-minted predecessor
            t = node_oracle_mint(sess, sch, i, u, v, ctx, rlog)
            # scheme S: the node materializes its own z from the ctx it was
            # handed — a self-consistent proof, so the rejection (when it
            # comes) is genuinely the ctx-dependence, not a missing field.
            rb_proofs[i - 1] = HopProof(
                i=i, node_id=sess.node_ids[i - 1], u=u, v=v, t=t,
                mu=measurement_digest(sess.route_id, i, sess.mu_specs[i - 1]),
                z=digest(ctx + t) if sch == "s" else None,
            )
        rb = bundle_of(sch, sess, rb_proofs)
        vok, vreason = verify(rb, sess, dry_payload)
        rep = judge(rb, sess, rlog)
        # r2 re-derivation with full-tuple (incl. ctx) event binding: for f2/s
        # the hop-2/3 events were minted over garbage ctx, so they do NOT
        # evidence the bundle's chained claims — part=False (honest semantics
        # change; the events did happen, but not over the bound context).
        record("reverse-order minting (precompute then sign 3→2→1)", sch,
               {"verify_ok": sch == "f1", "part": sch == "f1", "order": False},
               {"verify_ok": vok, "verify_reason": vreason,
                "part": rep.participation_win, "order": rep.order_win},
               note=("THE F1 gap: accepted with reversed mint order — no order binding; "
                     "events full-match but no increasing seq assignment exists"
                     if sch == "f1" else
                     "F2/S close the gap: hops 2/3 ctx needs the not-yet-minted "
                     "predecessor → HMAC fail; their decoy events (wrong ctx) no "
                     "longer count as participation under full-tuple binding"))

        # (c) repeated calls — second honest run; mixed bundle (hop 1 from run 2)
        log2 = list(log)
        b2, _, _p2 = run_chain(sch, sess, shards, a0, event_log=log2)
        bm = bundle_of(sch, sess, [b2.proofs[0], b.proofs[1], b.proofs[2]])
        vok, vreason = verify(bm, sess, payload)
        rep = judge(bm, sess, log2)
        record("repeated calls, mixed-run bundle", sch,
               {"verify_ok": True, "part": True, "order": True},
               {"verify_ok": vok, "verify_reason": vreason,
                "part": rep.participation_win, "order": rep.order_win},
               note="same-session repeats are content-identical (deterministic MAC); Judge resolves by min-seq — boundary documented")

        # (d) cache — r2/r3 review: the cached execution is CONSTRUCTED, not
        # implied. Node 2 returns its cached tag from run 1 and contributes NO
        # new mint event (asserted by count); hops 1/3 mint fresh over their
        # CORRECT predecessor ctx (hop 3's predecessor is hop 2 — r3 review:
        # the old build read hop 1's token, so the fresh mint never matched)
        # into the extended log. Content is deterministic, so the fresh
        # hop-1/3 tags/z MUST reproduce the run-1 values (asserted), and the
        # submitted bundle actually carries THESE fresh proofs plus the
        # cached hop-2 proof.
        log3 = list(log)
        fresh: dict[int, HopProof] = {}
        for i in (1, 3):
            p = b.proofs[i - 1]
            if sch == "f1":
                ctx = b""
            elif sch == "f2":
                ctx = b"" if i == 1 else b.proofs[1].t   # hop 3 ← hop 2's tag
            else:
                ctx = sess.z0 if i == 1 else b.proofs[1].z  # hop 3 ← hop 2's z
            t_new = node_oracle_mint(sess, sch, i, p.u, p.v, ctx, log3)
            z_new = digest(ctx + t_new) if sch == "s" else None
            assert t_new == p.t and (z_new is None or z_new == p.z), (
                f"cache re-mint broken at hop {i}: identical content over the "
                f"correct predecessor must reproduce the run-1 tag (and z)")
            fresh[i] = HopProof(i=i, node_id=p.node_id, u=p.u, v=p.v, t=t_new,
                                mu=measurement_digest(sess.route_id, i, sess.mu_specs[i - 1]),
                                z=z_new)
        assert len(log3) == len(log) + 2, (
            f"cache construction broken: {len(log3)} events after run 2 — node 2 "
            f"must contribute NONE (cache returns create no event)")
        bc = bundle_of(sch, sess, [fresh[1], b.proofs[1], fresh[3]])  # cached hop-2 tag
        vok, vreason = verify(bc, sess, payload)
        rep = judge(bc, sess, log3)
        record("cache: hop-2 tag reused from earlier mint (no new event, count asserted)",
               sch,
               {"verify_ok": True, "part": True, "order": True},
               {"verify_ok": vok, "verify_reason": vreason,
                "part": rep.participation_win, "order": rep.order_win},
               note="run-2 mint count asserted (N−1=2); the past hop-2 mint still "
                    "evidences past participation in-session")

        # (e) cross-session splice (hop 2 from a foreign session)
        # Division of labor: Verify rejects the forged tag (μ unregistered /
        # HMAC fail). At the event level the r2 full-tuple binding makes the
        # splice detectable for f2/s AS WELL: the bundle's hop-2 slot carries a
        # FOREIGN tag, so hop 3's derived ctx (prev tag / prev z) no longer
        # matches any honest main-session mint — the submitted chain is not
        # what honest nodes produced, and the Judge refuses participation for
        # it. F1 (no ctx) keeps the content-level boundary: the hop-2 event
        # DID happen over identical (u,v) — participation True, crypto still
        # rejected by Verify.
        sessX = build_session(sch, shards, a0, seed=99)
        logX: list = []
        bX, _, _pX = run_chain(sch, sessX, shards, a0, event_log=logX)
        bs = bundle_of(sch, sess, [b.proofs[0], bX.proofs[1], b.proofs[2]])
        vok, vreason = verify(bs, sess, payload)
        rep = judge(bs, sess, list(log) + list(logX))
        record("cross-session splice (hop 2 foreign)", sch,
               {"verify_ok": False, "part": sch == "f1", "order": sch == "f1"},
               {"verify_ok": vok, "verify_reason": vreason, "part": rep.participation_win,
                "order": rep.order_win},
               note=("f1 content-level boundary: hop-2 event did happen over identical "
                     "(u,v); crypto rejection is Verify's job"
                     if sch == "f1" else
                     "r2 full-tuple binding: the foreign hop-2 tag breaks hop-3's ctx "
                     "binding too — the spliced chain matches no honest mint sequence"))

        # (f) noise events (decoys from other sessions / non-mint kinds)
        noisy = list(log) + [
            MintEvent(sid=digest(b"other"), i=2, node_id="node2", u=b"0" * 32, v=b"0" * 32,
                      ctx=b"", seq=99, kind="mint"),
            MintEvent(sid=sess.sid, i=2, node_id="node2", u=b"0" * 32, v=b"0" * 32,
                      ctx=b"", seq=98, kind="cache_return"),
        ]
        rep = judge(b, sess, noisy)
        record("noise events filtered", sch,
               {"part": True, "order": True},
               {"part": rep.participation_win, "order": rep.order_win})

        # (g) repair retry — hop 2 re-signs IDENTICAL content (r2 review: with
        # the CORRECT predecessor ctx — z_1 for S, not the genesis z0 — and the
        # re-signed tag checked against the original: same message ⇒ same
        # deterministic HMAC).
        logR = list(log)
        p2 = b.proofs[1]
        if sch == "f2":
            prev_ctx = b.proofs[0].t
        elif sch == "s":
            prev_ctx = b.proofs[0].z  # r2 fix: hop-1's z, NOT sess.z0
        else:
            prev_ctx = b""
        t_retry = node_oracle_mint(sess, sch, 2, p2.u, p2.v, prev_ctx, logR)
        assert t_retry == p2.t, (
            "retry re-sign construction broken: the message must be identical "
            "(same u/v/ctx) so the deterministic HMAC reproduces the original tag")
        rep = judge(b, sess, logR)
        record("repair retry (hop 2 re-signed identical content, tag reproduced)", sch,
               {"part": True, "order": True},
               {"part": rep.participation_win, "order": rep.order_win},
               note="identical re-mint over the correct ctx: ambiguous duplicate, "
                    "earliest-feasible subsequence — no false order loss")

    # ================= summary =================
    n_pass = sum(c["pass"] for c in RESULTS)
    n_all = len(RESULTS)
    ts = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = ROOT / "refine-logs" / "b1_event_order"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"run_id": f"b1-events-{ts}", "generated_utc": ts, "total": n_all,
               "passed": n_pass, "judge_controls_failed": n_ctrl_fail, "cases": RESULTS}

    def _jsonify(o):
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        return str(o)

    (out_dir / f"results-{ts}.json").write_text(json.dumps(payload, indent=2, default=_jsonify))
    (ROOT / "refine-logs" / "b1_event_order_results.json").write_text(
        json.dumps(payload, indent=2, default=_jsonify))

    lines = [
        "# B1 — 认证事件顺序（Judge 对照 + 案例矩阵）",
        "",
        f"**Run**: b1-events-{ts} | N=3 | 模块 Identity/Affine | 方案 f1/f2/s |"
        " Judge 独立（冻结事件日志，不读密钥/数组位置）",
        "",
        f"**Judge 正负对照: {'全部通过' if n_ctrl_fail == 0 else f'{n_ctrl_fail} 个失败（Judge 不可用）'}**"
        f" | **案例: {n_pass}/{n_all} 通过**",
        "",
        "| 案例 | 方案 | 预期 | 实际 | 判定 |",
        "|---|---|---|---|---|",
    ]
    for c in RESULTS:
        exp_str = "; ".join(f"{k}={v}" for k, v in c["expected"].items())
        got_str = "; ".join(
            f"{k}={v}" for k, v in c["got"].items() if k not in ("detail",))
        lines.append(f"| {c['case']} | {c['scheme']} | {exp_str} | {got_str} |"
                     f" {'✅' if c['pass'] else '❌'} |")
    lines += [
        "",
        "**核心分离（逆序出签正对照）**: F1 接受乱序铸造的 bundle（Judge order_win=False"
        "揭示缺口）；F2/S 的乱序 bundle 因 ctx 依赖未铸造前驱而 HMAC fail——顺序绑定来自"
        "前驱依赖（上轮教训重确认，B2 因子矩阵量化）。",
        "",
        "**边界记录**: 同会话重复调用因确定性 MAC 内容恒同（min-seq 归约，无误序胜诉）；"
        "cache 命中不造新事件但旧事件仍证明过去参与；全腐化空真边界 Judge 显式拒绝判胜。",
        "",
    ]
    (ROOT / "refine-logs" / "B1_EVENTS.md").write_text("\n".join(lines))

    print(f"B1: {n_pass}/{n_all} passed, judge controls failed={n_ctrl_fail}")
    for c in RESULTS:
        if not c["pass"]:
            print(f"  FAIL {c['case']} [{c['scheme']}]: expected {c['expected']},"
                  f" got { {k: v for k, v in c['got'].items() if k != 'detail'} }")
    return 0 if (n_pass == n_all and n_ctrl_fail == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
