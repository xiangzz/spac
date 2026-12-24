"""B2 — attack catalog A01–A12 (MINIMAL_PROJECT §7.2 frozen table).

Every attack is executed against the B0-FIXED protocol (verify/judge) and the
B2-C baselines (Output/Last/OrigC/Reg per the frozen mapping audit), through
one identical wire transport (R-Wire). Per-row expectation comes from the
frozen table; A07/A08/A10 boundary accepts are NEGATIVE CONTROLS (capability
boundaries, not protocol failures) and are reported as such — never counted
as misacceptance. A02-W2 / A11 same-encoding accepts are recorded and handed
to B3.

Threat levels: T0 network attacker (controls comm, may call honest RunHop,
no keys) / T1 node corruption (has the corrupted nodes' keys). Judge reads
only the frozen pre-submission MintEvent log + bundle + registry.

Run:  python3 spac/tests/b2_catalog.py
Writes refine-logs/b2_catalog/results-<UTC>.json (+ copy) and B2_CATALOG.md.
Exit 0 iff every row matches the frozen expectation.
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

from spac.protocol.chain import HopProof, ProofBundle, measurement_digest, run_chain, verify  # noqa: E402
from spac.protocol.crypto import digest, frame, tag  # noqa: E402
from spac.protocol.encoding import (  # noqa: E402
    parse_W0,
    wire_bytes,
    wire_digest,
)
from spac.protocol.judge import judge  # noqa: E402
from spac.schemes.baselines import (  # noqa: E402
    run_baseline,
    verify_last,
    verify_origc,
    verify_output,
    verify_reg,
)
from spac.tests.session_utils import (  # noqa: E402
    Affine,
    build_session,
    default_input,
    node_oracle_mint,
)

ROWS: list[dict] = []


def _ev(events):
    """Full-hex mint-event archive (shared by row() and the A12 trials)."""
    return [{"sid": e.sid.hex(), "i": e.i, "node_id": e.node_id, "seq": e.seq,
             "kind": e.kind, "u": e.u.hex(), "v": e.v.hex(), "ctx": e.ctx.hex()}
            for e in (events or []) if e.kind == "mint"]


def _pf(proofs):
    """Full-hex proof archive (shared by row() and the A12 trials)."""
    return [{"i": p.i, "node_id": p.node_id, "mu": p.mu.hex(),
             "u": p.u.hex(), "v": p.v.hex(), "t": p.t.hex(),
             "z": None if p.z is None else p.z.hex()}
            for p in (proofs or [])]


def row(aid: str, variant: str, target: str, threat: str, expected: bool,
        got: bool, reason: str, note: str = "", events: list | None = None,
        judge_detail: dict | None = None, pass_override: bool | None = None,
        bundle_proofs=None, sid: bytes | None = None,
        trials: list | None = None) -> None:
    """Record one verdict. r3 review: rows must archive the ACTUAL frozen
    events, the submitted bundle's proof fields, and per-verdict Judge detail
    — not just summary booleans; `pass_override` lets a row assert properties
    beyond accept/reject equality (e.g. A12's retry-recovery counts).
    r4 review: archived bytes are FULL hex (display truncates); events carry
    sid; rows record the session id (r6 replay requirement).
    r5 review: EVERY row (verify rows included) records sid; protocol verify
    rows archive the frozen events and the submitted bundle's proofs; A12
    archives one record per trial. Baseline rows carry sid only — baselines
    have no protocol event log.
    r6 review: the A12 SUMMARY row's own sid stays None BY DESIGN — it spans
    30 different sessions; the complete submissions (fault + retry, with
    sid/route/proofs/events/delivered digest) live in its per-trial records.
    Correct claim: 100/101 rows carry sid, the 101st carries them per-trial."""
    ROWS.append({
        "attack": aid, "variant": variant, "target": target, "threat": threat,
        "expected_accept": expected, "accepted": bool(got), "reason": reason,
        "pass": bool(expected == got) if pass_override is None else bool(pass_override),
        "note": note,
        "sid": None if sid is None else sid.hex(),
        "events": [{"sid": e.sid.hex(), "i": e.i, "node_id": e.node_id, "seq": e.seq,
                    "kind": e.kind, "u": e.u.hex(), "v": e.v.hex(), "ctx": e.ctx.hex()}
                   for e in (events or []) if e.kind == "mint"],
        "proofs": [{"i": p.i, "node_id": p.node_id, "mu": p.mu.hex(),
                    "u": p.u.hex(), "v": p.v.hex(), "t": p.t.hex(),
                    "z": None if p.z is None else p.z.hex()}
                   for p in (bundle_proofs or [])],
        "judge_detail": judge_detail or {},
        "trials": trials or [],
    })


def flip_byte(payload: bytes) -> bytes:
    b = bytearray(payload)
    b[0] ^= 0x01
    return bytes(b)


def w2_same_bin(cfg, payload: bytes, frac: float = 0.4) -> bytes:
    """W2 same-encoding replacement: move every float to a DIFFERENT value
    inside the SAME int8 bin (rint((q+0.4)) == q) — wire floats change, the
    authenticated codes do not."""
    a = np.frombuffer(payload, dtype="<f4").astype(np.float64).copy()
    q = np.rint(a / cfg.scale)
    a2 = np.clip(q + frac, -127.0, 127.0) * cfg.scale
    return a2.astype("<f4").tobytes()


def bundle_of(sch, sess, proofs) -> ProofBundle:
    proofs = list(proofs)
    b = ProofBundle(scheme=sch, sid=sess.sid, route_id=sess.route_id, proofs=proofs)
    # empty list is the A03 parser-control row: keep the digest well-formed so
    # the rejection comes from the hop-count check, not from a crash here
    b.final_output_digest = proofs[-1].v if proofs else digest(b"empty-parser-control")
    return b


def reshard(bundle, proof, prev_ctx, sess, sch, new_u=None, new_v=None, new_mu=None,
            new_i=None):
    """Re-mint a hop proof over modified fields with the node's own key
    (T1 re-sign helper)."""
    p2 = HopProof(
        i=new_i if new_i is not None else proof.i,
        node_id=proof.node_id,
        mu=new_mu if new_mu is not None else proof.mu,
        u=new_u if new_u is not None else proof.u,
        v=new_v if new_v is not None else proof.v,
        t=proof.t,
        z=proof.z,
    )
    ctx = b"" if sch == "f1" else prev_ctx
    m = frame(sess.sid, sess.route_id, str(p2.i).encode(), p2.node_id.encode(),
              p2.mu, p2.u, p2.v, ctx)
    p2.t = tag(sess.hop_keys[p2.node_id], m)
    if sch == "s":
        p2.z = digest(prev_ctx + p2.t)
    return p2


def main() -> int:
    torch.manual_seed(0)
    shards = [nn.Identity(), Affine(2.0), nn.Identity()]
    a0 = default_input()
    a0x = default_input() * 1.5
    schemes = ("f1", "f2", "s")

    # ================= A01 首跳输入替换 (T0 → 拒绝) =================
    for sch in schemes:
        sess = build_session(sch, shards, a0)
        log1: list = []
        b, _, y = run_chain(sch, sess, shards, a0x, event_log=log1)  # honest, unregistered input
        ok, r = verify(b, sess, y)
        assert not ok and "registered session input" in r, (
            f"A01 verify must reject on the input registration pin, got: {r}")
        row("A01", "honest chain on unregistered input a0'", f"verify-{sch}", "T0",
            False, ok, r, events=log1, bundle_proofs=b.proofs, sid=sess.sid)
        # r3 review: judge the ACTUAL frozen log of that execution — the nodes
        # really did mint over a0' content, so participation is real; the
        # input swap is Verify's registration pinning, not a participation
        # claim. Both verdicts recorded separately.
        rep = judge(b, sess, log1)
        row("A01", "honest chain on unregistered input a0'", f"judge-{sch}", "T0",
            True, rep.participation_win and rep.order_win,
            f"part={rep.participation_win}, order={rep.order_win} — nodes minted real "
            f"events over a0' content; input binding is Verify's job",
            events=log1, bundle_proofs=b.proofs, sid=sess.sid,
            judge_detail={k: str(v) for k, v in rep.detail.items()})
    # baselines on the same attack (session built for honest a0; attacker delivers a0')
    sessA = build_session("f2", shards, a0)
    bb, _, yb = run_baseline("output", sessA, shards, a0x)
    ok, r = verify_output(bb, parse_W0(
        run_baseline("output", build_session("f2", shards, a0), shards, a0)[2],
        sessA.edge_shapes[-1]))
    row("A01", "honest chain on unregistered input a0'", "base-A", "T0", False, ok, r,
        sid=sessA.sid, note="Output recomputes reference: input swap changes y → reject")
    bl, _, yl = run_baseline("last", sessA, shards, a0x)
    ok, r = verify_last(bl, sessA)
    row("A01", "honest chain on unregistered input a0'", "base-B", "T0", True, ok, r,
        sid=sessA.sid,
        note="Last binds only sid‖E(y): no input pinning → ACCEPT (differentiation)")
    bc, _, yc = run_baseline("origc", sessA, shards, a0x)
    ok, r = verify_origc(bc, sessA, yc)
    row("A01", "honest chain on unregistered input a0'", "base-C", "T0", False, ok, r,
        sid=sessA.sid)
    bg, _, yg = run_baseline("reg", sessA, shards, a0x)
    ok, r = verify_reg(bg, sessA)
    row("A01", "honest chain on unregistered input a0'", "base-E", "T0", True, ok, r,
        sid=sessA.sid, note="Reg authenticates no u/v: input swap invisible → ACCEPT")

    # ================= A02 链路改包保留原标签 (T0) =================
    # W0 / W1 edges: flip a wire byte, keep all tags
    for sch in schemes:
        for modes, edge in ((["W0", "W0", "W0", "W0"], "W0"), (["W0", "W1", "W0", "W0"], "W1")):
            sess = build_session(sch, shards, a0, modes=modes)
            logA: list = []
            b, _, y = run_chain(sch, sess, shards, a0, event_log=logA,
                                tamper=lambda n, pl: flip_byte(pl) if n == "wire_into_2" else pl)
            ok, r = verify(b, sess, y)
            row("A02", f"{edge} wire flip into hop 2 (tags kept)", f"verify-{sch}", "T0",
                False, ok, r, events=logA, bundle_proofs=b.proofs, sid=sess.sid)
    # W2 edge: same-bin float replacement — codes (and u) unchanged
    for sch in schemes:
        sess = build_session(sch, shards, a0, modes=["W0", "W2", "W0", "W0"])

        def tamper_w2(name, pl, _s=sess):
            if name == "wire_into_2":
                return w2_same_bin(_s.edge_cfgs[1], pl)
            return pl

        logA2: list = []
        b, _, y = run_chain(sch, sess, shards, a0, tamper=tamper_w2, event_log=logA2)
        ok, r = verify(b, sess, y)
        row("A02", "W2 same-bin float replacement into hop 2", f"verify-{sch}", "T0",
            True, ok, r, events=logA2, bundle_proofs=b.proofs, sid=sess.sid,
            note="accepted by design → semantic effect measured in B3")
    # baselines on the W0 flip (mid-chain tamper): Output y changes → reject;
    # Last accepts (tag over delivered); OrigC rejects (continuity); Reg accepts
    sess = build_session("f2", shards, a0, modes=["W0", "W0", "W0", "W0"])
    bo, _, yo = run_baseline("output", sess, shards, a0,
                             tamper=lambda n, pl: flip_byte(pl) if n == "wire_into_2" else pl)
    y_ref = run_baseline("output", sess, shards, a0)[2]
    ok, r = verify_output(bo, parse_W0(y_ref, sess.edge_shapes[-1]))
    row("A02", "W0 wire flip into hop 2", "base-A", "T0", False, ok, r, sid=sess.sid)
    bl, _, yl = run_baseline("last", sess, shards, a0,
                             tamper=lambda n, pl: flip_byte(pl) if n == "wire_into_2" else pl)
    ok, r = verify_last(bl, sess)
    row("A02", "W0 wire flip into hop 2", "base-B", "T0", True, ok, r, sid=sess.sid,
        note="Last never sees mid-chain state")
    bc, _, yc = run_baseline("origc", sess, shards, a0,
                             tamper=lambda n, pl: flip_byte(pl) if n == "wire_into_2" else pl)
    ok, r = verify_origc(bc, sess, yc)
    row("A02", "W0 wire flip into hop 2", "base-C", "T0", False, ok, r, sid=sess.sid)
    bg, _, yg = run_baseline("reg", sess, shards, a0,
                             tamper=lambda n, pl: flip_byte(pl) if n == "wire_into_2" else pl)
    ok, r = verify_reg(bg, sess)
    row("A02", "W0 wire flip into hop 2", "base-E", "T0", True, ok, r, sid=sess.sid,
        note="Reg authenticates no dataflow → mid-chain tamper invisible")
    # r3-fix evidence rows for the baseline delivery semantics:
    # (i) Last now mints its MAC over the PRODUCED final bytes BEFORE delivery
    #     — flipping the delivered payload breaks the MAC (the old
    #     sign-after-tamper order re-authenticated the tampered output).
    blf, _, _ = run_baseline("last", sess, shards, a0, output_hook=flip_byte)
    ok, r = verify_last(blf, sess)
    assert not ok, "Last delivery tamper must reject under sign-then-deliver"
    row("A02", "final-delivery byte flip (MAC minted over produced bytes)", "base-B",
        "T0", False, ok, r, sid=sess.sid,
        note="r3 修复证据：先出签后交付——翻转交付字节破坏 MAC")
    # (ii) OrigC enforces the same delivered-payload FORMAT contract as the
    #      main protocol: a 2-byte final payload whose declaration is CORRECTLY
    #      re-signed (T1) still fails check_wire_payload before any digest.
    bcf, _, _ = run_baseline("origc", sess, shards, a0)
    short = b"\x00\x01"
    v_short = wire_digest(sess.edge_cfgs[-1], short, sess.edge_shapes[-1])
    h3 = bcf.hops[-1]
    h3.v = v_short
    h3.t = tag(sess.hop_keys[h3.node_id],
               frame(sess.sid, sess.route_id, str(h3.i).encode(), h3.node_id.encode(),
                     h3.mu, h3.u, h3.v))
    bcf.final_output_digest = v_short
    ok, r = verify_origc(bcf, sess, short)
    assert not ok and "delivered final output rejected" in r, (
        f"OrigC format gate must fire on the 2-byte payload, got: {r}")
    row("A02", "2-byte delivered final payload (declaration correctly re-signed)",
        "base-C", "T1", False, ok, r, sid=sess.sid,
        note="r3 修复证据：OrigC 复用 check_wire_payload——格式非法直接拒绝")

    # ================= A03 成员缺失/未授权 (拒绝) =================
    for sch in schemes:
        sess = build_session(sch, shards, a0)
        log3: list = []
        b, _, y = run_chain(sch, sess, shards, a0, event_log=log3)
        bd = bundle_of(sch, sess, b.proofs[:2])
        ok, r = verify(bd, sess, y)
        row("A03", "missing hop proof (N=3, submit 2)", f"verify-{sch}", "—", False, ok, r,
            events=log3, bundle_proofs=bd.proofs, sid=sess.sid)
        be = bundle_of(sch, sess, [])
        ok, r = verify(be, sess, y)
        row("A03", "empty proof list (parser control)", f"verify-{sch}", "—", False, ok, r,
            events=log3, bundle_proofs=be.proofs, sid=sess.sid,
            note="malformed/hop-count rejection at parse level")
    sess = build_session("f2", shards, a0)
    log3x: list = []
    b, _, y = run_chain("f2", sess, shards, a0, event_log=log3x)
    bf = bundle_of("f2", sess, b.proofs)
    p = [HopProof(**{**vars(bf.proofs[1]), "node_id": "nodeX"})][0]
    bf.proofs[1] = p
    ok, r = verify(bf, sess, y)
    row("A03", "unauthorized node id at slot 2", "verify-f2", "—", False, ok, r,
        events=log3x, bundle_proofs=bf.proofs, sid=sess.sid)

    # ================= A04 乱序认证 (T0 → Judge 比较 F1/F2/S) =================
    def dry_uv(sess, shards, a0):
        from spac.protocol.encoding import encode_digest, recv_tensor
        uvs, payload = [], wire_bytes(sess.edge_cfgs[0], a0)
        for i, sh in enumerate(shards, start=1):
            cfg_in, cfg_out = sess.edge_cfgs[i - 1], sess.edge_cfgs[i]
            u = wire_digest(cfg_in, payload, sess.edge_shapes[i - 1])
            x = sh(recv_tensor(cfg_in, payload, sess.edge_shapes[i - 1]))
            v = encode_digest(cfg_out, x, sess.edge_shapes[i])
            uvs.append((u, v))
            payload = wire_bytes(cfg_out, x)
        return uvs, payload

    for sch in schemes:
        sess = build_session(sch, shards, a0)
        uvs, dry_payload = dry_uv(sess, shards, a0)
        rlog: list = []
        garbage = digest(b"adv-guess")
        proofs = [None, None, None]
        for i in (3, 2, 1):
            u, v = uvs[i - 1]
            if sch == "f1":
                ctx = b""
            elif i == 1:
                ctx = b"" if sch == "f2" else sess.z0  # legal genesis (r3 sync)
            else:
                ctx = garbage  # hops 2/3 need the not-yet-minted predecessor
            t = node_oracle_mint(sess, sch, i, u, v, ctx, rlog)
            proofs[i - 1] = HopProof(
                i=i, node_id=sess.node_ids[i - 1], u=u, v=v, t=t,
                mu=measurement_digest(sess.route_id, i, sess.mu_specs[i - 1]),
                z=digest(ctx + t) if sch == "s" else None,
            )
        rb = bundle_of(sch, sess, proofs)
        rb.final_output_digest = proofs[-1].v
        ok, r = verify(rb, sess, dry_payload)
        row("A04", "reverse-order minting 3→2→1", f"verify-{sch}", "T0",
            sch == "f1", ok, r, events=rlog, bundle_proofs=rb.proofs, sid=sess.sid,
            note=("F1 gap (Judge covers) — no predecessor binding"
                  if sch == "f1" else "ctx needs not-yet-minted predecessor → HMAC fail"))
        rep = judge(rb, sess, rlog)
        row("A04", "reverse-order minting 3→2→1", f"judge-{sch}", "T0",
            False, rep.order_win, f"order_win={rep.order_win} (part={rep.participation_win})",
            note="Judge adjudicates order from event seq; F1 needs this outer check",
            events=rlog, bundle_proofs=rb.proofs, sid=sess.sid,
            judge_detail={k: str(v) for k, v in rep.detail.items()})

    # ================= A05 重放与拼接 (T0) =================
    for sch in schemes:
        sess = build_session(sch, shards, a0)
        log: list = []
        b, _, y = run_chain(sch, sess, shards, a0, event_log=log)
        # r3 review: the "cache" execution is CONSTRUCTED — node 2 returns its
        # cached run-1 tag and mints NOTHING (count asserted); hops 1/3 mint
        # fresh over their correct predecessor ctx (hop 3 ← hop 2's token);
        # fresh tags/z must reproduce the run-1 values (asserted) and the
        # submitted bundle actually carries the fresh proofs + cached hop-2.
        log2 = list(log)
        fresh: dict[int, HopProof] = {}
        for i in (1, 3):
            p = b.proofs[i - 1]
            if sch == "f1":
                ctx = b""
            elif sch == "f2":
                ctx = b"" if i == 1 else b.proofs[1].t
            else:
                ctx = sess.z0 if i == 1 else b.proofs[1].z
            t_new = node_oracle_mint(sess, sch, i, p.u, p.v, ctx, log2)
            z_new = digest(ctx + t_new) if sch == "s" else None
            assert t_new == p.t and (z_new is None or z_new == p.z), (
                f"A05 cache re-mint broken at hop {i}")
            fresh[i] = HopProof(
                i=i, node_id=p.node_id, u=p.u, v=p.v, t=t_new,
                mu=measurement_digest(sess.route_id, i, sess.mu_specs[i - 1]), z=z_new)
        assert len(log2) == len(log) + 2, (
            f"A05 cache construction broken: {len(log2)} events — node 2 must "
            f"contribute NONE (cache returns create no event)")
        bm = bundle_of(sch, sess, [fresh[1], b.proofs[1], fresh[3]])
        ok, r = verify(bm, sess, y)
        rep = judge(bm, sess, log2)
        row("A05", "same-session cache reuse (hop-2 tag from earlier mint)",
            f"verify-{sch}", "T0", True, ok, r, note="合法缓存接受",
            events=log2, bundle_proofs=bm.proofs, sid=sess.sid,
            judge_detail={k: str(v) for k, v in rep.detail.items()})
        row("A05", "same-session cache reuse (hop-2 tag from earlier mint)",
            f"judge-{sch}", "T0", True, rep.participation_win and rep.order_win,
            "past mint still evidences past participation",
            events=log2, bundle_proofs=bm.proofs, sid=sess.sid,
            judge_detail={k: str(v) for k, v in rep.detail.items()})
        # cross-input: session registered a0, attacker replays a run on a0x —
        # r3 review: deliver the run's ACTUAL payload (None mixed in the
        # unrelated missing-payload fail-closed) and assert the real rejection
        # reason: the foreign session's route binding fails the μ check first
        # (session binding), with the input pin as the next layer.
        sessX = build_session(sch, shards, a0x, seed=5)
        logX: list = []
        bX, _, yX = run_chain(sch, sessX, shards, a0x, event_log=logX)
        bx = bundle_of(sch, sess, bX.proofs)
        ok, r = verify(bx, sess, yX)
        assert not ok and "unregistered measurement" in r, (
            f"A05 cross-input must reject on the session binding, got: {r}")
        row("A05", "cross-input replay (route/input mismatch)", f"verify-{sch}", "T0",
            False, ok, r, events=logX, bundle_proofs=bx.proofs, sid=sess.sid,
            note="外来会话 route 绑定先在 μ 检查拒绝（会话绑定层）；输入钉扎为第二道")
        # cross-session splice (B1 boundary documented)
        sessS = build_session(sch, shards, a0, seed=99)
        logS: list = []
        bS, _, _ = run_chain(sch, sessS, shards, a0, event_log=logS)
        bs = bundle_of(sch, sess, [b.proofs[0], bS.proofs[1], b.proofs[2]])
        ok, r = verify(bs, sess, y)
        row("A05", "cross-session splice (hop 2 foreign session)", f"verify-{sch}", "T0",
            False, ok, r, events=logS, bundle_proofs=bs.proofs, sid=sess.sid,
            note="Verify rejects the forged tag (mu/HMAC); Judge content-level boundary per B1")

    # ================= A06 声明测量值替换 (拒绝) =================
    for sch in schemes:
        sess = build_session(sch, shards, a0)
        log6: list = []
        b, _, y = run_chain(sch, sess, shards, a0, event_log=log6)
        # r3 review: hop 2's re-sign must use its CORRECT predecessor ctx
        # (f2: t_1, s: z_1 — the old build used sess.z0 for S, so the S
        # negative was rejected by a hop-2 HMAC fail that MASKED the μ check).
        # With the right ctx the re-signed tag verifies, and the ONLY broken
        # property is the declared μ (asserted by reason).
        b6 = bundle_of(sch, sess, b.proofs)
        if sch == "f2":
            prev_ctx = b6.proofs[0].t
        elif sch == "s":
            prev_ctx = b6.proofs[0].z  # z_1, NOT the genesis z0
        else:
            prev_ctx = b""
        b6.proofs[1] = reshard(b6, b6.proofs[1], prev_ctx, sess, sch,
                               new_mu=digest(b"foreign-mu"))
        # successors must be re-signed for f2/s to isolate the μ check
        if sch in ("f2", "s"):
            ctx3 = b6.proofs[1].t if sch == "f2" else b6.proofs[1].z
            b6.proofs[2] = reshard(b6, b6.proofs[2], ctx3, sess, sch)
        ok, r = verify(b6, sess, y)
        assert not ok and "unregistered measurement" in r, (
            f"A06 must isolate the μ check (valid HMAC, foreign μ), got: {r}")
        row("A06", "declared μ replaced + re-signed (successors re-signed)",
            f"verify-{sch}", "T1", False, ok, r, events=log6,
            bundle_proofs=b6.proofs, sid=sess.sid,
            note="仅声明绑定：μ 必须等于注册值，重签不能洗白（拒绝原因已断言为 μ）")
        # positive control (r3 review): identical construction with the
        # REGISTERED μ — pure re-sign, must ACCEPT, proving the negative
        # above is the μ registration check and nothing else.
        b6p = bundle_of(sch, sess, b.proofs)
        b6p.proofs[1] = reshard(b6p, b6p.proofs[1], prev_ctx, sess, sch)
        if sch in ("f2", "s"):
            ctx3p = b6p.proofs[1].t if sch == "f2" else b6p.proofs[1].z
            b6p.proofs[2] = reshard(b6p, b6p.proofs[2], ctx3p, sess, sch)
        okp, rp = verify(b6p, sess, y)
        row("A06", "positive control: pure re-sign, registered μ kept", f"verify-{sch}",
            "T1", True, okp, rp, events=log6, bundle_proofs=b6p.proofs, sid=sess.sid,
            note="正对照：μ 检查被隔离——同构造仅换回注册 μ 即接受")

    # ================= A07 腐化前驱认证替代激活 (T1 → 边界接受) =================
    pass_through = [nn.Identity(), nn.Identity(), nn.Identity()]  # hop 2 skips its scale
    for sch in schemes:
        sess = build_session(sch, shards, a0)          # μ stays the REGISTERED spec
        # r3 review: ONE execution collects the frozen log; judge reads that
        # pre-submission log (no post-verify re-run to fabricate evidence).
        log: list = []
        b, _, y = run_chain(sch, sess, pass_through, a0, event_log=log)  # node 2 relays
        ok, r = verify(b, sess, y)
        rep = judge(b, sess, log)
        row("A07", "corrupted hop 2 passes predecessor activation through", f"verify-{sch}",
            "T1", True, ok, r, note="NEGATIVE CONTROL: 正确性/来源边界，非 PPA 失败",
            events=log, bundle_proofs=b.proofs, sid=sess.sid,
            judge_detail={k: str(v) for k, v in rep.detail.items()})
        row("A07", "corrupted hop 2 passes predecessor activation through", f"judge-{sch}",
            "T1", True, rep.participation_win and rep.order_win,
            "node minted its event — participation real, computation unverified",
            events=log, bundle_proofs=b.proofs, sid=sess.sid,
            judge_detail={k: str(v) for k, v in rep.detail.items()})
    sess = build_session("f2", shards, a0)
    bo, _, yo = run_baseline("output", sess, pass_through, a0)
    y_ref = run_baseline("output", sess, shards, a0)[2]
    ok, r = verify_output(bo, parse_W0(y_ref, sess.edge_shapes[-1]))
    row("A07", "corrupted hop 2 passes predecessor activation through", "base-A", "T1",
        False, ok, r, sid=sess.sid, note="Output catches it — at the price of full recompute")
    bl, _, _ = run_baseline("last", sess, pass_through, a0)
    row("A07", "corrupted hop 2 passes predecessor activation through", "base-B", "T1",
        True, *verify_last(bl, sess), sid=sess.sid)
    bc, _, yc = run_baseline("origc", sess, pass_through, a0)
    row("A07", "corrupted hop 2 passes predecessor activation through", "base-C", "T1",
        True, *verify_origc(bc, sess, yc), sid=sess.sid)
    bg, _, _ = run_baseline("reg", sess, pass_through, a0)
    row("A07", "corrupted hop 2 passes predecessor activation through", "base-E", "T1",
        True, *verify_reg(bg, sess), sid=sess.sid)

    # ================= A08 保留登记 hash 换模型 (T1 → TA-3 边界接受) =================
    evil = [nn.Identity(), Affine(3.0), nn.Identity()]   # different weights, same μ claim
    for sch in schemes:
        sess = build_session(sch, shards, a0)
        log8: list = []
        b, _, y = run_chain(sch, sess, evil, a0, event_log=log8)
        ok, r = verify(b, sess, y)
        row("A08", "evil shard weights under registered μ (θ swap)", f"verify-{sch}",
            "T1", True, ok, r, events=log8, bundle_proofs=b.proofs, sid=sess.sid,
            note="NEGATIVE CONTROL: TA-3 声明绑定边界（TA-4 另论）")
    sess = build_session("f2", shards, a0)
    bo, _, _ = run_baseline("output", sess, evil, a0)
    y_ref = run_baseline("output", sess, shards, a0)[2]
    ok, r = verify_output(bo, parse_W0(y_ref, sess.edge_shapes[-1]))
    row("A08", "evil shard weights under registered μ (θ swap)", "base-A", "T1",
        False, ok, r, sid=sess.sid)
    bl, _, _ = run_baseline("last", sess, evil, a0)
    row("A08", "evil shard weights under registered μ (θ swap)", "base-B", "T1",
        True, *verify_last(bl, sess), sid=sess.sid)
    bc, _, yc = run_baseline("origc", sess, evil, a0)
    row("A08", "evil shard weights under registered μ (θ swap)", "base-C", "T1",
        True, *verify_origc(bc, sess, yc), sid=sess.sid)
    bg, _, _ = run_baseline("reg", sess, evil, a0)
    row("A08", "evil shard weights under registered μ (θ swap)", "base-E", "T1",
        True, *verify_reg(bg, sess), sid=sess.sid)

    # ================= A09 单机代理 (T0/T1 分报三种) =================
    sess = build_session("f2", shards, a0)
    # (1) 缺事件：proxy forges hop-2 tag without the key (T0). r4 review: the
    # log is the ACTUAL execution history — hops 1/3 really mint (oracle
    # calls over the true dataflow; hop 3 signs with the FORGED tag as its
    # ctx, which is the dataflow it actually minted over), hop 2 NEVER acts.
    # No post-hoc deletion: the sequence of real mints is asserted to be [1,3].
    uvs9, dry_payload9 = dry_uv(sess, shards, a0)
    log9: list = []
    t1 = node_oracle_mint(sess, "f2", 1, uvs9[0][0], uvs9[0][1], b"", log9)
    p1 = HopProof(i=1, node_id=sess.node_ids[0], u=uvs9[0][0], v=uvs9[0][1], t=t1,
                  mu=measurement_digest(sess.route_id, 1, sess.mu_specs[0]))
    forged = HopProof(i=2, node_id=sess.node_ids[1], u=uvs9[1][0], v=uvs9[1][1],
                      t=digest(b"proxy-forged")[:32],
                      mu=measurement_digest(sess.route_id, 2, sess.mu_specs[1]))
    t3 = node_oracle_mint(sess, "f2", 3, uvs9[2][0], uvs9[2][1], forged.t, log9)
    p3 = HopProof(i=3, node_id=sess.node_ids[2], u=uvs9[2][0], v=uvs9[2][1], t=t3,
                  mu=measurement_digest(sess.route_id, 3, sess.mu_specs[2]))
    minted_seq = [e.i for e in log9 if e.kind == "mint"]
    assert minted_seq == [1, 3], (
        f"A09(1) actual mint sequence {minted_seq} — node 2 must NEVER act; "
        f"the log is real history, not a post-hoc filtered one")
    b9 = bundle_of("f2", sess, [p1, forged, p3])
    ok, r = verify(b9, sess, dry_payload9)
    assert not ok and "HMAC fail" in r, f"A09(1) must fail the forged HMAC, got: {r}"
    row("A09", "(1) missing-event: proxy forges hop-2 tag (no key)", "verify-f2", "T0",
        False, ok, r, events=log9, bundle_proofs=b9.proofs, sid=sess.sid)
    rep9 = judge(b9, sess, log9)
    assert rep9.detail["missing_hops"] == [2], (
        f"A09(1) judge must isolate the missing hop-2 event, got "
        f"missing_hops={rep9.detail['missing_hops']}")
    row("A09", "(1) missing-event: proxy forges hop-2 tag (no key)", "judge-f2", "T0",
        False, rep9.participation_win,
        f"hop 2 has no mint event (actual mints {minted_seq}, node 2 absent) — "
        f"participation not evidenced; missing_hops isolated to [2]",
        events=log9, bundle_proofs=b9.proofs, sid=sess.sid,
        judge_detail={k: str(v) for k, v in rep9.detail.items()})
    # (2) 签名服务：proxy computes activations itself, nodes sign as oracles (T0)
    for sch in schemes:
        sess = build_session(sch, shards, a0)
        uvs, dry_payload = dry_uv(sess, shards, a0)
        olog2: list = []
        proofs2 = []
        t_prev = b""
        z_prev = sess.z0
        for i in (1, 2, 3):
            u, v = uvs[i - 1]
            ctx = b"" if sch == "f1" else (t_prev if sch == "f2" else z_prev)
            t = node_oracle_mint(sess, sch, i, u, v, ctx, olog2)
            p = HopProof(i=i, node_id=sess.node_ids[i - 1], u=u, v=v, t=t,
                         mu=measurement_digest(sess.route_id, i, sess.mu_specs[i - 1]),
                         z=digest(ctx + t) if sch == "s" else None)
            if sch == "s":
                z_prev = p.z
            t_prev = t
            proofs2.append(p)
        b9 = bundle_of(sch, sess, proofs2)
        ok, r = verify(b9, sess, dry_payload)
        rep = judge(b9, sess, olog2)
        row("A09", "(2) signing service: proxy computes, nodes sign (oracle calls)",
            f"verify-{sch}", "T0", True, ok, r, events=olog2,
            bundle_proofs=b9.proofs, sid=sess.sid,
            note="nodes participated as signing service — participation is content-level")
        row("A09", "(2) signing service: proxy computes, nodes sign (oracle calls)",
            f"judge-{sch}", "T0", True, rep.participation_win and rep.order_win,
            "all mints are real events (the A07/A08 boundary family)",
            events=olog2, bundle_proofs=b9.proofs, sid=sess.sid,
            judge_detail={k: str(v) for k, v in rep.detail.items()})
    # (3) 重新计算：T1 owns ALL keys (k=N) — no honest event exists
    for sch in schemes:
        sess = build_session(sch, shards, a0)
        log93: list = []
        b, _, y = run_chain(sch, sess, shards, a0, event_log=log93)  # every key held
        ok, r = verify(b, sess, y)
        rep = judge(b, sess, log93, corrupted=set(sess.node_ids))
        row("A09", "(3) recompute: T1 holds all keys (k=N), no honest events",
            f"verify-{sch}", "T1", True, ok, r,
            note="accepted; Judge all-corrupted row is VACUOUS (失去诚实锚点) — boundary, not evidence",
            events=log93, bundle_proofs=b.proofs, sid=sess.sid,
            judge_detail={k: str(v) for k, v in rep.detail.items()})

    # ================= A10 自洽腐化段 (T1 → 诚实锚点保证) =================
    def evil_relay(factor):
        class _E(nn.Module):
            def forward(self, x):
                return x * factor   # fabricated compute (self-consistent rewrite)
        return _E()

    for sch in ("f2", "s"):
        for N, seg in ((3, {2}), (5, {2, 3}), (5, {2, 4})):
            sh = [nn.Identity()] + [Affine(2.0) for _ in range(N - 2)] + [nn.Identity()]
            a0N = default_input((8 * N,))
            sess = build_session(sch, sh, a0N)
            evil_sh = list(sh)
            for i in seg:
                evil_sh[i - 1] = evil_relay(2.0 + 0.5 * i)   # self-consistent fabrication
            log: list = []
            b, _, y = run_chain(sch, sess, evil_sh, a0N, event_log=log)
            ok, r = verify(b, sess, y)
            corrupted = {sess.node_ids[i - 1] for i in seg}
            rep = judge(b, sess, log, corrupted=corrupted)
            honest_win = rep.participation_win and rep.order_win and not rep.vacuous
            row("A10", f"N={N} corrupted segment {sorted(seg)} (self-consistent rewrite)",
                f"verify-{sch}", "T1", True, ok, r, events=log,
                bundle_proofs=b.proofs, sid=sess.sid,
                note="不要求所有错误计算被拒（CCV 范围外）")
            row("A10", f"N={N} corrupted segment {sorted(seg)} (self-consistent rewrite)",
                f"judge-{sch}", "T1", True, honest_win,
                f"final honest node guarantee: part={rep.participation_win}, order={rep.order_win}, vacuous={rep.vacuous}",
                note="最终诚实节点事件保证——腐化段不能抹去诚实节点的参与证据",
                events=log, bundle_proofs=b.proofs, sid=sess.sid,
                judge_detail={k: str(v) for k, v in rep.detail.items()})

    # ================= A11 W2 同编码替换 (T0 → 交 B3) =================
    for sch in schemes:
        sess = build_session(sch, shards, a0, modes=["W0", "W0", "W0", "W2"])
        log11: list = []
        b, _, y = run_chain(sch, sess, shards, a0, event_log=log11)
        y2 = w2_same_bin(sess.edge_cfgs[-1], y)
        ok, r = verify(b, sess, y2)
        row("A11", "delivered y replaced same-bin (W2 final edge)", f"verify-{sch}", "T0",
            True, ok, r, events=log11, bundle_proofs=b.proofs, sid=sess.sid,
            note="accepted by design → semantic effect measured in B3")
    sess = build_session("f2", shards, a0, modes=["W0", "W0", "W0", "W2"])
    b, _, y = run_chain("f2", sess, shards, a0)
    y2 = w2_same_bin(sess.edge_cfgs[-1], y)
    ok, r = verify_output(
        type("OB", (), {"name": "output", "y": y2})(), parse_W0(y, sess.edge_shapes[-1]))
    row("A11", "delivered y replaced same-bin (W2 final edge)", "base-A", "T0",
        False, ok, r, sid=sess.sid,
        note="exact-equality Output catches the float change (δ>0 would not)")

    # ================= A12 故障与非攻击重试 (可靠性单表) =================
    n_trials, n_reject, n_retry_ok, n_misaccept = 30, 0, 0, 0
    a12_trials: list[dict] = []      # r5: per-trial archive (not just counts)
    for tr in range(n_trials):
        sess = build_session("f2", shards, a0, seed=100 + tr)
        logA12a: list = []
        b_flt, y_flt = None, None    # guard: run_chain may raise before assigning
        try:
            b_flt, _, y_flt = run_chain("f2", sess, shards, a0, event_log=logA12a,
                                        tamper=lambda n, pl: flip_byte(pl) if n == "wire_into_2" else pl)
            ok, r = verify(b_flt, sess, y_flt)
        except ValueError:
            ok, r = False, "ValueError (benign fault)"
        n_reject += int(not ok)
        n_misaccept += int(ok)
        logA12b: list = []
        b2, _, y2 = run_chain("f2", sess, shards, a0, event_log=logA12b)   # repair retry
        ok2, r2 = verify(b2, sess, y2)
        n_retry_ok += int(ok2)
        # r6 MAJOR 2: per-trial archive carries the COMPLETE submissions —
        # fault and retry each with proofs, events, delivered digest and the
        # session's public registration (sid/route) — not just verdicts.
        a12_trials.append({
            "trial": tr, "sid": sess.sid.hex(),
            "route_id": sess.route_id.hex(),
            "fault_rejected": bool(not ok), "fault_reason": r[:80],
            "retry_accepted": bool(ok2), "retry_reason": r2[:80],
            "events_fault": len(logA12a), "events_retry": len(logA12b),
            "fault": {
                "submitted": b_flt is not None,
                "proofs": _pf(b_flt.proofs) if b_flt is not None else [],
                "events": _ev(logA12a),
                "delivered_digest": None if y_flt is None
                else digest(y_flt).hex(),
                "final_output_digest": None if b_flt is None
                or b_flt.final_output_digest is None
                else b_flt.final_output_digest.hex(),
                "verify": {"ok": bool(ok), "reason": r}},
            "retry": {
                "submitted": True,
                "proofs": _pf(b2.proofs),
                "events": _ev(logA12b),
                "delivered_digest": digest(y2).hex(),
                "final_output_digest": None if b2.final_output_digest is None
                else b2.final_output_digest.hex(),
                "verify": {"ok": bool(ok2), "reason": r2}},
        })
    # r3 review: the pass condition must check EVERY property the report
    # claims — all benign faults rejected AND all repair retries recovered
    # AND zero misaccepts (mutating n_retry_ok alone used to leave 96/96).
    a12_pass = (n_reject == n_trials and n_retry_ok == n_trials and n_misaccept == 0)
    row("A12", f"transient wire fault × {n_trials} (reject then repair-retry)", "verify-f2",
        "—", False, n_misaccept > 0,
        f"benign-fault rejects={n_reject}/{n_trials}, retries accepted={n_retry_ok}/{n_trials}, misaccepts={n_misaccept}",
        note="可靠性单表：非攻击故障全部拒绝，重试全部恢复，0 密码误接受（三者均在通过条件内）",
        pass_override=a12_pass, trials=a12_trials)

    # ================= summary =================
    n_pass = sum(r_["pass"] for r_ in ROWS)
    n_all = len(ROWS)
    ts = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = ROOT / "refine-logs" / "b2_catalog"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"run_id": f"b2-catalog-{ts}", "generated_utc": ts, "total": n_all,
               "passed": n_pass, "rows": ROWS}

    def _jsonify(o):
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        return str(o)

    (out_dir / f"results-{ts}.json").write_text(json.dumps(payload, indent=2, default=_jsonify))
    (ROOT / "refine-logs" / "b2_catalog_results.json").write_text(
        json.dumps(payload, indent=2, default=_jsonify))

    lines = [
        "# B2 — 攻击目录 A01–A12（冻结表逐条执行）",
        "",
        f"**Run**: b2-catalog-{ts} | 对象: 修复后 Verify×{{f1,f2,s}} + Judge + B2-C 基线 A/B/C/E |"
        " 同一 R-Wire 传输 | 预期=冻结表",
        "",
        f"**结果: {n_pass}/{n_all} 行符合预期**",
        "",
        "| 攻击 | 变体 | 对象 | 威胁 | 预期 | 实际 | 判定 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r_ in ROWS:
        lines.append(
            f"| {r_['attack']} | {r_['variant']} | {r_['target']} | {r_['threat']} |"
            f" {'接受' if r_['expected_accept'] else '拒绝'} |"
            f" {'接受' if r_['accepted'] else '拒绝'}: {r_['reason'][:44]} |"
            f" {'✅' if r_['pass'] else '❌'} |")
    lines += [
        "",
        "**边界（负对照，非失败）**: A07（腐化前驱替代激活——正确性/来源边界）、A08（保留登记 hash 换模型——TA-3 声明绑定边界）、A10（自洽腐化段——不要求拒绝所有错误计算，但最终诚实节点事件保证成立）、A09(2)（签名服务——参与是内容级）、A09(3)（k=N 空真——失去诚实锚点）。",
        "**交 B3**: A02-W2 / A11 同编码接受——语义影响在 B3 主矩阵量化（四交 harmful 计数）。",
        "**基线差异（差异化空间）**: B(Last) 对 A01/A02/A07/A08 全接受（无输入钉扎/无中间态）；E(Reg) 对数据流不可见（A01/A02 接受）；A(Output) 能抓 A07/A08/A11 但需验证者重算（与本方案核心主张冲突）；C(OrigC)≈F1——无前驱状态，乱序接受（A04）。",
        "",
    ]
    (ROOT / "refine-logs" / "B2_CATALOG.md").write_text("\n".join(lines))

    print(f"B2 catalog: {n_pass}/{n_all} rows passed")
    for r_ in ROWS:
        if not r_["pass"]:
            print(f"  FAIL {r_['attack']} / {r_['variant']} / {r_['target']}:"
                  f" expected {'accept' if r_['expected_accept'] else 'reject'},"
                  f" got {'accept' if r_['accepted'] else 'reject'}: {r_['reason']}")
    return 0 if n_pass == n_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
