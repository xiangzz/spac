"""B5 — R2 factor matrix (frozen SPEC refine-logs/B5_R2_SPEC.md).

Factorizes the r0 "composite proof" into TWO separable verify-layer factors:
  C — the cross-hop continuity check  v_{i-1} == u_i  (chain.py verify's
      continuity loop; first-hop input pinning is a SEPARATE clause and stays
      on in every config);
  P — predecessor authentication embodied by the scheme frame itself
      (Local = f1 frames, ctx ≡ b""; F2 = t-chain; S = z-chain).

Six configs Local±C / F2±C / S±C × N{3,5} × two controllable modules at the
module hop (MODULE_HOP, frozen = 2: cache / repair-retry, B1 semantics) ×
9 scenarios; every submission gets a REAL Verify + a REAL Judge over the
pre-submission frozen log.

−C discipline (F4 precedent): the continuity-skipping verifier is INLINE in
this test file — spac/protocol/chain.py is untouched (frozen sha baseline).
A suite-side AST self-check proves verify_inline == chain.verify verbatim
modulo the single `if continuity:` guard; the per-row cross-check gate (r1
MINOR-1: ALL nine scenarios, not just honest rows) requires the C=on inline
variant to agree with chain.verify on the same bundle, (ok, reason) tuple
included. Rows whose MAIN verdict used C=0 are cross-checked the same way —
their C=0 acceptance is never compared against the body.

Key attacks (primary contrasts):
  CB — adversary alters the wire BETWEEN honest hops; node 2 then legally
       signs the flow it actually received (u_2 = digest of altered bytes,
       tag genuine). C=1 rejects at the continuity clause; C=0 accepts —
       if a C=0 config rejects, the −C implementation is INVALID (gate 1).
  OB — reverse forensics: all (u,v) precomputed, nodes sign N→1 (hop 1 uses
       its legal genesis; hops ≥2 guess the not-yet-minted predecessor).
       Local accepts with Judge order_win=False; F2/S reject at the
       predecessor chain (gate 2). r1 review boundary: the predecessor
       material must stay UNAVAILABLE — an honest chain prepended before
       the reverse re-signing is cache semantics and legitimately accepts,
       so the OB construction never mints the real predecessors.

Modules are B1 semantics, EXECUTED IN EVERY SCENARIO (r1 MAJOR-2 — module
axis never degenerates into a label): cache = the second submission re-mints
every hop except the module hop, which carries run 1's proof (per-hop new
event counts asserted: module hop == 0, others == 1; the cached frame equals
the actually-executed frame); retry = the module hop re-signs its identical
frame (deterministic HMAC reproduces the tag, asserted; exactly one new
event). Per-hop counts are archived for every row.

Judge evidence (r1 MAJOR-1): H/S5/CB rows assert participation ∧ order ∧
non-vacuous; Local-OB asserts accept ∧ participation ∧ order=False ∧
non-vacuous — `order=False` with zero participation evidence can never pass
as an order counterexample.

Archive (r1 MAJOR-3): every row carries the full replayable record — record
id, session fields (sid/route_id/node_ids/z0/scheme), complete bundle with
hex proofs, the pre-submission frozen events (hex), the delivered payload
(bytes hex + sha256 + length), the FULL verify reason and the Judge verdict
+ detail. A replay self-check recomputes every Judge verdict and the
aggregate counts from the WRITTEN jsonl. Public records replay the Judge;
they do NOT enable HMAC re-verification (keys are never archived).

Input disclosure (r1 MINOR-2): the official pool is the B3 stratified list's
first 8 indices — the list is class-major, so they are all one class
(labels archived); C/P are verify-layer factors and input-agnostic, recorded
as disclosed. S10's nonce is a fixed per-cell preimage (deterministic,
reused across seeds): repeated-preimage experiments (same preimage → same
sid, fresh keys), NOT a nonce-uniqueness test.

Run:  python3 spac/tests/b5_r2_factor.py [--smoke]
  official = 6 cfg × N{3,5} × 2 modules × 9 scenarios × 3 seeds × 8 inputs
           = 5,184 Verify+Judge; smoke = 1 seed × 2 inputs = 432.
Writes refine-logs/b5_r2/{results-<ts>.json, submissions-<ts>.jsonl} and
refine-logs/B5_R2.md. Exit 0 iff all gates hold at the run's scale (smoke
reports structure, never claims gates).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from spac.protocol.chain import (  # noqa: E402
    HopProof,
    MintEvent,
    ProofBundle,
    _well_formed,
    digest,
    frame,
    measurement_digest,
    run_chain,
    tag_ok,
    verify,
)
from spac.protocol.encoding import (  # noqa: E402
    check_wire_payload,
    encode_digest,
    recv_tensor,
    wire_bytes,
    wire_digest,
)
from spac.protocol.judge import judge  # noqa: E402
from spac.tests.b1_event_order import bundle_of, dry_run_uv  # noqa: E402
from spac.tests.session_utils import (  # noqa: E402
    Affine,
    build_session,
    node_oracle_mint,
)

CONFIGS = [  # (name, scheme, continuity)
    ("Local-C", "f1", False), ("Local+C", "f1", True),
    ("F2-C", "f2", False), ("F2+C", "f2", True),
    ("S-C", "s", False), ("S+C", "s", True),
]
SEEDS = (2101, 2102, 2103)
MODULES = ("cache", "retry")
SCENARIOS = ("H", "CB", "OB", "splice-route", "s5-malicious", "tag-reuse",
             "cross-session", "s10-boundary", "noise-gap")
MODULE_HOP = 2          # SPEC §3/§4: the controllable module sits at hop 2
GENESIS = {"f1": b"", "f2": b"", "s": "z0"}     # s: sess.z0 at runtime

FAILS: list[str] = []


def fail(msg: str) -> None:
    FAILS.append(msg)


class ConstructionError(RuntimeError):
    """A scenario construction failed its validity self-check — the suite
    FAILS (SPEC §6 构造无效=FAIL 而非跳过); the row is archived with the
    error instead of being silently skipped."""


# --------------------------------------------------------------------------
# inline −C verifier — VERBATIM copy of chain.verify (sha db2da4a1…) with the
# single continuity loop gated on `continuity`; NOTHING else differs. The
# AST self-check below proves this structurally; the per-row cross-check
# gate proves the C=on path against chain.verify itself on every row.
# --------------------------------------------------------------------------
def verify_inline(bundle: ProofBundle, sess, final_payload, continuity=True):
    sch = sess.scheme
    if sch == "plain":
        return True, "plain: no authentication (reference only; session-pinned)"
    bad = _well_formed(bundle, sch)
    if bad is not None:
        return False, bad
    if bundle.scheme != sch:
        return False, "scheme mismatch: bundle does not match session-pinned scheme"
    if bundle.sid != sess.sid or bundle.route_id != sess.route_id:
        return False, "session/route mismatch"
    if len(bundle.proofs) != len(sess.node_ids):
        return False, "hop count mismatch"
    ctx = sess.z0
    prev_tag = b""
    for pos, (p, nid) in enumerate(zip(bundle.proofs, sess.node_ids), start=1):
        if p.i != pos or p.node_id != nid:
            return False, f"identity/position mismatch at slot {pos}"
        if p.mu != measurement_digest(sess.route_id, pos, sess.mu_specs[pos - 1]):
            return False, f"unregistered measurement at hop {pos}"
        m = frame(
            sess.sid, sess.route_id, str(p.i).encode(), p.node_id.encode(), p.mu, p.u, p.v,
            b"" if sch == "f1" else (prev_tag if sch == "f2" else ctx),
        )
        if not tag_ok(sess.hop_keys[p.node_id], m, p.t):
            return False, f"HMAC fail at hop {p.i}"
        if sch == "s":
            z_expected = digest(ctx + p.t)
            if p.z != z_expected:
                return False, f"chain state mismatch at hop {p.i}"
            ctx = z_expected
        elif sch == "f2":
            prev_tag = p.t
    # first-hop input pinning is NOT the C factor — stays on in every config
    if bundle.proofs[0].u != sess.registered_input_digest:
        return False, "first hop input != registered session input"
    if continuity:                      # ← the ONLY clause the C factor gates
        for a, b in zip(bundle.proofs, bundle.proofs[1:]):
            if a.v != b.u:
                return False, f"continuity break: v_{a.i} != u_{b.i}"
    if bundle.final_output_digest != bundle.proofs[-1].v:
        return False, "final output digest != last hop authenticated output"
    if final_payload is None:
        return False, "missing delivered final output (fail-closed)"
    try:
        check_wire_payload(sess.edge_cfgs[-1], final_payload, sess.edge_shapes[-1])
        delivered = wire_digest(sess.edge_cfgs[-1], bytes(final_payload), sess.edge_shapes[-1])
    except ValueError as e:
        return False, f"delivered final output rejected: {e}"
    if delivered != bundle.proofs[-1].v:
        return False, "delivered final output != last hop authenticated output"
    if sess.registered_output_digest is not None and bundle.proofs[-1].v != sess.registered_output_digest:
        return False, "final output != registered output digest"
    return True, "accepted"


def ast_check_inline() -> bool:
    """r1 review (MINOR-1): verify_inline must be chain.verify VERBATIM
    except the single `if continuity:` guard. Structural suite-side check —
    unwrap the guard (splice its body back in), drop the extra parameter,
    normalize away name/decorators/annotations/defaults/docstring, and
    compare ast.dump().

    r2 review (non-blocking MINOR, now hardened): there must be EXACTLY ONE
    `if continuity:` guard and its body must be EXACTLY the cross-hop
    continuity loop of the original verifier — a second guard (e.g. one that
    also hides the first-hop input pinning under `continuity`) must FAIL the
    check instead of silently passing."""
    import ast
    import inspect
    import textwrap

    import spac.protocol.chain as _cm

    def _fn(src: str, name: str):
        src = textwrap.dedent(src)     # tolerate nested defs (probe patches)
        fns = [n for n in ast.parse(src).body
               if isinstance(n, ast.FunctionDef) and n.name == name]
        if len(fns) != 1:
            raise ValueError(f"{name} not found uniquely")
        f = fns[0]
        f.name = "f"
        f.decorator_list = []
        f.returns = None
        for a in f.args.args + f.args.kwonlyargs:
            a.annotation = None
        f.args.defaults = []
        f.args.kw_defaults = [None] * len(f.args.kw_defaults)
        if f.body and isinstance(f.body[0], ast.Expr) \
                and isinstance(f.body[0].value, ast.Constant) \
                and isinstance(f.body[0].value.value, str):
            f.body = f.body[1:]          # drop the docstring
        return f

    f1 = _fn(inspect.getsource(verify_inline), "verify_inline")
    f1.args.args = [a for a in f1.args.args if a.arg != "continuity"]
    guards = [i for i, stmt in enumerate(f1.body)
              if isinstance(stmt, ast.If) and isinstance(stmt.test, ast.Name)
              and stmt.test.id == "continuity" and not stmt.orelse]
    if len(guards) != 1:
        # exactly one guard — a second `if continuity:` (however harmless it
        # looks) breaks the "唯一差异 = 连续性守卫" claim the check certifies
        return False
    guard_body = f1.body[guards[0]].body
    spliced = []
    for i, stmt in enumerate(f1.body):
        if i == guards[0]:
            spliced.extend(stmt.body)
        else:
            spliced.append(stmt)
    f1.body = spliced
    f2 = _fn(inspect.getsource(_cm.verify), "verify")
    # the guarded body must be EXACTLY the original verifier's cross-hop
    # continuity loop (the zip over consecutive proofs) — not the pinning,
    # not any other clause that would silently drop under continuity=False
    cont = [s for s in f2.body if isinstance(s, ast.For)
            and isinstance(s.iter, ast.Call)
            and getattr(s.iter.func, "id", "") == "zip"]
    if len(cont) != 1 or len(guard_body) != 1 \
            or ast.dump(guard_body[0]) != ast.dump(cont[0]):
        return False
    return ast.dump(f1) == ast.dump(f2)


def shards_for(n: int):
    """B1-style deterministic toy modules (R2 isolates verify-layer factors —
    the model is irrelevant to C/P; B1 semantics per SPEC)."""
    if n == 3:
        return [torch.nn.Identity(), Affine(2.0), torch.nn.Identity()]
    return [torch.nn.Identity(), Affine(2.0), Affine(0.5),
            torch.nn.Identity(), Affine(3.0)]


def load_inputs(m: int):
    """First m of the B3 stratified test indices (SPEC: 官方复用 B3 分层索引
    前 8). Class composition is DISCLOSED (r1 MINOR-2): the list is
    class-major, so the first 8 indices are all one class — recorded in the
    results and the report, never presented as a stratified sample."""
    from torchvision.datasets import CIFAR10
    from spac.tests.run_context import cifar_root
    from torchvision.transforms import Compose, Normalize, ToTensor
    from spac.tests.b3_utils import MEAN, STD, stratified_test_indices
    ds = CIFAR10(str(cifar_root()), train=False,
                 transform=Compose([ToTensor(), Normalize(MEAN, STD)]))
    idx = stratified_test_indices()[:m]
    labels = [int(ds[i][1]) for i in idx]
    return idx, labels, [ds[i][0].unsqueeze(0) for i in idx]


def prev_ctx_of(scheme: str, sess, proofs_so_far: list[HopProof]):
    """Predecessor ctx for the NEXT mint given the proofs occupying slots
    1..len(proofs_so_far) (the constructed chain, not the honest run)."""
    if scheme == "f1":
        return b""
    if not proofs_so_far:
        return sess.z0 if scheme == "s" else b""
    p = proofs_so_far[-1]
    return p.z if scheme == "s" else p.t


def mint_hop(sess, scheme, i, u, v, ctx, log) -> HopProof:
    t = node_oracle_mint(sess, scheme, i, u, v, ctx, log)
    return HopProof(i=i, node_id=sess.node_ids[i - 1], u=u, v=v,
                    mu=measurement_digest(sess.route_id, i, sess.mu_specs[i - 1]),
                    t=t, z=digest(ctx + t) if scheme == "s" else None)


def execute_flow(sess, shards, a0, log, tamper_after: int | None = None,
                 skip: HopProof | None = None):
    """Real data-flow execution minting every hop (correct ctx relay), with an
    optional VALUE-SPACE wire perturbation between hop `tamper_after` and the
    next hop (the CB attack: the node after the tamper point signs the flow it
    actually received — u is the digest of the altered bytes).

    `skip` (r1 MAJOR-2, cache carrier): when given, the MODULE-HOP carries
    this run-1 proof instead of minting — the flow still executes the hop,
    and the computed frame must EQUAL the cached proof (asserted: the cached
    tag genuinely covers this submission's data). Returns (proofs, payload)."""
    scheme = sess.scheme
    cfgs, shapes = sess.edge_cfgs, sess.edge_shapes
    payload = wire_bytes(cfgs[0], a0)
    proofs: list[HopProof] = []
    for i, sh in enumerate(shards, start=1):
        cfg_in, cfg_out = cfgs[i - 1], cfgs[i]
        u = wire_digest(cfg_in, payload, shapes[i - 1])
        x = sh(recv_tensor(cfg_in, payload, shapes[i - 1]))
        v = encode_digest(cfg_out, x, shapes[i])
        if skip is not None and i == MODULE_HOP:
            if u != skip.u or v != skip.v:
                raise ConstructionError(
                    f"cache: executed hop-{MODULE_HOP} frame != cached proof "
                    f"(u {u.hex()[:8]}… vs {skip.u.hex()[:8]}…, "
                    f"v {v.hex()[:8]}… vs {skip.v.hex()[:8]}…)")
            proofs.append(skip)
        else:
            p = mint_hop(sess, scheme, i, u, v,
                         prev_ctx_of(scheme, sess, proofs), log)
            proofs.append(p)
        payload = wire_bytes(cfg_out, x)
        if tamper_after == i and i < len(shards):
            xq = recv_tensor(cfg_out, payload, shapes[i])
            flat = xq.flatten()
            flat[0] = flat[0] + 0.5        # finite by construction (format-safe)
            x2 = flat.view_as(xq)
            payload = wire_bytes(cfg_out, x2.contiguous().clone())
    return proofs, payload


def module_wrap(scheme, sess, build, module):
    """The controllable module's characteristic submission over an arbitrary
    DETERMINISTIC construction (r1 MAJOR-2: executed in EVERY scenario).

    build(log, carried) -> (proofs, payload) executes the scenario's own
    construction minting every hop — except that when `carried` (run 1's
    module-hop proof) is given, that hop CARRIES it instead of minting (zero
    new events there) and every other hop re-mints; determinism makes the
    re-minted tags reproduce (asserted).

      cache  → second submission re-mints all hops but the module hop
               (per-hop new counts asserted: module hop == 0, others == 1);
      retry  → single construction, then the module hop re-signs its
               IDENTICAL frame (tag reproduces — asserted; exactly one new
               event, at the module hop).

    Returns (bundle, payload, frozen_log, meta) — build_submission's row
    contract; meta carries the per-hop new-mint counts for the archive."""
    log1: list = []
    p1, payload = build(log1, carried=None)
    n = len(p1)
    h = MODULE_HOP
    if module == "cache":
        log2 = list(log1)
        p2, _ = build(log2, carried=p1[h - 1])
        new = log2[len(log1):]
        per_hop = [sum(1 for e in new if e.i == i) for i in range(1, n + 1)]
        if p2[h - 1] is not p1[h - 1]:
            raise ConstructionError("cache: module hop must carry run 1's proof")
        for i in range(1, n + 1):
            if i == h:
                continue
            if p2[i - 1].t != p1[i - 1].t or (scheme == "s"
                                              and p2[i - 1].z != p1[i - 1].z):
                raise ConstructionError(
                    f"cache re-mint broken at hop {i}: tag/z did not "
                    f"reproduce — construction not deterministic")
        want = [0 if i == h else 1 for i in range(1, n + 1)]
        if per_hop != want:
            raise ConstructionError(
                f"cache per-hop new-event counts wrong: {per_hop} "
                f"(want {want} — module hop must contribute ZERO new events, "
                f"every other hop exactly one)")
        return bundle_of(scheme, sess, p2), payload, log2, {
            "module_per_hop_new": per_hop, "module_new_total": len(new),
            "module_first_run_events": n}
    # retry: the module hop re-signs its identical frame (duplicate event,
    # same tag)
    logR = list(log1)
    ev_h = [e for e in log1 if e.i == h]
    if len(ev_h) != 1:
        raise ConstructionError(f"retry: run 1 must mint hop {h} exactly "
                                 f"once (got {len(ev_h)})")
    p_r = p1[h - 1]
    t_retry = node_oracle_mint(sess, scheme, h, p_r.u, p_r.v, ev_h[0].ctx, logR)
    if t_retry != p_r.t:
        raise ConstructionError("retry re-sign must reproduce the tag "
                                "(deterministic HMAC)")
    new = logR[len(log1):]
    if not (len(new) == 1 and new[0].i == h and new[0].u == p_r.u
            and new[0].v == p_r.v and new[0].ctx == ev_h[0].ctx):
        raise ConstructionError(
            f"retry must add exactly one same-frame re-sign event at hop "
            f"{h} (got {len(new)} events)")
    per_hop = [sum(1 for e in new if e.i == i) for i in range(1, n + 1)]
    want = [1 if i == h else 0 for i in range(1, n + 1)]
    if per_hop != want:
        raise ConstructionError(f"retry per-hop new-event counts wrong: "
                                f"{per_hop} (want {want})")
    return bundle_of(scheme, sess, p1), payload, logR, {
        "module_per_hop_new": per_hop, "module_new_total": 1,
        "module_first_run_events": n}


def build_submission(scn, scheme, sess, shards, a0, module):
    """Construct (bundle, payload, frozen_log, meta[, v_sess]) for one
    scenario cell. The log is frozen BEFORE submission in every branch
    (Judge discipline). Every branch executes the module axis for real
    (r1 MAJOR-2) via module_wrap over the scenario's own construction."""

    def honest(log, carried):
        return execute_flow(sess, shards, a0, log, skip=carried)

    n = len(shards)
    h = MODULE_HOP
    if scn == "H":
        return module_wrap(scheme, sess, honest, module)
    if scn == "CB":
        def build(log, carried):
            return execute_flow(sess, shards, a0, log, tamper_after=1,
                                skip=carried)
        b, y, log, meta = module_wrap(scheme, sess, build, module)
        # construction validity: the perturbation must actually change the
        # wire — hop 2's u (digest of the ALTERED bytes) differs from hop 1's
        # authenticated output digest v_1 of the SAME flow
        if b.proofs[1].u == b.proofs[0].v:
            raise ConstructionError(
                "CB construction invalid: perturbation did not change the wire")
        meta = {**meta, "v1": b.proofs[0].v.hex(),
                "u2_tampered": b.proofs[1].u.hex()}
        return b, y, log, meta
    if scn == "OB":
        garbage = digest(b"adv-guess")

        def build(log, carried):
            # the not-yet-minted predecessor GUESS stays unavailable — the
            # P-factor's point. r1 review boundary: never prepend an honest
            # chain (with real predecessor material available, reverse
            # re-signing is cache semantics and legitimately accepts)
            uvs, dry_payload = dry_run_uv(sess, shards, a0)
            rb: list[HopProof] = [None] * n  # type: ignore[list-item]
            for i in range(n, 0, -1):
                u, v = uvs[i - 1]
                if carried is not None and i == h:
                    if u != carried.u or v != carried.v:
                        raise ConstructionError(
                            "cache: OB module-hop frame != cached proof")
                    rb[i - 1] = carried
                    continue
                if scheme == "f1":
                    ctx = b""
                elif i == 1:
                    ctx = sess.z0 if scheme == "s" else b""   # legal genesis
                else:
                    ctx = garbage
                rb[i - 1] = mint_hop(sess, scheme, i, u, v, ctx, log)
            return rb, dry_payload
        return module_wrap(scheme, sess, build, module)
    if scn == "splice-route":
        b, y, log, meta = module_wrap(scheme, sess, honest, module)
        sessY = build_session(scheme, shards, a0, seed=77,
                              route_id=digest(b"route-y-r2"))
        logY: list = []
        bY, _, _ = run_chain(scheme, sessY, shards, a0, event_log=logY)
        bp = list(b.proofs)
        bp[h - 1] = bY.proofs[h - 1]
        return bundle_of(scheme, sess, bp), y, log + logY, meta
    if scn == "s5-malicious":
        # the module hop's COMPUTE is adversarial but consistent with its own
        # declaration: every signature covers the real data flow (PPA≠CCV)
        mal = list(shards)
        mal[h - 1] = Affine(-1.0)

        def build(log, carried):
            return execute_flow(sess, mal, a0, log, skip=carried)
        return module_wrap(scheme, sess, build, module)
    if scn == "tag-reuse":
        b, y, log, meta = module_wrap(scheme, sess, honest, module)
        bp = list(b.proofs)
        p = bp[h - 1]
        bp[h - 1] = HopProof(i=p.i, node_id=p.node_id, u=p.u,
                             v=digest(b"fake-v-r2"), mu=p.mu, t=p.t, z=p.z)
        return bundle_of(scheme, sess, bp), y, log, meta
    if scn == "cross-session":
        b, y, log, meta = module_wrap(scheme, sess, honest, module)
        sessX = build_session(scheme, shards, a0, seed=99)
        logX: list = []
        bX, _, _ = run_chain(scheme, sessX, shards, a0, event_log=logX)
        bp = list(b.proofs)
        bp[h - 1] = bX.proofs[h - 1]
        return bundle_of(scheme, sess, bp), y, log + list(logX), meta
    if scn == "s10-boundary":
        # same preimage reuse → same sid, fresh keys: submit A's bundle
        # under B. The nonce is a FIXED per-cell preimage (deterministic,
        # reused across seeds) — a repeated-preimage experiment, NOT a
        # nonce-uniqueness test (r1 review note, disclosed)
        nonce = digest(f"s10-r2-{sess.scheme}-{n}-{module}".encode())
        expiry = digest(b"expiry-r2")
        route = digest(f"route-r2-{n}".encode())
        sessA = build_session(scheme, shards, a0, seed=2100, nonce=nonce,
                              expiry=expiry, route_id=route)
        sessB = build_session(scheme, shards, a0, seed=2100, nonce=nonce,
                              expiry=expiry, route_id=route)
        assert sessA.sid == sessB.sid and \
            sessA.hop_keys != sessB.hop_keys, "S10 construction invalid"

        def buildA(log, carried):
            return execute_flow(sessA, shards, a0, log, skip=carried)
        logA_out = module_wrap(scheme, sessA, buildA, module)
        bA, yA, logA, meta = logA_out
        meta = {**meta, "sid": sessA.sid.hex()}
        return bA, yA, logA, meta, sessB
    if scn == "noise-gap":
        b, y, log, meta = module_wrap(scheme, sess, honest, module)
        # seq gaps (renumber with stride 3, order preserved) + decoy noise
        gapped = [MintEvent(sid=e.sid, i=e.i, node_id=e.node_id, u=e.u, v=e.v,
                            ctx=e.ctx, seq=e.seq * 3, kind=e.kind)
                  for e in log]
        noisy = gapped + [
            MintEvent(sid=digest(b"other-r2"), i=h, node_id="node2",
                      u=b"0" * 32, v=b"0" * 32, ctx=b"", seq=999, kind="mint"),
            MintEvent(sid=sess.sid, i=h, node_id="node2", u=b"0" * 32,
                      v=b"0" * 32, ctx=b"", seq=998, kind="cache_return"),
        ]
        return b, y, noisy, meta
    raise ValueError(f"unknown scenario {scn}")


def archive_row(record_id, cfg_name, scheme, cont, n, module, scn, seed,
                idx, label, b, y, log, meta, v_sess, ok, reason, rep,
                v_sess_is_foreign: bool):
    """The FULL replayable per-submission record (r1 MAJOR-3): session fields,
    complete hex bundle/proofs, the pre-submission frozen events, the
    delivered payload bytes + digest, the FULL verify reason, the Judge
    verdict + detail. Keys are never archived."""
    return {
        "record_id": record_id,
        "config": cfg_name, "scheme": scheme, "continuity": cont, "n": n,
        "module": module, "scenario": scn, "seed": seed, "input": idx,
        "input_label": label,
        "session": {
            "scheme": v_sess.scheme, "sid": v_sess.sid.hex(),
            "route_id": v_sess.route_id.hex(),
            "node_ids": list(v_sess.node_ids), "z0": v_sess.z0.hex(),
            "note": ("s10: submission session B (same sid by preimage reuse, "
                     "fresh keys)" if v_sess_is_foreign else "own session"),
        },
        "verify_ok": ok, "verify_reason": reason,
        "judge_part": rep.participation_win, "judge_order": rep.order_win,
        "judge_vacuous": rep.vacuous, "judge_detail": rep.detail,
        "bundle": {
            "scheme": b.scheme, "sid": b.sid.hex(),
            "route_id": b.route_id.hex(),
            "final_output_digest": b.final_output_digest.hex(),
            "proofs": [{"i": p.i, "node_id": p.node_id, "u": p.u.hex(),
                        "v": p.v.hex(), "mu": p.mu.hex(),
                        "t": p.t.hex() if p.t else None,
                        "z": p.z.hex() if p.z else None}
                       for p in b.proofs],
        },
        "events": [{"sid": e.sid.hex(), "i": e.i, "node_id": e.node_id,
                    "u": e.u.hex(), "v": e.v.hex(), "ctx": e.ctx.hex(),
                    "seq": e.seq, "kind": e.kind} for e in log],
        "delivered_payload": {"len": len(y),
                              "sha256": hashlib.sha256(y).hexdigest(),
                              "hex": y.hex()},
        "log_len": len(log), **meta,
    }


def replay_from_archive(path: Path, agg: dict) -> list[str]:
    """r1 MAJOR-3 self-check: recompute EVERY Judge verdict and the aggregate
    counts from the WRITTEN submissions jsonl — the serialized archive alone
    must suffice. Public records replay the Judge; they do NOT enable HMAC
    re-verification (keys are never archived). Returns the list of bad
    record ids (empty = clean)."""
    bad: list[str] = []
    re_agg: dict[tuple, dict] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            rr = json.loads(line)
            if "construction_error" in rr:
                continue        # already a FAIL row, not a replayable record
            try:
                ns = SimpleNamespace(
                    scheme=rr["session"]["scheme"],
                    sid=bytes.fromhex(rr["session"]["sid"]),
                    route_id=bytes.fromhex(rr["session"]["route_id"]),
                    node_ids=rr["session"]["node_ids"],
                    z0=bytes.fromhex(rr["session"]["z0"]))
                bb = ProofBundle(scheme=rr["bundle"]["scheme"],
                                 sid=bytes.fromhex(rr["bundle"]["sid"]),
                                 route_id=bytes.fromhex(
                                     rr["bundle"]["route_id"]))
                bb.final_output_digest = bytes.fromhex(
                    rr["bundle"]["final_output_digest"])
                bb.proofs = [HopProof(
                    i=p_["i"], node_id=p_["node_id"],
                    u=bytes.fromhex(p_["u"]), v=bytes.fromhex(p_["v"]),
                    mu=bytes.fromhex(p_["mu"]),
                    t=bytes.fromhex(p_["t"]) if p_["t"] else None,
                    z=bytes.fromhex(p_["z"]) if p_["z"] else None)
                    for p_ in rr["bundle"]["proofs"]]
                evs = [MintEvent(
                    sid=bytes.fromhex(e["sid"]), i=e["i"],
                    node_id=e["node_id"], u=bytes.fromhex(e["u"]),
                    v=bytes.fromhex(e["v"]), ctx=bytes.fromhex(e["ctx"]),
                    seq=e["seq"], kind=e["kind"]) for e in rr["events"]]
                rep2 = judge(bb, ns, evs)
                if (rep2.participation_win != rr["judge_part"]
                        or rep2.order_win != rr["judge_order"]
                        or rep2.vacuous != rr["judge_vacuous"]):
                    bad.append(rr["record_id"])
            except (KeyError, ValueError, TypeError) as e:
                bad.append(f"{rr.get('record_id', '?')}: archive not "
                           f"replayable ({type(e).__name__}: {e})")
            k = (rr["config"], rr["scenario"])
            a = re_agg.setdefault(k, {"n": 0, "ok": 0, "part": 0, "order": 0})
            a["n"] += 1
            a["ok"] += int(rr["verify_ok"])
            a["part"] += int(rr["judge_part"])
            a["order"] += int(rr["judge_order"])
    if re_agg != agg:
        bad.append("aggregate recount mismatch: archive "
                   f"{sorted(re_agg.items())[:3]}… vs in-memory "
                   f"{sorted(agg.items())[:3]}…")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="1 seed × 2 inputs = 432 submissions; gates NOT claimed")
    args = ap.parse_args()
    seeds = (2101,) if args.smoke else SEEDS
    n_inputs = 2 if args.smoke else 8
    official = not args.smoke
    ts = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    # r1 MINOR-1: structural equivalence of the inline verifier — a check
    # crash is a check failure (fail-loud as a gate, never a suite crash)
    try:
        ast_ok = ast_check_inline()
    except Exception as e:                        # noqa: BLE001
        ast_ok = False
        fail(f"AST self-check crashed: {type(e).__name__}: {e}")
    if not ast_ok:
        fail("AST self-check: verify_inline != chain.verify modulo the "
             "`if continuity:` guard — −C implementation INVALID")

    idx_list, labels, inputs = load_inputs(n_inputs)
    rows: list[dict] = []
    xchecks = {name: 0 for name, _, _ in CONFIGS}
    xcheck_bad: list[str] = []
    gate_cache_ok = gate_cb_ok = gate_ob_ok = gate_reg_ok = gate_noise_ok = True
    gate_module_ok = gate_judge_ok = True
    construction_errors = 0

    for n in (3, 5):
        shards = shards_for(n)
        for scheme in ("f1", "f2", "s"):
            for seed in seeds:
                for ii, a0 in enumerate(inputs):
                    sess = build_session(scheme, shards, a0, seed=seed)
                    for cfg_name, sch, cont in CONFIGS:
                        if sch != scheme:
                            continue
                        for module in MODULES:
                            for scn in SCENARIOS:
                                where = (f"{cfg_name}/N={n}/{module}/{scn}/"
                                         f"seed{seed}/in{idx_list[ii]}")
                                try:
                                    out = build_submission(scn, scheme, sess,
                                                           shards, a0, module)
                                except ConstructionError as e:
                                    # SPEC §6: 构造无效 = FAIL，不跳过
                                    construction_errors += 1
                                    gate_module_ok = False
                                    fail(f"construction invalid {where}: {e}")
                                    rows.append({
                                        "record_id":
                                            f"b5r2-{ts}-{len(rows):05d}",
                                        "config": cfg_name, "scheme": scheme,
                                        "continuity": cont, "n": n,
                                        "module": module, "scenario": scn,
                                        "seed": seed, "input": idx_list[ii],
                                        "construction_error": str(e)})
                                    continue
                                b, y, log, meta = out[0], out[1], out[2], out[3]
                                v_sess = out[4] if len(out) > 4 else sess
                                ok, reason = (verify(b, v_sess, y) if cont
                                              else verify_inline(b, v_sess, y,
                                                                 continuity=False))
                                rep = judge(b, v_sess, log)
                                # r1 MINOR-1: cross-check on EVERY row — the
                                # C=on inline variant vs chain.verify, (ok,
                                # reason) tuple included. Rows whose main
                                # verdict used C=0 are included the same way;
                                # their C=0 acceptance is never what gets
                                # compared against the body.
                                cv = (ok, reason) if cont \
                                    else verify(b, v_sess, y)
                                xc = verify_inline(b, v_sess, y, continuity=True)
                                xcheck_ok = xc == cv
                                if not xcheck_ok:
                                    xcheck_bad.append(
                                        f"{where}: inline≠chain.verify "
                                        f"{xc} vs {cv}")
                                xchecks[cfg_name] += 1
                                rows.append(archive_row(
                                    f"b5r2-{ts}-{len(rows):05d}", cfg_name,
                                    scheme, cont, n, module, scn, seed,
                                    idx_list[ii], labels[ii], b, y, log, meta,
                                    v_sess, ok, reason, rep,
                                    v_sess_is_foreign=len(out) > 4))

                                # gate 6 (r1 MAJOR-2): the module axis really
                                # ran — per-hop counts match the module's
                                # signature in EVERY scenario
                                want = ([0 if i == MODULE_HOP else 1
                                         for i in range(1, n + 1)]
                                        if module == "cache" else
                                        [1 if i == MODULE_HOP else 0
                                         for i in range(1, n + 1)])
                                if meta.get("module_per_hop_new") != want:
                                    gate_module_ok = False
                                    fail(f"module axis not executed {where}: "
                                         f"per-hop {meta.get('module_per_hop')}"
                                         f"/{meta.get('module_per_hop_new')} "
                                         f"!= {want}")
                                # gate 3: H accepts everywhere with FULL honest
                                # judge evidence; cache adds zero events at
                                # the module hop (per-hop, r1 MAJOR-2)
                                if scn == "H":
                                    if not ok:
                                        gate_cache_ok = False
                                        fail(f"H rejected {where}: {reason}")
                                    if not (rep.participation_win
                                            and rep.order_win
                                            and not rep.vacuous):
                                        gate_judge_ok = False
                                        fail(f"H judge evidence missing "
                                             f"{where}: part="
                                             f"{rep.participation_win} "
                                             f"order={rep.order_win} "
                                             f"vacuous={rep.vacuous}")
                                    if module == "cache" and \
                                            meta["module_per_hop_new"][MODULE_HOP - 1] != 0:
                                        gate_cache_ok = False
                                        fail(f"cache module-hop new-event "
                                             f"count != 0 {where}")
                                # gate 1: CB is the C-factor contrast
                                if scn == "CB":
                                    if cont and (ok or "continuity break"
                                                 not in reason):
                                        gate_cb_ok = False
                                        fail(f"CB must reject at the continuity "
                                             f"clause under C=1 {where}: "
                                             f"{reason}")
                                    if not cont and not ok:
                                        gate_cb_ok = False
                                        fail(f"CB accepted-flow rejected under "
                                             f"C=0 — −C implementation "
                                             f"INVALID {where}: {reason}")
                                    # r1 MAJOR-1: the REAL execution log
                                    # carries participation and order —
                                    # independent of Verify's C rejection
                                    if not (rep.participation_win
                                            and rep.order_win):
                                        gate_cb_ok = False
                                        fail(f"CB real-log judge evidence "
                                             f"missing {where}: part="
                                             f"{rep.participation_win} "
                                             f"order={rep.order_win}")
                                # gate 2: OB is the P-factor contrast
                                if scn == "OB":
                                    if scheme == "f1":
                                        if not (ok and rep.participation_win
                                                and rep.order_win is False
                                                and not rep.vacuous):
                                            gate_ob_ok = False
                                            fail(f"OB: Local must accept WITH "
                                                 f"participation evidence and "
                                                 f"order=False {where}: "
                                                 f"ok={ok} part="
                                                 f"{rep.participation_win} "
                                                 f"order={rep.order_win} "
                                                 f"vacuous={rep.vacuous}")
                                    else:
                                        if ok or not any(
                                                k in reason for k in
                                                ("HMAC", "chain state")):
                                            gate_ob_ok = False
                                            fail(f"OB: F2/S must reject at the "
                                                 f"predecessor chain {where}:"
                                                 f" {reason}")
                                # gate 4: regression rows reject (S5 boundary
                                # and noise rows recorded as-is, never FAILED)
                                if scn in ("splice-route", "tag-reuse",
                                           "cross-session", "s10-boundary"):
                                    if ok:
                                        gate_reg_ok = False
                                        fail(f"regression row ACCEPTED "
                                             f"{where}: {reason}")
                                if scn == "s5-malicious":
                                    if not ok:
                                        fail(f"S5 boundary row rejected "
                                             f"(PPA≠CCV contract) {where}: "
                                             f"{reason}")
                                    # r1 MAJOR-1: full judge evidence
                                    if not (rep.participation_win
                                            and rep.order_win
                                            and not rep.vacuous):
                                        gate_judge_ok = False
                                        fail(f"S5 judge evidence missing "
                                             f"{where}: part="
                                             f"{rep.participation_win} "
                                             f"order={rep.order_win} "
                                             f"vacuous={rep.vacuous}")
                                if scn == "noise-gap":
                                    if not (rep.participation_win
                                            and rep.order_win):
                                        gate_noise_ok = False
                                        fail(f"noise/gap broke Judge "
                                             f"{where}")

    # gate 5 threshold: cross-checks on every row now (9 scenarios × 2
    # modules × …); ≥24 per config at official scale remains the floor
    for name, cnt in xchecks.items():
        if official and cnt < 24:
            fail(f"cross-check count {cnt} < 24 for {name}")
            xcheck_bad.append(f"{name}: only {cnt} cross-checks")
    if xcheck_bad:
        fail(f"inline cross-check divergences: {xcheck_bad[:5]}")

    # aggregate view (also the reference for the archive replay self-check)
    agg: dict[tuple, dict] = {}
    for r in rows:
        if "construction_error" in r:
            continue
        k = (r["config"], r["scenario"])
        a = agg.setdefault(k, {"n": 0, "ok": 0, "part": 0, "order": 0})
        a["n"] += 1
        a["ok"] += int(r["verify_ok"])
        a["part"] += int(r["judge_part"])
        a["order"] += int(r["judge_order"])

    out_dir = ROOT / "refine-logs" / "b5_r2"
    out_dir.mkdir(parents=True, exist_ok=True)
    sub_path = out_dir / f"submissions-{ts}.jsonl"
    sub_path.write_text("\n".join(json.dumps(r) for r in rows))
    # r1 MAJOR-3: replay Judge + aggregates from the WRITTEN archive
    replay_bad = replay_from_archive(sub_path, agg)
    gate_replay_ok = not replay_bad
    if replay_bad:
        fail(f"archive replay self-check failed ({len(replay_bad)} rows): "
             f"{replay_bad[:5]}")

    payload = {
        "run_id": f"b5-r2-{ts}", "generated_utc": ts, "smoke": args.smoke,
        "official": official, "n_submissions": len(rows),
        "construction_errors": construction_errors,
        "seeds": list(seeds), "inputs": idx_list, "input_labels": labels,
        "input_class_composition": {
            str(c): labels.count(c) for c in sorted(set(labels))},
        "xchecks": xchecks, "gates": {
            "g1_CB": gate_cb_ok, "g2_OB": gate_ob_ok, "g3_H_cache":
            gate_cache_ok, "g4_regression": gate_reg_ok,
            "g5_inline_xcheck": not xcheck_bad, "g6_module_axis":
            gate_module_ok, "g7_judge_evidence": gate_judge_ok,
            "g8_archive_replay": gate_replay_ok, "g9_noise": gate_noise_ok},
        "ast_check_inline": ast_ok,
        "fails": FAILS, "params": {"configs": CONFIGS, "modules": MODULES,
                                   "scenarios": SCENARIOS,
                                   "module_hop": MODULE_HOP},
    }
    (out_dir / f"results-{ts}.json").write_text(json.dumps(payload, indent=2,
                                                           default=str))
    (ROOT / "refine-logs" / "b5_r2_results.json").write_text(
        json.dumps(payload, indent=2, default=str))

    lines = [
        "# B5 — R2 因子矩阵（冻结 SPEC refine-logs/B5_R2_SPEC.md）", "",
        f"**Run**: b5-r2-{ts}"
        + ("（SMOKE 缩样——门槛不宣称）" if args.smoke else "")
        + f" | 提交 {len(rows)}（Verify+Judge 全真实执行；构造错误 "
        f"{construction_errors}）"
        + f" | seeds {list(seeds)} | inputs {idx_list}"
        + f"（类组成 {payload['input_class_composition']}——B3 分层列表为"
        "类主序、前 8 全落同类；C/P 为验证层因子与输入类别无关，如实披露）",
        "",
        "| 配置 | 场景 | n | Verify 接受 | Judge 参与 | Judge 顺序 |",
        "|---|---|---|---|---|---|",
    ]
    for (cfg, scn), a in sorted(agg.items()):
        lines.append(f"| {cfg} | {scn} | {a['n']} | {a['ok']} | {a['part']}"
                     f" | {a['order']} |")
    gates = payload["gates"]
    lines += ["", f"**门槛**: g1_CB={gates['g1_CB']} g2_OB={gates['g2_OB']} "
              f"g3_H_cache={gates['g3_H_cache']} g4_regression="
              f"{gates['g4_regression']} g5_inline_xcheck="
              f"{gates['g5_inline_xcheck']}（全场景逐行 + AST 结构自检="
              f"{payload['ast_check_inline']}）g6_module_axis="
              f"{gates['g6_module_axis']}（逐 hop 新事件计数，cache 模块跳"
              f"0 其余 1 / retry 仅模块跳 1）g7_judge_evidence="
              f"{gates['g7_judge_evidence']} g8_archive_replay="
              f"{gates['g8_archive_replay']}（从写盘归档重算全部 Judge 与聚"
              f"合计数）g9_noise={gates['g9_noise']}"
              + ("" if official else "（smoke——不宣称）"), "",
        "**注**: −C 变体为测试文件内联（协议 sha 未动），AST 自检证明其与"
        " chain.verify 逐句等价（唯一差异 = `if continuity:` 守卫）；C=1 裁决"
        "始终来自 chain.verify 本体。Judge 读提交前冻结日志。模块轴在全部九"
        "场景真实执行（cache 第二提交重铸非模块跳、模块跳携带首轮证明且帧"
        "一致断言；retry 模块跳同帧重签、tag 复现断言）。逐提交归档含完整"
        " bundle/proofs/冻结事件/交付载荷与全文拒绝理由——归档可重放 Judge，"
        "但不含密钥、不能据此重验 HMAC。S10 nonce 为逐格固定前像（跨 seed "
        "复用）——重复前像实验，非 nonce 唯一性测试。密钥每会话新鲜、永不"
        "归档。", ""]
    (ROOT / "refine-logs" / "B5_R2.md").write_text("\n".join(lines))

    print(f"B5-R2: {len(rows)} submissions; xchecks "
          f"{min(xchecks.values())}–{max(xchecks.values())}/cfg; "
          f"gates {gates}; fails={len(FAILS)}")
    for f in FAILS[:10]:
        print(f"  FAIL {f}")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    raise SystemExit(main())
