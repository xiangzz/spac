"""B5 — R3 freshness ablation (frozen SPEC refine-logs/B5_R3_SPEC.md; input =
frozen dependency graph refine-logs/B5_R3_DEPENDENCY.md §4).

Ablates the F/O-class clauses on F2 only (frozen discipline: shared F2/S
contributions are not attributed to S; the Local order-non-redundancy contrast
cites R2 official OB-Local order 0/192 instead of re-running). Five arms:

  BASE — all clauses in place (reference);
  R1   — removal ①: ν/expiry dropped from the sid CONSTRUCTION (fixture-level
         degraded rule sid_no_fresh(route, version, input_digest); keys stay
         fresh — the ablation question is what else backs the loss up);
  R2   — removal ②: Judge seq-order adjudication degenerates to
         order_win ≡ participation_win (the participation gate is a different,
         retained clause);
  R3   — removal ③: first-hop input pinning clause gated (MEASURED cell —
         pre-registered "官方运行实测，不预设结论", no gate binds the outcome);
  R4   — removal ④: pinned-output comparison gated (MEASURED cell, same rule).

Removal ⑤ (z0/genesis session-uniqueness) has NO removable content on F2 —
prev_tag's genesis IS the shared constant b"" (protocol status quo). Its
content is executed as the `xs-genesis` scenario in every arm (shared-genesis
hop-1 cross-session splice); the S-specific z0 question is out of R3 scope,
disclosed here rather than silently dropped.

Retained core (regressed in every arm): per-hop HMAC, μ registration, the
continuity ring (C — factorized in R2), frame sid/route/i/node binding, the
delivered-payload three-way closure.

Inline discipline (protocol shas untouched): verify_inline_r3 is a verbatim
copy of chain.verify modulo TWO guards (`pin_input`/`pin_output`, bodies
exactly the pinned clauses); judge_inline is a verbatim copy of judge.judge
modulo ONE guard (`order_check`, body exactly the order-determination block,
orelse exactly `order_win = participation_win`). g0 proves both structurally
(AST splice-back equality, hardened per the R2 r2-review lesson: exact guard
count + exact guard content); g6 proves them behaviorally on EVERY row
(inline-all-on == chain.verify / judge.judge, verdicts + reason/detail).

Every row gets: main Verify (arm semantics) + body Verify (chain.verify,
always) + an all-on inline cross-check Verify + main Judge (arm semantics)
+ body Judge (judge.judge, always) + cross-check Judge + an archive-replay
body Judge — 3 Verify and 4 Judge calls per row (official 2,400 rows ⇒
7,200 Verify / 9,600 Judge). Judge reads only the pre-submission frozen
log. Archive = R2 full-replay standard (complete hex proofs/events/payload,
full reasons, BOTH verdict sets, arm fields + the resolved arm switches);
a replay self-check recomputes every BODY judge verdict and the aggregates
from the WRITTEN jsonl. Keys are never archived.

Discipline fixed after the r1 review: cross-session scenarios use ONE
CONTINUOUS log (mint seq unique + strictly increasing, asserted pre-
submission); the arm switches the verifiers actually receive are checked
against the frozen FROZEN_ARM_SWITCHES contract (g8) and archived per row;
the pre-registered measured cells record results through record_measured()
so the firewall probe can inject opposite OUTCOMES without touching the
ablation execution.

Run:  python3 spac/tests/b5_r3_ablation.py [--smoke]
  official = 5 arms × 10 scenarios × N{3,5} × 3 seeds × 8 inputs = 2,400;
  smoke = 1 seed × 2 inputs = 200 (structure only, gates never claimed).
Writes refine-logs/b5_r3/{results-<ts>.json, submissions-<ts>.jsonl} and
refine-logs/B5_R3.md. Exit 0 iff all gates hold at the run's scale.
"""
from __future__ import annotations

import argparse
import dataclasses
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
from spac.protocol.judge import JudgeReport, judge  # noqa: E402
from spac.tests.b1_event_order import bundle_of, dry_run_uv  # noqa: E402
from spac.tests.session_utils import (  # noqa: E402
    Affine,
    build_session,
    node_oracle_mint,
)

SCHEME = "f2"                       # R3 discipline: F2 only
ARMS = ("BASE", "R1", "R2", "R3", "R4")
ARM_FLAGS = {                       # main-verdict inline flags per arm
    "BASE": {}, "R1": {},
    "R2": {"order_check": False},
    "R3": {"pin_input": False},
    "R4": {"pin_output": False},
}
# r1-REJECT MAJOR-3: the ablation MUST execute as defined — the switches the
# verifiers actually receive are checked against this independent frozen
# literal (g8) and archived per row. Emptying ARM_FLAGS into no-ops now fails
# the suite instead of silently degrading every arm to BASE.
FROZEN_ARM_SWITCHES = {
    "BASE": (True, True, True), "R1": (True, True, True),
    "R2": (True, True, False), "R3": (False, True, True),
    "R4": (True, False, True),
}
SCENARIOS = ("H", "CB", "OB", "cache", "xs-splice", "xs-genesis", "xs-full",
             "s10-replay", "fh-swap", "out-swap")
SEEDS = (2101, 2102, 2103)
CACHE_HOP = 2                       # B1-d cache semantics sit at hop 2
VERSION = b"spac-b2-v1"
EXPIRY = digest(b"r3-expiry-v1")


def arm_switches(arm: str) -> tuple[bool, bool, bool]:
    """Resolve the (pin_input, pin_output, order_check) triple the inline
    verifiers actually receive for this arm."""
    f = ARM_FLAGS.get(arm, {})
    return (f.get("pin_input", True), f.get("pin_output", True),
            f.get("order_check", True))


def record_measured(measured, arm, scn, ok):
    """Observation point for the pre-registered measured cells. r1-REJECT
    MAJOR-3 / P8 redesign: the firewall probe injects opposite RESULTS here —
    arm switches and the ablation execution stay exactly as frozen."""
    measured[(arm, scn)]["accept" if ok else "reject"] += 1

FAILS: list[str] = []


def fail(msg: str) -> None:
    FAILS.append(msg)


class ConstructionError(RuntimeError):
    """A scenario construction failed its validity self-check — the row is
    archived with the error and the suite FAILS (never silently skipped)."""


# --------------------------------------------------------------------------
# inline verifiers — VERBATIM copies of chain.verify (sha db2da4a1…) and
# judge.judge (sha d59688e5…) with the R3 removal guards. g0 proves the
# structural equivalence; g6 proves it behaviorally on every row.
# --------------------------------------------------------------------------
def verify_inline_r3(bundle: ProofBundle, sess, final_payload,
                     pin_input: bool = True, pin_output: bool = True):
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
    if pin_input:                    # ← R3 removal ③ (first-hop input pinning)
        if bundle.proofs[0].u != sess.registered_input_digest:
            return False, "first hop input != registered session input"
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
    if pin_output:                   # ← R3 removal ④ (pinned-output comparison)
        if sess.registered_output_digest is not None and bundle.proofs[-1].v != sess.registered_output_digest:
            return False, "final output != registered output digest"
    return True, "accepted"


def judge_inline(bundle, sess, events: list, corrupted=None,
                 order_check: bool = True) -> JudgeReport:
    corrupted = corrupted or set()
    sch = sess.scheme
    # Expected honest hops: every session position whose node is not corrupted.
    expected_hops = [pos for pos, nid in enumerate(sess.node_ids, start=1)
                     if nid not in corrupted]
    by_hop: dict[int, object] = {}
    for p in bundle.proofs:
        if p.node_id in corrupted:
            continue  # capability boundary: corrupted hops make no honest claims
        by_hop[p.i] = p  # duplicates collapse here; coverage check below fails them
    if not by_hop:
        return JudgeReport(False, False, True,
                           {"reason": "no honest hops referenced (all corrupted) — vacuous"})
    # Derive the expected ctx per LOGICAL hop from the bundle's own
    # authenticated predecessor values (round-2 fix). The walk covers the FULL
    # bundle in hop order — a CORRUPTED predecessor still contributes its tag/z
    # to the successor's ctx (that is the dataflow the successor minted over),
    # even though its own hop is excluded from honest-event matching below.
    exp_ctx: dict[int, bytes] = {}
    ctx_f2, ctx_s = b"", sess.z0
    for p in sorted(bundle.proofs, key=lambda q: q.i):
        if sch == "f1":
            e = b""
        elif sch == "f2":
            e = ctx_f2
            ctx_f2 = p.t
        else:
            e = ctx_s
            ctx_s = p.z
        if p.node_id not in corrupted:
            exp_ctx[p.i] = e
    # Full-tuple candidate events per hop, ordered by mint seq.
    candidates: dict[int, list[int]] = {}
    missing: list[int] = []
    ambiguous: list[int] = []
    for h in sorted(by_hop):
        p = by_hop[h]
        cands = sorted(
            e.seq for e in events
            if e.kind == "mint"
            and e.sid == sess.sid
            and e.i == h
            and e.node_id == p.node_id
            and e.u == p.u
            and e.v == p.v
            and e.ctx == exp_ctx[h]
        )
        if not cands:
            missing.append(h)
        else:
            candidates[h] = cands
            if len(set(cands)) > 1:
                ambiguous.append(h)
    # Full-participation coverage: every honest session hop must be referenced
    # (a dropped node is not participation) and no duplicate positions.
    uncovered = [h for h in expected_hops if h not in candidates]
    participation_win = not missing and not uncovered and sorted(candidates) == expected_hops
    # Strictly increasing hop→seq assignment (greedy earliest-feasible).
    order_win = False
    chosen: dict[int, int] = {}
    if order_check:                  # ← R3 removal ② (seq-order adjudication)
        if participation_win:
            order_win = True
            last = -1
            for h in sorted(candidates):
                pick = next((s for s in candidates[h] if s > last), None)
                if pick is None:
                    order_win = False
                    chosen = {}
                    break
                chosen[h] = pick
                last = pick
    else:
        order_win = participation_win
    return JudgeReport(
        participation_win=participation_win,
        order_win=order_win,
        vacuous=False,
        detail={
            "missing_hops": missing,
            "uncovered_hops": uncovered,
            "referenced_mint_seq": chosen,
            "order_seq": chosen,
            "ambiguous_hops": ambiguous,
            "honest_hops": sorted(by_hop),
            "expected_hops": expected_hops,
            "expected_ctx": {h: exp_ctx[h].hex()[:8] for h in sorted(exp_ctx)},
        },
    )


def _norm_fn(src: str, name: str):
    """Normalize a function for ast.dump comparison: dedent (tolerates nested
    defs from probe patches), rename, strip decorators/annotations/defaults/
    docstring."""
    import ast
    import textwrap

    src = textwrap.dedent(src)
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


def ast_check_r3() -> tuple[bool, bool]:
    """g0: structural equivalence of both inline variants (R2 r2-review
    hardening generalized — EXACT guard count, EXACT guard content, splice-back
    ast.dump equality). Returns (verify_ok, judge_ok)."""
    import ast
    import inspect

    import spac.protocol.chain as _cm
    import spac.protocol.judge as _jm

    # --- verify_inline_r3 vs chain.verify ---
    # probe-battery finding (P3): an early `return False, False` here used to
    # zero the JUDGE verdict too — the two checks are independent; a verify
    # failure must fall through, not contaminate ok_j
    ok_v = True
    try:
        fv = _norm_fn(inspect.getsource(verify_inline_r3), "verify_inline_r3")
        fv.args.args = [a for a in fv.args.args
                        if a.arg not in ("pin_input", "pin_output")]
        found = [(i, s) for i, s in enumerate(fv.body)
                 if isinstance(s, ast.If) and isinstance(s.test, ast.Name)
                 and s.test.id in ("pin_input", "pin_output")]
        names = [s.test.id for _, s in found]
        if sorted(names) != ["pin_input", "pin_output"]:
            ok_v = False              # exactly one guard per flag, nothing else
        elif any(s.orelse or len(s.body) != 1 for _, s in found):
            ok_v = False
        else:
            fo = _norm_fn(inspect.getsource(_cm.verify), "verify")

            def _find(tree, needle):
                hits = [s for s in tree.body
                        if any(isinstance(n, ast.Constant)
                               and isinstance(n.value, str) and needle in n.value
                               for n in ast.walk(s))]
                if len(hits) != 1:
                    raise ValueError(f"clause {needle!r} not found uniquely")
                return hits[0]

            # r1-REJECT MINOR-1: bind guard NAME -> clause (position-based
            # comparison let swapped guard names pass g0)
            gmap = {s.test.id: s for _, s in found}
            if ast.dump(gmap["pin_input"].body[0]) != ast.dump(
                    _find(fo, "first hop input")) \
                    or ast.dump(gmap["pin_output"].body[0]) != ast.dump(
                        _find(fo,
                              "final output != registered output digest")):
                ok_v = False
            else:
                guard_idx = {i for i, _ in found}
                spliced = []
                for i, stmt in enumerate(fv.body):
                    if i in guard_idx:
                        spliced.extend(fv.body[i].body)
                    else:
                        spliced.append(stmt)
                fv.body = spliced
                ok_v = ast.dump(fv) == ast.dump(fo)
    except Exception:                # noqa: BLE001 — check failure, not crash
        ok_v = False

    # --- judge_inline vs judge.judge ---
    try:
        fj = _norm_fn(inspect.getsource(judge_inline), "judge_inline")
        fj.args.args = [a for a in fj.args.args if a.arg != "order_check"]
        found = [i for i, s in enumerate(fj.body)
                 if isinstance(s, ast.If) and isinstance(s.test, ast.Name)
                 and s.test.id == "order_check"]
        if len(found) != 1:
            return ok_v, False
        guard = fj.body[found[0]]
        fo_j = _norm_fn(inspect.getsource(_jm.judge), "judge")
        part_if = [s for s in fo_j.body if isinstance(s, ast.If)
                   and isinstance(s.test, ast.Name)
                   and s.test.id == "participation_win"]
        want_else = ast.parse("order_win = participation_win").body[0]
        if len(part_if) != 1 or len(guard.body) != 1 \
                or ast.dump(guard.body[0]) != ast.dump(part_if[0]) \
                or len(guard.orelse) != 1 \
                or ast.dump(guard.orelse[0]) != ast.dump(want_else):
            return ok_v, False
        spliced = []
        for i, stmt in enumerate(fj.body):
            if i == found[0]:
                spliced.extend(stmt.body)
            else:
                spliced.append(stmt)
        fj.body = spliced
        ok_j = ast.dump(fj) == ast.dump(fo_j)
    except Exception:                # noqa: BLE001
        ok_j = False
    return ok_v, ok_j


# --------------------------------------------------------------------------
# fixture: sessions and the R1 degraded sid construction
# --------------------------------------------------------------------------
def sid_no_fresh(route_id: bytes, version: bytes, input_digest: bytes) -> bytes:
    """R1 removal ①: the frozen sid construction MINUS ν and expiry — the same
    canonical framing with only the two freshness fields dropped. Any two
    sessions sharing (route, version, input_digest) COLLIDE on sid by
    construction; keys are unaffected (fresh per build)."""
    return digest(frame(b"spac-sid-v1", route_id, version, input_digest))


def nonce_for(n: int, seed: int, ii: int, tag: str) -> bytes:
    return digest(f"r3-nu-{n}-{seed}-{ii}-{tag}".encode())


def route_for(n: int) -> bytes:
    return digest(f"route-r3-{n}".encode())


def build_session_r3(shards, a0, *, seed: int, degraded_sid: bool,
                     pin_output: bool = False, nonce: bytes | None = None,
                     route_id: bytes | None = None):
    """R3 session factory (scheme fixed to f2). BASE arms route the sid through
    the frozen sid_from_nonce construction (fresh ν per call). degraded_sid
    (arm R1) re-derives ONLY the sid value by sid_no_fresh over the session's
    own real fields — a construction-level degradation; the ν passed to the
    underlying build is a documented dead input under this arm (that is the
    removal), keys/μ/etc. come from the genuine build and stay fresh."""
    if not degraded_sid:
        return build_session(SCHEME, shards, a0, seed=seed,
                             pin_output=pin_output, nonce=nonce,
                             expiry=EXPIRY, route_id=route_id)
    base = build_session(SCHEME, shards, a0, seed=seed, pin_output=pin_output,
                         nonce=nonce, expiry=EXPIRY, route_id=route_id)
    return dataclasses.replace(
        base, sid=sid_no_fresh(base.route_id, VERSION,
                               base.registered_input_digest))


# --------------------------------------------------------------------------
# construction helpers (R2 paths reused; no module axis in R3 — freshness is
# orthogonal to it and R2 already covered it)
# --------------------------------------------------------------------------
def shards_for(n: int):
    if n == 3:
        return [torch.nn.Identity(), Affine(2.0), torch.nn.Identity()]
    return [torch.nn.Identity(), Affine(2.0), Affine(0.5),
            torch.nn.Identity(), Affine(3.0)]


def load_inputs(m: int):
    """First m of the B3 stratified test indices (R2 disclosure口径: the list
    is class-major so the first 8 are one class — labels archived, never
    presented as a stratified sample)."""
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
    if scheme == "f1":
        return b""
    if not proofs_so_far:
        return sess.z0 if scheme == "s" else b""
    p = proofs_so_far[-1]
    return p.z if scheme == "s" else p.t


def mint_hop(sess, i, u, v, ctx, log) -> HopProof:
    t = node_oracle_mint(sess, SCHEME, i, u, v, ctx, log)
    return HopProof(i=i, node_id=sess.node_ids[i - 1], u=u, v=v,
                    mu=measurement_digest(sess.route_id, i, sess.mu_specs[i - 1]),
                    t=t, z=None)


def execute_flow(sess, shards, a0, log, tamper_after: int | None = None,
                 skip: HopProof | None = None):
    """Real data-flow execution minting every hop (correct ctx relay), with an
    optional VALUE-SPACE wire perturbation (CB) and an optional carried proof
    at CACHE_HOP (B1-d cache: the hop executes but carries run 1's proof —
    frame equality asserted)."""
    cfgs, shapes = sess.edge_cfgs, sess.edge_shapes
    payload = wire_bytes(cfgs[0], a0)
    proofs: list[HopProof] = []
    for i, sh in enumerate(shards, start=1):
        cfg_in, cfg_out = cfgs[i - 1], cfgs[i]
        u = wire_digest(cfg_in, payload, shapes[i - 1])
        x = sh(recv_tensor(cfg_in, payload, shapes[i - 1]))
        v = encode_digest(cfg_out, x, shapes[i])
        if skip is not None and i == CACHE_HOP:
            if u != skip.u or v != skip.v:
                raise ConstructionError(
                    f"cache: executed hop-{CACHE_HOP} frame != carried proof")
            proofs.append(skip)
        else:
            proofs.append(mint_hop(sess, i, u, v,
                                   prev_ctx_of(SCHEME, sess, proofs), log))
        payload = wire_bytes(cfg_out, x)
        if tamper_after == i and i < len(shards):
            xq = recv_tensor(cfg_out, payload, shapes[i])
            flat = xq.flatten()
            flat[0] = flat[0] + 0.5        # finite by construction
            payload = wire_bytes(cfg_out,
                                 flat.view_as(xq).contiguous().clone())
    return proofs, payload


def honest_row(sess, shards, a0):
    log: list = []
    p, y = execute_flow(sess, shards, a0, log)
    return bundle_of(SCHEME, sess, p), y, log


def cache_row(sess, shards, a0, n: int):
    """B1-d honest cache: second submission re-mints every hop but the cache
    hop, which carries run 1's proof (zero new events there; deterministic
    tags reproduce — asserted)."""
    log1: list = []
    p1, _ = execute_flow(sess, shards, a0, log1)
    log2 = list(log1)
    p2, y2 = execute_flow(sess, shards, a0, log2, skip=p1[CACHE_HOP - 1])
    new = log2[len(log1):]
    per_hop = [sum(1 for e in new if e.i == i) for i in range(1, n + 1)]
    want = [0 if i == CACHE_HOP else 1 for i in range(1, n + 1)]
    if p2[CACHE_HOP - 1] is not p1[CACHE_HOP - 1]:
        raise ConstructionError("cache: hop 2 must carry run 1's proof")
    for i in range(1, n + 1):
        if i != CACHE_HOP and p2[i - 1].t != p1[i - 1].t:
            raise ConstructionError(f"cache re-mint broken at hop {i}")
    if per_hop != want:
        raise ConstructionError(f"cache per-hop new-event counts {per_hop} "
                                f"!= {want}")
    return bundle_of(SCHEME, sess, p2), y2, log2, {"cache_per_hop_new": per_hop}


def build_row(scn: str, arm: str, sess, shards, a0, a0_prime, seed, n, ii):
    """Construct (bundle, payload, frozen_log, meta[, verify_sess]) for one
    cell. The log is frozen BEFORE submission in every branch."""
    degraded = arm == "R1"
    n_tag = (n, seed, ii)

    def pair(nonce_tag: str):
        s = build_session_r3(shards, a0, seed=seed, degraded_sid=degraded,
                             nonce=nonce_for(n_tag[0], n_tag[1], n_tag[2],
                                             nonce_tag),
                             route_id=route_for(n))
        if s.hop_keys == sess.hop_keys:
            raise ConstructionError("pair session keys must differ")
        return s

    if scn == "H":
        b, y, log = honest_row(sess, shards, a0)
        return b, y, log, {}
    if scn == "CB":
        log: list = []
        p, y = execute_flow(sess, shards, a0, log, tamper_after=1)
        b = bundle_of(SCHEME, sess, p)
        if b.proofs[1].u == b.proofs[0].v:
            raise ConstructionError("CB construction invalid: perturbation "
                                    "did not change the wire")
        return b, y, log, {"u2_tampered": b.proofs[1].u.hex()}
    if scn == "OB":
        # reverse forensics: predecessor material stays UNAVAILABLE (R2 r1
        # boundary — an honest chain prepended would be cache semantics)
        garbage = digest(b"adv-guess")
        uvs, dry_payload = dry_run_uv(sess, shards, a0)
        log: list = []
        rb: list = [None] * n          # type: ignore[list-item]
        for i in range(n, 0, -1):
            u, v = uvs[i - 1]
            ctx = b"" if i == 1 else garbage   # f2 hop-1 legal genesis b""
            rb[i - 1] = mint_hop(sess, i, u, v, ctx, log)
        return bundle_of(SCHEME, sess, rb), dry_payload, log, {}
    if scn == "cache":
        return cache_row(sess, shards, a0, n)
    if scn == "xs-splice":
        b, y, log = honest_row(sess, shards, a0)
        sX = pair("pair")
        if (sX.sid == sess.sid) != degraded:
            raise ConstructionError(
                f"xs-splice sid equality must follow the arm (R1 collide / "
                f"BASE differ); got equal={sX.sid == sess.sid}")
        # r1-REJECT MAJOR-1: ONE CONTINUOUS log — the pair session executes
        # after the main chain and its events must carry the real chronology
        # (a restarted logX fabricated [0,1,2,0,1,2] order evidence)
        logX = list(log)
        bX, _, _ = run_chain(SCHEME, sX, shards, a0, event_log=logX)
        bp = list(b.proofs)
        bp[CACHE_HOP - 1] = bX.proofs[CACHE_HOP - 1]
        return (bundle_of(SCHEME, sess, bp), y, logX,
                {"sid_equal": sX.sid == sess.sid,
                 "u_hop2_equal": bX.proofs[CACHE_HOP - 1].u
                 == b.proofs[CACHE_HOP - 1].u})
    if scn == "xs-genesis":
        # removal ⑤ content on F2: the genesis (b"") is SHARED by protocol —
        # splice the genesis-anchored hop 1 across sessions. Under R1 the
        # hop-1 frame bytes are IDENTICAL (same sid, same u/v/mu/ctx) and the
        # rejection isolates the hop-key layer.
        b, y, log = honest_row(sess, shards, a0)
        sX = pair("pair")
        if (sX.sid == sess.sid) != degraded:
            raise ConstructionError("xs-genesis sid equality must follow the "
                                    "arm")
        # r1-REJECT MAJOR-1: continuous log here too (same rationale as
        # xs-splice — the pair session's mint events follow the main chain)
        logX = list(log)
        bX, _, _ = run_chain(SCHEME, sX, shards, a0, event_log=logX)
        p0 = b.proofs[0]
        fr_main = frame(sess.sid, sess.route_id, b"1", p0.node_id.encode(),
                        p0.mu, p0.u, p0.v, b"")
        p0x = bX.proofs[0]
        fr_x = frame(sX.sid, sX.route_id, b"1", p0x.node_id.encode(),
                     p0x.mu, p0x.u, p0x.v, b"")
        if (fr_main == fr_x) != degraded:
            raise ConstructionError(
                "xs-genesis hop-1 frame equality must follow the arm (all "
                "ingredients but sid are shared; equality ⟺ sid collision)")
        bp = list(b.proofs)
        bp[0] = bX.proofs[0]
        return (bundle_of(SCHEME, sess, bp), y, logX,
                {"sid_equal": sX.sid == sess.sid,
                 "hop1_frame_equal": fr_main == fr_x})
    if scn == "xs-full":
        # whole-bundle replay under a DIFFERENT-ν sibling: BASE hits the sid
        # comparison; R1 passes it (degraded collision) and hits hop-1 HMAC —
        # the pre-registered "key-freshness backup" contrast.
        b, y, log = honest_row(sess, shards, a0)
        sB = pair("pair")
        if (sB.sid == sess.sid) != degraded:
            raise ConstructionError("xs-full sid equality must follow the arm")
        return b, y, log, {"sid_equal": sB.sid == sess.sid,
                           "mechanism": "degraded-rule" if degraded
                           else "distinct-nu"}, sB
    if scn == "s10-replay":
        # SAME ν (repeated preimage) → same sid in every arm (R2-s10
        # semantics); fresh keys. The wall is hop-1 HMAC everywhere.
        b, y, log = honest_row(sess, shards, a0)
        sB = build_session_r3(shards, a0, seed=seed, degraded_sid=degraded,
                              nonce=nonce_for(n, seed, ii, "main"),
                              route_id=route_for(n))
        if sB.sid != sess.sid:
            raise ConstructionError("s10 pair must collide on sid (repeated "
                                    "preimage / degraded rule)")
        if sB.hop_keys == sess.hop_keys:
            raise ConstructionError("s10 pair keys must differ")
        return b, y, log, {"sid_equal": True,
                           "mechanism": "degraded-rule" if degraded
                           else "same-preimage"}, sB
    if scn == "fh-swap":
        # honest chain over x' ≠ registered x (B0 first-hop family: the
        # submitter feeds a swapped input at hop 1; every signature genuine)
        log: list = []
        p, y = execute_flow(sess, shards, a0_prime, log)
        b = bundle_of(SCHEME, sess, p)
        if b.proofs[0].u == sess.registered_input_digest:
            raise ConstructionError("fh-swap construction invalid: swapped "
                                    "input did not change the first-hop "
                                    "digest")
        return b, y, log, {"u1_swapped": b.proofs[0].u.hex(),
                           "registered_input": sess.registered_input_digest
                           .hex()}
    if scn == "out-swap":
        # pinned-output session + Affine(−1) module-hop variant chain (R2 s5
        # semantics: genuine signatures, different final output)
        pinned = build_session_r3(shards, a0, seed=seed,
                                  degraded_sid=degraded, pin_output=True,
                                  nonce=nonce_for(n, seed, ii, "pinned"),
                                  route_id=route_for(n))
        mal = list(shards)
        mal[CACHE_HOP - 1] = Affine(-1.0)
        log: list = []
        p, y = execute_flow(pinned, mal, a0, log)
        b = bundle_of(SCHEME, pinned, p)
        if b.proofs[-1].v == pinned.registered_output_digest:
            raise ConstructionError("out-swap construction invalid: variant "
                                    "chain did not change the final output")
        return (b, y, log,
                {"vn_variant": b.proofs[-1].v.hex(),
                 "registered_output": pinned.registered_output_digest.hex()},
                pinned)
    raise ValueError(f"unknown scenario {scn}")


# --------------------------------------------------------------------------
# archive + replay (R2 r1 MAJOR-3 standard; body verdicts are the replay
# reference, arm verdicts are ablation measurements archived as data)
# --------------------------------------------------------------------------
def archive_row(record_id, arm, scn, n, seed, idx, label, b, y, log, meta,
                vs, vs_foreign, vm, vm_reason, vb, vb_reason, jm, jb):
    return {
        "record_id": record_id, "arm": arm, "scenario": scn, "n": n,
        "seed": seed, "input": idx, "input_label": label,
        "session": {
            "scheme": vs.scheme, "sid": vs.sid.hex(),
            "route_id": vs.route_id.hex(), "node_ids": list(vs.node_ids),
            "z0": vs.z0.hex(),
            "note": ("foreign verifying session (xs/s10: submission minted "
                     "elsewhere)" if vs_foreign else "own session"),
        },
        "verify_main": {"ok": vm, "reason": vm_reason},
        "verify_body": {"ok": vb, "reason": vb_reason},
        "judge_main": {"part": jm.participation_win, "order": jm.order_win,
                       "vacuous": jm.vacuous, "detail": jm.detail},
        "judge_body": {"part": jb.participation_win, "order": jb.order_win,
                       "vacuous": jb.vacuous, "detail": jb.detail},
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
                    "seq": e.seq, "kind": e.kind}
                   for e in log],
        "delivered_payload": {"len": len(y),
                              "sha256": hashlib.sha256(y).hexdigest(),
                              "hex": y.hex()},
        "log_len": len(log), **meta,
    }


def replay_from_archive(path: Path, agg: dict) -> list[str]:
    """Recompute every BODY judge verdict and the aggregates from the WRITTEN
    jsonl (keys never archived — the Judge is replayable, HMAC is not)."""
    bad: list[str] = []
    re_agg: dict[tuple, dict] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            rr = json.loads(line)
            if "construction_error" in rr:
                continue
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
                jb2 = judge(bb, ns, evs)
                if (jb2.participation_win != rr["judge_body"]["part"]
                        or jb2.order_win != rr["judge_body"]["order"]
                        or jb2.vacuous != rr["judge_body"]["vacuous"]):
                    bad.append(rr["record_id"])
            except (KeyError, ValueError, TypeError) as e:
                bad.append(f"{rr.get('record_id', '?')}: archive not "
                           f"replayable ({type(e).__name__}: {e})")
            k = (rr["arm"], rr["scenario"])
            a = re_agg.setdefault(k, {"n": 0, "ok_main": 0, "ok_body": 0,
                                      "part": 0, "order_body": 0,
                                      "order_main": 0})
            a["n"] += 1
            a["ok_main"] += int(rr["verify_main"]["ok"])
            a["ok_body"] += int(rr["verify_body"]["ok"])
            a["part"] += int(rr["judge_body"]["part"])
            a["order_body"] += int(rr["judge_body"]["order"])
            a["order_main"] += int(rr["judge_main"]["order"])
    if re_agg != agg:
        bad.append("aggregate recount mismatch: archive "
                   f"{sorted(re_agg.items())[:3]}… vs in-memory "
                   f"{sorted(agg.items())[:3]}…")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="1 seed × 2 inputs = 200 submissions; gates NOT claimed")
    args = ap.parse_args()
    seeds = (2101,) if args.smoke else SEEDS
    n_inputs = 2 if args.smoke else 8
    official = not args.smoke
    ts = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    # g0 — structural self-checks (crash = gate FAIL, never a suite crash)
    try:
        ast_v, ast_j = ast_check_r3()
    except Exception as e:                        # noqa: BLE001
        ast_v = ast_j = False
        fail(f"AST self-check crashed: {type(e).__name__}: {e}")
    if not ast_v:
        fail("AST self-check: verify_inline_r3 != chain.verify modulo the "
             "pin_input/pin_output guards — removal implementation INVALID")
    if not ast_j:
        fail("AST self-check: judge_inline != judge.judge modulo the "
             "order_check guard — removal implementation INVALID")

    idx_list, labels, inputs = load_inputs(n_inputs)
    rows: list[dict] = []
    xchecks = {a: 0 for a in ARMS}
    xcheck_bad: list[str] = []
    gate_g1 = gate_g2 = gate_g3 = gate_g4 = gate_g5 = True
    gate_g8 = True                     # r1-REJECT MAJOR-3: arm contract
    order_violation_rows: list[str] = []      # AUTHENTICATED part∧¬order (g4)
    unauth_order_ce: list[tuple] = []  # unauthenticated counterexamples (DATA)
    construction_errors = 0
    measured = {("R3", "fh-swap"): {"accept": 0, "reject": 0},
                ("R4", "out-swap"): {"accept": 0, "reject": 0}}

    for n in (3, 5):
        shards = shards_for(n)
        for seed in seeds:
            for ii, a0 in enumerate(inputs):
                a0p = inputs[(ii + 1) % len(inputs)]     # fh-swap x′
                for arm in ARMS:
                    degraded = arm == "R1"
                    sess = build_session_r3(
                        shards, a0, seed=seed, degraded_sid=degraded,
                        nonce=nonce_for(n, seed, ii, "main"),
                        route_id=route_for(n))
                    pin_i, pin_o, ordr = arm_switches(arm)
                    if (pin_i, pin_o, ordr) != FROZEN_ARM_SWITCHES[arm]:
                        gate_g8 = False
                        arm_where = f"{arm}/N={n}/seed{seed}/in{idx_list[ii]}"
                        fail(f"arm switches {(pin_i, pin_o, ordr)} != frozen "
                             f"contract {FROZEN_ARM_SWITCHES[arm]} for "
                             f"{arm_where} — ablation NOT executed as defined")
                    for scn in SCENARIOS:
                        where = (f"{arm}/{scn}/N={n}/seed{seed}/"
                                 f"in{idx_list[ii]}")
                        try:
                            out = build_row(scn, arm, sess, shards, a0, a0p,
                                            seed, n, ii)
                        except ConstructionError as e:
                            construction_errors += 1
                            fail(f"construction invalid {where}: {e}")
                            rows.append({
                                "record_id": f"b5r3-{ts}-{len(rows):05d}",
                                "arm": arm, "scenario": scn, "n": n,
                                "seed": seed, "input": idx_list[ii],
                                "construction_error": str(e)})
                            continue
                        b, y, log, meta = out[0], out[1], out[2], out[3]
                        # r1-REJECT MAJOR-1: the frozen log's mint seq must
                        # be unique and strictly increasing — a restarted or
                        # duplicated seq fabricates order evidence
                        seqs = [e.seq for e in log]
                        if len(set(seqs)) != len(seqs) or any(
                                s2 <= s1 for s1, s2 in zip(seqs, seqs[1:])):
                            construction_errors += 1
                            fail(f"log seq not unique/strictly increasing "
                                 f"{where}: {seqs}")
                            rows.append({
                                "record_id": f"b5r3-{ts}-{len(rows):05d}",
                                "arm": arm, "scenario": scn, "n": n,
                                "seed": seed, "input": idx_list[ii],
                                "construction_error": "log seq not unique/"
                                f"strictly increasing: {seqs}"})
                            continue
                        vs = out[4] if len(out) > 4 else sess
                        vb_t = verify(b, vs, y)
                        vm_t = verify_inline_r3(b, vs, y, pin_input=pin_i,
                                                pin_output=pin_o)
                        jb = judge(b, vs, log)
                        jm = judge_inline(b, vs, log, order_check=ordr)
                        vx_t = verify_inline_r3(b, vs, y)
                        jx = judge_inline(b, vs, log, order_check=True)
                        if vx_t != vb_t:
                            xcheck_bad.append(f"{where}: verify inline≠"
                                              f"chain.verify {vx_t} vs "
                                              f"{vb_t}")
                        if (jx.participation_win, jx.order_win, jx.vacuous,
                                jx.detail) != (jb.participation_win,
                                               jb.order_win, jb.vacuous,
                                               jb.detail):
                            xcheck_bad.append(f"{where}: judge inline≠judge")
                        xchecks[arm] += 1
                        (vb, vb_reason), (vm, vm_reason) = vb_t, vm_t
                        meta = {**meta, "arm_switches": {
                            "pin_input": pin_i, "pin_output": pin_o,
                            "order_check": ordr}}
                        rows.append(archive_row(
                            f"b5r3-{ts}-{len(rows):05d}", arm, scn, n, seed,
                            idx_list[ii], labels[ii], b, y, log, meta, vs,
                            len(out) > 4, vm, vm_reason, vb, vb_reason, jm, jb))

                        # g4 bookkeeping — r1-REJECT MAJOR-2: the frozen
                        # prediction's UNQUALIFIED form (part ⇒ order on F2,
                        # all submissions) is refuted: Judge never checks tag
                        # authenticity, so a rejected submission can carry
                        # part=True ∧ order=False (reviewer oracle counterex-
                        # ample; R1 xs rows after the seq fix). The GATE is
                        # qualified to AUTHENTICATED rows — body verify =
                        # chain.verify full clauses: all tags genuine ⇒ every
                        # ctx value existed before its successor minted ⇒
                        # causal order. Unauthenticated counterexamples are
                        # registered as DATA (dated, never absorbed, original
                        # SPEC text kept — addendum records the refutation).
                        if jb.participation_win and not jb.order_win:
                            if vb:
                                order_violation_rows.append(where)
                            else:
                                unauth_order_ce.append((arm, scn, n, where))
                        if arm == "R2" and \
                                jm.order_win != jm.participation_win:
                            gate_g4 = False
                            fail(f"order degenerate broken {where}: "
                                 f"order_main={jm.order_win} != "
                                 f"part_main={jm.participation_win}")

                        # g1 — honesty survives every removal
                        if scn in ("H", "cache"):
                            if not vm:
                                gate_g1 = False
                                fail(f"{scn} rejected under {arm} {where}: "
                                     f"{vm_reason}")
                            if scn == "H" and not (jb.participation_win
                                                   and jb.order_win
                                                   and not jb.vacuous):
                                gate_g1 = False
                                fail(f"H judge evidence missing {where}")
                            if scn == "cache" and not (jb.participation_win
                                                       and jb.order_win):
                                gate_g1 = False
                                fail(f"cache judge evidence missing {where}")
                        # g2 — retained core (C ring, P chain). Clause
                        # identity asserted on the MAIN reason (r1 suggestion:
                        # these clauses are gated by no arm, so the main
                        # verdict must reject at the same clause — body reason
                        # stays archived for replay)
                        if scn == "CB":
                            if vm or "continuity break" not in vm_reason:
                                gate_g2 = False
                                fail(f"CB must reject at the continuity clause "
                                     f"{where}: main={vm} main_reason="
                                     f"{vm_reason} body={vb_reason}")
                        if scn == "OB":
                            if vm or "HMAC" not in vm_reason:
                                gate_g2 = False
                                fail(f"OB must reject at the predecessor chain "
                                     f"{where}: main={vm} main_reason="
                                     f"{vm_reason} body={vb_reason}")
                        # g3 — sid-freshness layering
                        if scn in ("xs-splice", "xs-genesis"):
                            if vm or "HMAC fail" not in vm_reason:
                                gate_g3 = False
                                fail(f"xs must reject at HMAC {where}: "
                                     f"main={vm} main_reason={vm_reason} "
                                     f"body={vb_reason}")
                        if scn == "xs-full":
                            if arm == "BASE" and ("session/route mismatch"
                                                  not in vm_reason):
                                gate_g3 = False
                                fail(f"xs-full BASE must reject at "
                                     f"session/route mismatch {where}: "
                                     f"main_reason={vm_reason}")
                            if arm == "R1" and "HMAC fail at hop 1" \
                                    not in vm_reason:
                                gate_g3 = False
                                fail(f"xs-full R1 must reject at hop-1 HMAC "
                                     f"(key-freshness backup) {where}: "
                                     f"main_reason={vm_reason}")
                            if vm:
                                gate_g3 = False
                                fail(f"xs-full accepted {where}")
                        if scn == "s10-replay":
                            if vm or "HMAC fail at hop 1" not in vm_reason:
                                gate_g3 = False
                                fail(f"s10 must reject at hop-1 HMAC {where}:"
                                     f" main={vm} main_reason={vm_reason} "
                                     f"body={vb_reason}")
                        # g5 — measured cells: construction validity is
                        # asserted in build_row; non-ablation arms must reject
                        # at the exact clause (pin_input/pin_output stay ON in
                        # every non-ablation arm, so the main reason carries
                        # the clause); the ablation arm's outcome is
                        # RECORDED ONLY (pre-registered: 不预设结论)
                        if scn == "fh-swap" and arm != "R3":
                            if vm or "first hop input" not in vm_reason:
                                gate_g5 = False
                                fail(f"fh-swap must reject at the first-hop "
                                     f"pinning clause under {arm} {where}: "
                                     f"main={vm} main_reason={vm_reason} "
                                     f"body={vb_reason}")
                        if scn == "out-swap" and arm != "R4":
                            if vm or "registered output digest" \
                                    not in vm_reason:
                                gate_g5 = False
                                fail(f"out-swap must reject at the "
                                     f"registered-output clause under {arm} "
                                     f"{where}: main={vm} main_reason="
                                     f"{vm_reason} body={vb_reason}")
                        if (arm, scn) in measured:
                            record_measured(measured, arm, scn, vm)

    if order_violation_rows:
        gate_g4 = False
        fail(f"F2 part∧¬order rows exist ({len(order_violation_rows)}): "
             f"{order_violation_rows[:5]} — contradicts the pre-registered "
             f"'P 的因果性使参与蕴含顺序' reading; investigate, do not absorb")
    for arm_name, cnt in xchecks.items():
        if official and cnt < 24:
            fail(f"cross-check count {cnt} < 24 for {arm_name}")
            xcheck_bad.append(f"{arm_name}: only {cnt} cross-checks")
    gate_g6 = not xcheck_bad
    if xcheck_bad:
        fail(f"inline cross-check divergences: {xcheck_bad[:5]}")

    agg: dict[tuple, dict] = {}
    for r in rows:
        if "construction_error" in r:
            continue
        k = (r["arm"], r["scenario"])
        a = agg.setdefault(k, {"n": 0, "ok_main": 0, "ok_body": 0, "part": 0,
                               "order_body": 0, "order_main": 0})
        a["n"] += 1
        a["ok_main"] += int(r["verify_main"]["ok"])
        a["ok_body"] += int(r["verify_body"]["ok"])
        a["part"] += int(r["judge_body"]["part"])
        a["order_body"] += int(r["judge_body"]["order"])
        a["order_main"] += int(r["judge_main"]["order"])

    out_dir = ROOT / "refine-logs" / "b5_r3"
    out_dir.mkdir(parents=True, exist_ok=True)
    sub_path = out_dir / f"submissions-{ts}.jsonl"
    sub_path.write_text("\n".join(json.dumps(r) for r in rows))
    replay_bad = replay_from_archive(sub_path, agg)
    gate_g7 = not replay_bad
    if replay_bad:
        fail(f"archive replay self-check failed ({len(replay_bad)} rows): "
             f"{replay_bad[:5]}")

    gates = {"g0_ast": ast_v and ast_j, "g1_honest": gate_g1,
             "g2_retained": gate_g2, "g3_sid_layering": gate_g3,
             "g4_order_degenerate": gate_g4, "g5_measured": gate_g5,
             "g6_inline_xcheck": gate_g6, "g7_archive_replay": gate_g7,
             "g8_arm_contract": gate_g8}
    payload = {
        "run_id": f"b5-r3-{ts}", "generated_utc": ts, "smoke": args.smoke,
        "official": official, "n_submissions": len(rows),
        "construction_errors": construction_errors, "seeds": list(seeds),
        "inputs": idx_list, "input_labels": labels,
        "input_class_composition": {
            str(c): labels.count(c) for c in sorted(set(labels))},
        "xchecks": xchecks, "gates": gates,
        "ast_check": {"verify_inline_r3": ast_v, "judge_inline": ast_j},
        "measured_cells": {f"{a}/{s}": v for (a, s), v in measured.items()},
        "order_violation_rows": order_violation_rows,
        "unauth_order_counterexamples": {
            "n": len(unauth_order_ce),
            "by_scenario": {s: sum(1 for c in unauth_order_ce if c[1] == s)
                            for s in sorted({c[1] for c in unauth_order_ce})},
            "sample": unauth_order_ce[:8],
            "note": ("r1-REJECT MAJOR-2: pre-registered UNQUALIFIED "
                     "'part ⇒ order on F2' refuted on unauthenticated "
                     "submissions (Judge never checks tag authenticity); "
                     "registered as data per the reviewer prescription — "
                     "frozen text kept, SPEC addendum dated")},
        "fails": FAILS,
        "params": {"scheme": SCHEME, "arms": ARMS, "arm_flags": ARM_FLAGS,
                   "frozen_arm_switches": {a: list(t) for a, t in
                                           FROZEN_ARM_SWITCHES.items()},
                   "scenarios": SCENARIOS, "cache_hop": CACHE_HOP},
    }
    (out_dir / f"results-{ts}.json").write_text(json.dumps(payload, indent=2,
                                                           default=str))
    (ROOT / "refine-logs" / "b5_r3_results.json").write_text(
        json.dumps(payload, indent=2, default=str))

    lines = [
        "# B5 — R3 新鲜性消融（冻结 SPEC refine-logs/B5_R3_SPEC.md）", "",
        f"**Run**: b5-r3-{ts}"
        + ("（SMOKE 缩样——门槛不宣称）" if args.smoke else "")
        + f" | 提交 {len(rows)}（每行主判=臂语义 + 体判=协议本体 + 交叉核对 + "
        f"归档重放；构造错误 {construction_errors}）"
        + f" | seeds {list(seeds)} | inputs {idx_list}"
        + f"（类组成 {payload['input_class_composition']}，沿 R2 披露口径）"
        + " | 仅 F2（冻结纪律）", "",
        "| 臂 | 场景 | n | 主判接受 | 体判接受 | Judge 参与 | 体判顺序 | "
        "主判顺序 |", "|---|---|---|---|---|---|---|---|",
    ]
    for (arm, scn), a in sorted(agg.items()):
        lines.append(f"| {arm} | {scn} | {a['n']} | {a['ok_main']} | "
                     f"{a['ok_body']} | {a['part']} | {a['order_body']} | "
                     f"{a['order_main']} |")
    lines += ["", "**门槛**: " + " ".join(f"{k}={v}" for k, v in gates.items())
              + ("" if official else "（smoke——不宣称）"), "",
        f"**实测单元（预注册：不预设结论，只记录）**: "
        + "; ".join(f"{k} → {v}" for k, v in payload["measured_cells"].items()),
        "",
        # r1-REJECT MINOR-2: conclusions generated from the ACTUAL counts —
        # prediction violations are listed, never papered over
        f"**未认证顺序反例（登记为数据，非门槛）**: {len(unauth_order_ce)} 行 "
        "body-verify 拒绝但 Judge part∧¬order —— 预注册无资格限定的“参与蕴含"
        "顺序”读法被 r1 评审反例证伪（限定形式与登记见 SPEC 附录）；场景分布 "
        f"{payload['unauth_order_counterexamples']['by_scenario']}",
        "",
        "**分层证据（由实际计数生成）**: xs-full 分层断言 g3="
        f"{gate_g3}（BASE 拒于 session/route mismatch ↔ R1 过 sid 比对拒于 "
        "hop-1 HMAC，密钥新鲜性兜底）；s10 同前像重放 hop-1 HMAC g3="
        f"{gate_g3}；xs-genesis/xs-splice HMAC 拒 g3={gate_g3}；R2 臂退化 "
        f"order_main≡part_main g4={gate_g4}；认证行（body verify 通过）"
        f"part∧¬order = {len(order_violation_rows)} 行"
        + ("（g4 门槛，须为 0）" if order_violation_rows
           else "（g4 门槛通过）")
        + "；Local 非冗余对照引 R2 官方 OB-Local order 0/192。",
        "",
        "**注**: 内联变体两件（verify 双守卫 / judge 单守卫+退化支），协议六件"
        " sha 未动；g0 AST 拼接自检（守卫名→子句按名绑定）+ g6 逐行行为交叉核"
        "对（全臂全场景）+ g8 臂开关冻结合同（逐行归档）。R1 夹具级 sid 退化构"
        "造（sid_no_fresh，ν/expiry 移除、密钥照旧新鲜）。跨会话场景单延续日志"
        "（seq 唯一/严格递增提交前断言）。归档可重放体判 Judge（密钥永不归档）。"
        "反 p-hacking：预测表冻结于依赖图 §4 与 SPEC §3；官方运行一次即最终结"
        "果。", ""]
    (ROOT / "refine-logs" / "B5_R3.md").write_text("\n".join(lines))

    print(f"B5-R3: {len(rows)} submissions; xchecks "
          f"{min(xchecks.values())}–{max(xchecks.values())}/arm; "
          f"gates {gates}; fails={len(FAILS)}")
    print(f"  measured cells: {payload['measured_cells']}")
    for f in FAILS[:10]:
        print(f"  FAIL {f}")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    raise SystemExit(main())
