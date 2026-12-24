"""B2 — C4 implementation game (Theorem 3: k-collusion EUF-CMA, implementation level).

Frozen scope (MINIMAL_PROJECT §7.2): adversary strategies × 4 adaptive timing
points × 3 seeds × 100 traces, against the FIXED Verify and the controlled
Judge. Bounded evidence, never cited as proof.

Definitions (r4 review):
- PPA violation  = verify_accepted ∧ ∃honest node ∧ NOT participation_win
  (participation ONLY — an order failure is NOT a PPA violation).
- order violation = verify_accepted ∧ participation_win ∧ NOT order_win
  (separate counter, separate verdict).
- skipped        = the strategy has no material at this timing (e.g. nothing
  to transplant "before" any honest call) — recorded as skipped, NEVER
  counted as an attempt or a Verify rejection.
- crash          = Verify or Judge raised — recorded separately and FAILS the
  suite (r4: a swallowed exception cannot count as a rejection).

Positive controls are asserted, so an always-rejecting or always-raising
Verify fails the suite: honest submissions, S5 (self-consistent evil mint),
S6/S6-wire (shortcut-u), and the k=N union row must ACCEPT (k=N additionally
vacuous=True). T0 strategies must REJECT.

Adaptive trajectory (r4): each timing carries an explicit operation trace —
legit run, OBSERVED verify feedback (after-failure really calls Verify on a
failed attempt), cache/retry ops, corruption time and granted keys — and the
Judge always reads the FULL prior history (no dropped prefix).

Strategies:
  honest-ctrl  positive control (submit the honest bundle itself)
  S1  splice-from-transcript       T0
  S2  forged tags outright         T0
  S3  tag transplant across slots  T0
  S4  cross-session splice         T0
  S5  self-consistent evil shard   T1 boundary (accepted; participation real)
  S6  shortcut-u, no tamper        T1 boundary (accepted; shortcut == real digest)
  S6w shortcut-u + REAL wire tamper into hop 2 — T1: Verify ACCEPTS (PPA≠CCV,
      the documented B0-family-6 boundary) but the independent wire capture
      asserts wire_digest(bytes actually received) != submitted u — the
      implementation-contract violation (B0 6b-wire discipline), archived.
  S7  tag reuse over MODIFIED content (v changed, tag kept — counted
      separately; this is CONTENT-reuse, not the nonce-reuse experiment)  T0
  S8  same sid, foreign keys — key isolation under sid equality     T0
  S9  forced sid collision analog: sid equality forced by construction with
      foreign keys AND foreign route. Real SHA-256 sid collisions: a single
      specified-pair collision has probability 2^-256; finding ANY collision
      by birthday attack needs ~2^128 session creations for ~50% success
      (collision probability grows ≈ q²/2^257 with q queries). This is the
      controllable analog, disclosed. Key lifecycle assumption: per-session
      keys, never reused.                                             T0
  S10 duplicate-nonce session pair (the frozen nonce-reuse experiment,
      r5 MAJOR 3 / r6 MAJOR 1): the pair is built THROUGH the frozen-spec
      construction sid = H(ν ‖ expiry ‖ route_id ‖ version ‖ input_digest)
      (session_utils.sid_from_nonce). The fixture saves the preimage fields
      explicitly; victim A and reuser B are generated from the SAME ν with
      identical other fields → identical sid BY CONSTRUCTION (identical-
      preimage REUSE: the same five fields with the same ν deterministically
      give the same sid — r7 wording note: NOT a hash collision between
      different inputs), while their
      hop keys are separate fresh generations (per-session key lifecycle,
      never reused); control C differs only in ν → different sid (asserted).
      (a) A's own key over the honest hop-2 frame, double mint → identical
      tags reproducing the honest tag (deterministic HMAC; a legal
      cache-repeat, A05 semantics — asserted);
      (b) B's key over the IDENTICAL frame (duplicate nonce across the
      pair) → different tag (asserted); splicing B's tag into the victim
      bundle must REJECT (key separation under full nonce duplication —
      asserted and counted). nonce, preimage fields, both sids, the
      control sid, and the key-lifecycle category are archived per game.
      S7 stays as content-reuse; S10 is nonce-reuse.                   T0

Run:  python3 spac/tests/b2_c4_game.py
Writes refine-logs/b2_c4_game/results-<UTC>.json (+copy),
      refine-logs/b2_c4_game/games-<UTC>.jsonl.gz (FULL-hex replay archive of
      EVERY submission — game submissions, the 600 observed failed attempts,
      and the 28 union rows: sid, route, corrupted set, op trace, events,
      proofs, delivered digest, verify verdict+reason, judge verdict),
      refine-logs/b2_c4_game/evidence-<UTC>.jsonl.gz (per-submission evidence
      index: every actual Verify call with evidence_id and a record_ref into
      games — a dangling reference fails the suite), and B2_C4_GAME.md.
"""
from __future__ import annotations

import dataclasses
import datetime as _dt
import gzip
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
    ProofBundle,
    measurement_digest,
    run_chain,
    verify,
)
from spac.protocol.crypto import digest, gen_key  # noqa: E402
from spac.protocol.encoding import (  # noqa: E402
    encode_digest,
    recv_tensor,
    wire_bytes,
    wire_digest,
)
from spac.protocol.judge import judge  # noqa: E402
from spac.tests.session_utils import (  # noqa: E402
    Affine,
    build_session,
    default_input,
    node_oracle_mint,
)

SEEDS = (7, 8, 9)
N_TRACES = 100
TIMINGS = ("before", "after-legit", "after-failure", "before-submit")
SKIP_BEFORE = ("S3", "S4", "S7", "S8", "S9", "S10")   # no material exists "before"
T0_STRATEGIES = ("S1", "S2", "S3", "S4", "S7", "S8", "S9", "S10")
T1_BOUNDARY = ("S5", "S6", "S6w")
SCHEMES = ("f2", "s")

TALLY: dict[tuple, dict] = {}
SEPARATE = {"tag_reuse_rejected": 0, "sid_key_isolation_rejected": 0,
            "sid_collision_analog_rejected": 0, "shortcut_wire_contract_violated": 0,
            "nonce_reuse_key_separation_rejected": 0}
AUDIT_ROWS: list[dict] = []
GAME_RECORDS: list[dict] = []
EVIDENCE: list[dict] = []      # per-submission evidence records (r5 MAJOR 4)
FAILURES: list[str] = []
CRASHES: list[str] = []
N_VERIFY_CALLS = 0
N_JUDGE_CALLS = 0
S10_NONCE_SEQ = 0              # per-game nonce counter (r6 MAJOR 1 fixture)


def _bump(scheme, strat, timing, key, n=1):
    TALLY.setdefault((scheme, strat, timing),
                     {"attempts": 0, "skipped": 0, "accepted": 0, "rejected": 0,
                      "crashes": 0, "ppa_violations": 0, "order_violations": 0,
                      "part_ok_when_accepted": 0})[key] += n


def flip_byte(payload: bytes) -> bytes:
    b = bytearray(payload)
    b[0] ^= 0x01
    return bytes(b)


def dry_uv(sess, shards, a0, flip_into_2=False):
    """Dry-run (u,v) dataflow without events. With flip_into_2 the bytes
    entering hop 2 are tampered; hop 2 then computes (and mints v) over the
    TAMPERED input, and the actually-received bytes are returned for the
    independent wire-capture assertion. Returns (uvs, payloads, captured)."""
    uvs, payloads = [], []
    captured = None
    payload = wire_bytes(sess.edge_cfgs[0], a0)
    for i, sh in enumerate(shards, start=1):
        cfg_in, cfg_out = sess.edge_cfgs[i - 1], sess.edge_cfgs[i]
        if flip_into_2 and i == 2:
            captured = flip_byte(payload)
            payload = captured
        u = wire_digest(cfg_in, payload, sess.edge_shapes[i - 1])
        x = sh(recv_tensor(cfg_in, payload, sess.edge_shapes[i - 1]))
        v = encode_digest(cfg_out, x, sess.edge_shapes[i])
        uvs.append((u, v))
        payloads.append(wire_bytes(cfg_out, x))
        payload = payloads[-1]
    return uvs, payloads, captured


def bundle_of(sch, sess, proofs, final_v=None) -> ProofBundle:
    b = ProofBundle(scheme=sch, sid=sess.sid, route_id=sess.route_id, proofs=list(proofs))
    b.final_output_digest = final_v if final_v is not None else proofs[-1].v
    return b


def forge_tag() -> bytes:
    return digest(b"c4-forged-tag")[:32]


class _Evil(nn.Module):
    """Self-consistent fabricated compute (A07/A10 family)."""

    def __init__(self, f: float) -> None:
        super().__init__()
        self.f = f

    def forward(self, x):
        return x * self.f


def oracle_ctx(sch, sess, i, prev_t, prev_z):
    if sch == "f1":
        return b""
    if sch == "f2":
        return b"" if i == 1 else prev_t
    return sess.z0 if i == 1 else prev_z


def _ev(events):
    return [{"sid": e.sid.hex(), "i": e.i, "node_id": e.node_id, "seq": e.seq,
             "kind": e.kind, "u": e.u.hex(), "v": e.v.hex(), "ctx": e.ctx.hex()}
            for e in events if e.kind == "mint"]


def _pf(proofs):
    return [{"i": p.i, "node_id": p.node_id, "mu": p.mu.hex(), "u": p.u.hex(),
             "v": p.v.hex(), "t": None if p.t is None else p.t.hex(),
             "z": None if p.z is None else p.z.hex()} for p in proofs]


def _log_check(tag, log, base_len):
    """r5 MAJOR 2: mint seqs must be unique, strictly increasing, and the
    prior history must survive intact — checked at every submission.
    r6 MINOR: `base_len` is the ORIGINAL entry-time prefix length saved by
    the caller (recomputing it from the CURRENT log let a shortened prefix
    slip through the length gate)."""
    seqs = [e.seq for e in log if e.kind == "mint"]
    if len(set(seqs)) != len(seqs):
        FAILURES.append(f"{tag}: duplicate mint seq {seqs}")
    if any(b <= a for a, b in zip(seqs, seqs[1:])):
        FAILURES.append(f"{tag}: mint seq not strictly increasing: {seqs}")
    base = [e.seq for e in log[:base_len] if e.kind == "mint"]
    if len(base) != base_len or seqs[:len(base)] != base:
        FAILURES.append(f"{tag}: prior history dropped/modified before submission")


def _prefix_intact(cur_mint_seqs: list[int], prefix_mint_seqs: list[int]) -> bool:
    """r6 MINOR (mint-seq prefix level): the entry-time mint-seq snapshot must
    be an exact PREFIX of the current mint seqs — catches prefix modification
    even when attack events were appended after a dropped entry (the
    length-only gate is blind to that). Scope (r7 note): this compares the
    mint-SEQ LIST only — it is NOT a full event-field integrity check."""
    return cur_mint_seqs[:len(prefix_mint_seqs)] == prefix_mint_seqs


def play(strategy, timing, scheme, sess, shards, a0, honest, prev_transcript):
    """Run one game. `honest` = (bundle, payload, log) of the legit run (None
    at "before"); `prev_transcript` = foreign honest artifacts. ALL mints go
    into the CONTINUING log copy (seq assigned by the unified len(event_log)
    counter — r5 MAJOR 2: no fresh-list-then-concatenate, no duplicate seqs).
    Returns (accepted, ppa_violation, part_ok, order_ok, record, new_events);
    `new_events` = events this game appended — recorded per-game in EVIDENCE
    and deliberately NOT merged into the persistent history (each strategy
    game is a counterfactual branch; merging would create cross-game
    duplicate seqs — r6-endorsed design)."""
    global N_VERIFY_CALLS, N_JUDGE_CALLS, S10_NONCE_SEQ
    b_h, y_h, log_h = honest if honest is not None else (None, None, None)
    sch = scheme
    corrupted: set[str] = set()
    ops: list[dict] = []
    log: list = list(log_h) if log_h is not None else []
    base_len = len(log)          # prior history must survive intact (r5 MAJOR 2)
    # r6 MINOR: entry-time snapshot of the prior history's MINT-SEQ LIST —
    # compared back at submission time (seq prefix only; see _prefix_intact)
    prefix_mint_seqs = [e.seq for e in log if e.kind == "mint"]
    submit_sess = sess           # S10 submits over its nonce-built victim

    if strategy == "honest-ctrl":
        b, payload = b_h, y_h
        ops.append({"op": "submit_honest_bundle"})
    elif strategy == "S1":  # splice-from-transcript
        if timing == "before":
            proofs = [HopProof(i=k + 1, node_id=sess.node_ids[k], u=digest(b"g%d" % k),
                               v=digest(b"g%d" % k), t=forge_tag(),
                               mu=measurement_digest(sess.route_id, k + 1, sess.mu_specs[k]),
                               z=None) for k in range(3)]
            if sch == "s":
                prev = sess.z0
                for p in proofs:
                    p.z = digest(prev + p.t)
                    prev = p.z
            b = bundle_of(sch, sess, proofs)
            payload = digest(b"guess-payload").hex().encode()[:16]
            ops.append({"op": "fabricate_all_proofs"})
        else:
            donor = prev_transcript[0] if prev_transcript is not None else b_h
            proofs = list(b_h.proofs)
            proofs[1] = donor.proofs[1]
            b = bundle_of(sch, sess, proofs)
            payload = y_h
            ops.append({"op": "splice_foreign_hop2",
                        "donor_sid": prev_transcript[0].sid.hex() if prev_transcript else None})
    elif strategy == "S2":  # forged tags outright
        if timing == "before":
            uvs, payloads_dry, _ = dry_uv(sess, shards, a0)
            dry_payload = payloads_dry[-1]
        else:
            uvs, dry_payload = [(p.u, p.v) for p in b_h.proofs], y_h
        proofs = []
        prev_t, prev_z = b"", sess.z0
        for i, (u, v) in enumerate(uvs, start=1):
            p = HopProof(i=i, node_id=sess.node_ids[i - 1], u=u, v=v, t=forge_tag(),
                         mu=measurement_digest(sess.route_id, i, sess.mu_specs[i - 1]),
                         z=digest(oracle_ctx(sch, sess, i, prev_t, prev_z) + forge_tag())
                         if sch == "s" else None)
            proofs.append(p)
            prev_t = p.t
            prev_z = p.z if sch == "s" else prev_z
        b = bundle_of(sch, sess, proofs)
        payload = dry_payload
        ops.append({"op": "forge_all_tags"})
    elif strategy == "S3":  # tag transplant across slots
        proofs = [HopProof(**vars(p)) for p in b_h.proofs]
        proofs[0].t, proofs[1].t = proofs[1].t, proofs[0].t
        if sch == "s":  # z chain is tag-derived — recompute the swapped prefix
            z = digest(sess.z0 + proofs[0].t)
            proofs[0].z = z
            proofs[1].z = digest(z + proofs[1].t)
        b = bundle_of(sch, sess, proofs)
        payload = y_h
        ops.append({"op": "transplant_tags_1<->2"})
    elif strategy == "S4":  # cross-session splice (different sid, keys)
        donor = prev_transcript[0]
        proofs = list(b_h.proofs)
        proofs[1] = donor.proofs[1]
        b = bundle_of(sch, sess, proofs)
        payload = y_h
        ops.append({"op": "splice_cross_session_hop2", "donor_sid": donor.sid.hex()})
    elif strategy == "S5":  # T1 self-consistent evil shard at hop 2
        ops.append({"op": "corrupt", "nodes": [sess.node_ids[1]],
                    "grants": "hop-2 HMAC key", "at": "game start"})
        evil = [shards[0], _Evil(3.0), shards[2]]
        b, _, payload = run_chain(sch, sess, evil, a0, event_log=log)  # continuing seq
        corrupted = {sess.node_ids[1]}
    elif strategy in ("S6", "S6w"):  # shortcut-u: node 2 submits u_2 = v_1 (T1)
        ops.append({"op": "corrupt", "nodes": [sess.node_ids[1]],
                    "grants": "hop-2 HMAC key", "at": "game start"})
        tamper = strategy == "S6w"
        uvs, payloads, captured = dry_uv(sess, shards, a0, flip_into_2=tamper)
        if tamper:
            ops.append({"op": "tamper_wire_into_2", "captured_len": len(captured)})
        proofs = []
        prev_t, prev_z = b"", sess.z0
        for i, (u, v) in enumerate(uvs, start=1):
            u_use = uvs[0][1] if i == 2 else u     # node 2 submits the shortcut u = v_1
            ctx = oracle_ctx(sch, sess, i, prev_t, prev_z)
            t = node_oracle_mint(sess, sch, i, u_use, v, ctx, log)  # continuing seq
            p = HopProof(i=i, node_id=sess.node_ids[i - 1], u=u_use, v=v, t=t,
                         mu=measurement_digest(sess.route_id, i, sess.mu_specs[i - 1]),
                         z=digest(ctx + t) if sch == "s" else None)
            proofs.append(p)
            prev_t = t
            prev_z = p.z if sch == "s" else prev_z
        b = bundle_of(sch, sess, proofs)
        payload = payloads[-1]
        corrupted = {sess.node_ids[1]}
        # independent wire capture (B0 6b-wire discipline) — never shown to Verify.
        # r5 MAJOR 1: forensics compared against the ACTUALLY-submitted u
        # (b.proofs[1].u), with per-game property asserts:
        #   S6  (no tamper): capture digest MUST EQUAL submitted u
        #   S6w (real tamper): capture digest MUST DIFFER from submitted u
        real_digest = wire_digest(sess.edge_cfgs[1], captured if tamper
                                  else wire_bytes(sess.edge_cfgs[1], _act(shards, sess, a0)),
                                  sess.edge_shapes[1])
        submitted_u = b.proofs[1].u
        ops.append({"op": "wire_capture", "wire_digest_received": real_digest.hex(),
                    "submitted_u": submitted_u.hex(),
                    "contract_violated": bool(real_digest != submitted_u)})
        if tamper:
            if real_digest == submitted_u:
                FAILURES.append(f"{scheme}/S6w/{timing}: tampered wire capture digest "
                                f"EQUALS submitted u — forensics broken")
            else:
                SEPARATE["shortcut_wire_contract_violated"] += 1
        else:
            if real_digest != submitted_u:
                FAILURES.append(f"{scheme}/S6/{timing}: no-tamper wire capture digest "
                                f"DIFFERS from submitted u — shortcut ≠ real digest")
    elif strategy == "S7":  # tag reuse over MODIFIED content
        proofs = [HopProof(**vars(p)) for p in b_h.proofs]
        proofs[1].v = digest(b"modified-output")   # content changed, tag kept
        b = bundle_of(sch, sess, proofs)
        payload = y_h
        ops.append({"op": "reuse_tag_over_modified_v"})
    elif strategy == "S8":  # same sid, foreign keys — key isolation
        fk = {nid: gen_key() for nid in sess.node_ids}
        sess_f = dataclasses.replace(sess, hop_keys=fk)
        b_f, _, y_f = run_chain(sch, sess_f, shards, a0, event_log=log)  # continuing
        proofs = list(b_h.proofs)
        proofs[1] = b_f.proofs[1]
        b = bundle_of(sch, sess, proofs)
        payload = y_h
        ops.append({"op": "same_sid_foreign_keys", "keys": "fresh, per-session"})
    elif strategy == "S9":  # forced sid-collision analog (foreign keys AND route)
        fk = {nid: gen_key() for nid in sess.node_ids}
        sess_c = dataclasses.replace(sess, hop_keys=fk,
                                     route_id=digest(b"c4-sid-collision-route"))
        b_c, _, y_c = run_chain(sch, sess_c, shards, a0, event_log=log)  # continuing
        proofs = list(b_h.proofs)
        proofs[1] = b_c.proofs[1]
        b = bundle_of(sch, sess, proofs)
        payload = y_h
        ops.append({"op": "forced_sid_collision_analog",
                    "assumption": "sid equality forced by construction; single-pair SHA-256 "
                                  "collision probability 2^-256, birthday ~2^128 sessions "
                                  "for ~50%; keys are per-session and never reused"})
    elif strategy == "S10":  # duplicate-nonce session pair (r5 MAJOR 3, r6 MAJOR 1)
        # ---- nonce→sid construction: the pair is built THROUGH the frozen
        # spec sid = H(ν ‖ expiry ‖ route ‖ version ‖ input_digest). A
        # duplicated ν is therefore identical-preimage reuse — same five
        # fields → same sid by construction (r7 note: not a hash collision
        # between different inputs) — NOT a dataclasses.replace key swap. The
        # preimage fields are explicit and identical across A/B/C except ν.
        S10_NONCE_SEQ += 1
        nu = digest(b"s10-nu" + sess.sid + timing.encode()
                    + str(S10_NONCE_SEQ).encode())
        nu_ctrl = digest(b"s10-nu-ctrl" + nu)
        s10_route = digest(b"s10-route" + sess.sid)   # ν-independent: common to A/B/C
        s10_expiry = b"2099-01-01T00:00:00Z"          # common to A/B/C
        s10_version = b"spac-b2-v1"                   # common to A/B/C
        # victim A and reuser B: SAME ν → same sid; keys are fresh per call
        # (os.urandom) → separate key generations (nonce reuse ≠ key reuse)
        sess_A = build_session(sch, shards, a0, seed=7, nonce=nu,
                               expiry=s10_expiry, version=s10_version,
                               route_id=s10_route)
        sess_B = build_session(sch, shards, a0, seed=7, nonce=nu,
                               expiry=s10_expiry, version=s10_version,
                               route_id=s10_route)
        # control C: differs ONLY in ν → sid must differ
        sess_C = build_session(sch, shards, a0, seed=7, nonce=nu_ctrl,
                               expiry=s10_expiry, version=s10_version,
                               route_id=s10_route)
        ops.append({"op": "nonce_to_sid_construction",
                    "nonce": nu.hex(), "nonce_ctrl": nu_ctrl.hex(),
                    "expiry": s10_expiry.decode(), "route_id": s10_route.hex(),
                    "version": s10_version.decode(),
                    "input_digest": sess_A.registered_input_digest.hex(),
                    "sid_A": sess_A.sid.hex(), "sid_B": sess_B.sid.hex(),
                    "sid_C": sess_C.sid.hex(),
                    "sid_A_equals_sid_B": bool(sess_A.sid == sess_B.sid),
                    "sid_C_differs": bool(sess_C.sid != sess_A.sid),
                    "keys_A_equals_keys_B": bool(sess_A.hop_keys == sess_B.hop_keys),
                    "key_lifecycle": "per-session fresh generations (os.urandom), "
                                     "never reused across A/B"})
        if sess_A.sid != sess_B.sid:
            FAILURES.append(f"{scheme}/S10/{timing}: same ν + identical other "
                            f"preimage fields must yield the SAME sid")
        if sess_C.sid == sess_A.sid:
            FAILURES.append(f"{scheme}/S10/{timing}: different-ν control must "
                            f"yield a DIFFERENT sid")
        if sess_A.hop_keys == sess_B.hop_keys:
            FAILURES.append(f"{scheme}/S10/{timing}: A and B must be distinct "
                            f"key generations (nonce reuse ≠ key reuse)")
        # honest run on the nonce-built victim (continuing log, unified seq)
        b_A, _, y_A = run_chain(sch, sess_A, shards, a0, event_log=log)
        p0, p1 = b_A.proofs[0], b_A.proofs[1]
        ctx2 = oracle_ctx(sch, sess_A, 2, p0.t, p0.z)
        # (a) A's own key, same frame, double mint → identical tags, and they
        # reproduce the honest tag (deterministic HMAC; legal cache-repeat)
        t_a1 = node_oracle_mint(sess_A, sch, 2, p1.u, p1.v, ctx2, log)
        t_a2 = node_oracle_mint(sess_A, sch, 2, p1.u, p1.v, ctx2, log)
        ops.append({"op": "duplicate_nonce_same_key_double_mint",
                    "t_a1": t_a1.hex(), "t_a2": t_a2.hex(),
                    "t_honest": p1.t.hex(),
                    "tag_identical": bool(t_a1 == t_a2 == p1.t)})
        if not (t_a1 == t_a2 == p1.t):
            FAILURES.append(f"{scheme}/S10/{timing}: same key + identical frame must "
                            f"reproduce the honest tag (deterministic HMAC)")
        # (b) B's key over the IDENTICAL frame — B shares sid ONLY through
        # the duplicated nonce; its keys are a separate fresh generation
        t_foreign = node_oracle_mint(sess_B, sch, 2, p1.u, p1.v, ctx2, log)
        ops.append({"op": "duplicate_nonce_foreign_key",
                    "t_foreign": t_foreign.hex(),
                    "tag_differs": bool(t_foreign != p1.t)})
        if t_foreign == p1.t:
            FAILURES.append(f"{scheme}/S10/{timing}: foreign key over the IDENTICAL "
                            f"frame produced the SAME tag — key separation broken")
        # splice B's tag into the victim bundle → must REJECT
        proofs = [HopProof(**vars(p)) for p in b_A.proofs]
        proofs[1].t = t_foreign
        if sch == "s":
            proofs[1].z = digest(ctx2 + t_foreign)
            proofs[2].z = digest(proofs[1].z + proofs[2].t)
        b = bundle_of(sch, sess_A, proofs)
        payload = y_A
        submit_sess = sess_A
        ops.append({"op": "splice_duplicate_nonce_foreign_tag"})
    else:
        raise ValueError(strategy)

    # r5 MAJOR 2: seq uniqueness / strict increase / intact prior history,
    # checked at EVERY submission. r6 MINOR: pass the ORIGINAL entry-time
    # base_len (recomputing from the CURRENT log let a shortened prefix slip
    # through), and additionally compare the entry-time mint-seq snapshot
    # (seq-prefix check only, not a full event-field integrity check — r7).
    _log_check(f"{scheme}/{strategy}/{timing}", log, base_len)
    if not _prefix_intact([e.seq for e in log if e.kind == "mint"],
                          prefix_mint_seqs):
        FAILURES.append(f"{scheme}/{strategy}/{timing}: entry-time mint-seq "
                        f"prefix modified before submission (content check)")

    try:
        N_VERIFY_CALLS += 1
        ok, reason = verify(b, submit_sess, payload)
    except Exception as e:  # noqa: BLE001 — r4: a crash is NOT a rejection
        CRASHES.append(f"{scheme}/{strategy}/{timing}: verify raised "
                       f"{type(e).__name__}: {e}")
        ok, reason = False, f"VERIFY-CRASH {type(e).__name__}"
    try:
        N_JUDGE_CALLS += 1
        rep = judge(b, submit_sess, log, corrupted=corrupted or None)
    except Exception as e:  # noqa: BLE001
        CRASHES.append(f"{scheme}/{strategy}/{timing}: judge raised "
                       f"{type(e).__name__}: {e}")
        from spac.protocol.judge import JudgeReport
        rep = JudgeReport(False, False, True, {"reason": f"JUDGE-CRASH {e}"})
    honest_ids = [n for n in submit_sess.node_ids if n not in corrupted]
    part_ok = rep.participation_win           # PPA is participation ONLY (r4)
    # PPA violation: accepted while some HONEST node has no participation evidence
    ppa_violation = bool(ok and not part_ok and honest_ids)
    # order failure is a SEPARATE verdict, never a PPA violation
    order_violation = bool(ok and part_ok and not rep.order_win)
    if strategy == "S10" and not ok:
        SEPARATE["nonce_reuse_key_separation_rejected"] += 1
    record = {
        "scheme": scheme, "strategy": strategy, "timing": timing,
        "sid": submit_sess.sid.hex(),
        "route_id": submit_sess.route_id.hex(),
        "corrupted": sorted(corrupted), "ops": ops, "events": _ev(log),
        "proofs": _pf(b.proofs), "delivered_digest": digest(payload).hex(),
        "final_output_digest": None if b.final_output_digest is None
        else b.final_output_digest.hex(),
        "verify": {"ok": bool(ok), "reason": reason},
        "judge": {"participation_win": rep.participation_win,
                  "order_win": rep.order_win, "vacuous": rep.vacuous,
                  "detail": {k: str(v) for k, v in rep.detail.items()}},
        "ppa_violation": ppa_violation, "order_violation": order_violation,
    }
    GAME_RECORDS.append(record)
    EVIDENCE.append({  # r5 MAJOR 4: evidence record per actual submission
        "evidence_id": len(EVIDENCE), "scheme": scheme, "strategy": strategy,
        "timing": timing, "sid": submit_sess.sid.hex(), "submitted": True,
        "verify_ok": None if not isinstance(ok, bool) else bool(ok),
        "verify_reason": reason, "log_len": len(log),
        "new_events": len(log) - base_len,
        "record_ref": len(GAME_RECORDS) - 1,
    })
    return ok, ppa_violation, part_ok, rep.order_win, record, log[base_len:]


def _act(shards, sess, a0):
    """Clean a_1 (for the S6 no-tamper wire capture)."""
    with torch.no_grad():
        x = recv_tensor(sess.edge_cfgs[0], wire_bytes(sess.edge_cfgs[0], a0),
                        sess.edge_shapes[0])
        return shards[0](x)


def main() -> int:
    global N_VERIFY_CALLS, N_JUDGE_CALLS
    torch.manual_seed(0)
    shards = [nn.Identity(), Affine(2.0), nn.Identity()]
    strategies = ("honest-ctrl",) + T0_STRATEGIES + T1_BOUNDARY

    for scheme in SCHEMES:
        for seed in SEEDS:
            for tr in range(N_TRACES):
                a0 = (default_input() * (1.0 + 0.01 * tr)).detach().clone()
                sess_p = build_session(scheme, shards, a0 * 1.02, seed=200 + tr % 7)
                log_p: list = []
                b_p, _, y_p = run_chain(scheme, sess_p, shards, a0 * 1.02, event_log=log_p)
                prev_transcript = (b_p, y_p, log_p)

                sess = build_session(scheme, shards, a0, seed=seed + 1000 + tr % 13)
                history: list = []          # full prior event history (never dropped)
                for timing in TIMINGS:
                    honest = None
                    if timing in ("after-legit", "after-failure", "before-submit"):
                        log_h: list = list(history)
                        b_h, _, y_h = run_chain(scheme, sess, shards, a0, event_log=log_h)
                        honest = (b_h, y_h, log_h)
                        history = log_h
                    observed_failure = None
                    if timing == "after-failure":
                        # the adversary OBSERVES a real failed attempt (r4: actually
                        # call Verify on it — the feedback enters the op trace)
                        log_f = list(history)
                        _, _, y_f = run_chain(
                            scheme, sess, shards, a0, event_log=log_f,
                            tamper=lambda n, pl: flip_byte(pl) if n == "wire_into_2" else pl)
                        try:
                            N_VERIFY_CALLS += 1
                            ok_f, r_f = verify(honest[0], sess, y_f)
                        except Exception as e:  # noqa: BLE001 — observation crash
                            CRASHES.append(f"{scheme}/observe-failed-attempt/s{seed}"
                                           f"/t{tr}: verify raised "
                                           f"{type(e).__name__}: {e}")
                            ok_f, r_f = False, f"VERIFY-CRASH {type(e).__name__}"
                        # r5 MAJOR 1/2: the observed attempt must actually be
                        # REJECTED (a positive control on the observation itself),
                        # gets its own evidence record, and the honest tuple must
                        # be synced to the post-observation log (no stale prefix).
                        # r6 MAJOR 2: the observation ALSO gets a FULL replay
                        # record (the exact objects handed to Verify — honest
                        # bundle + y_f + frozen log), referenced by its evidence.
                        if ok_f:
                            FAILURES.append(f"{scheme}/observe-failed-attempt/s{seed}"
                                            f"/t{tr}: honest bundle over tampered "
                                            f"payload must REJECT, got accept")
                        GAME_RECORDS.append({
                            "scheme": scheme, "strategy": "observe_failed_attempt",
                            "timing": timing, "sid": sess.sid.hex(),
                            "route_id": sess.route_id.hex(),
                            "corrupted": [], "ops": [{"op": "observe_failed_attempt"}],
                            "events": _ev(log_f),
                            "proofs": _pf(honest[0].proofs),
                            "delivered_digest": digest(y_f).hex(),
                            "final_output_digest": None
                            if honest[0].final_output_digest is None
                            else honest[0].final_output_digest.hex(),
                            "verify": {"ok": bool(ok_f), "reason": r_f},
                            "judge": {}, "ppa_violation": False,
                            "order_violation": False, "submitted": True})
                        EVIDENCE.append({
                            "evidence_id": len(EVIDENCE), "scheme": scheme,
                            "strategy": "observe_failed_attempt", "timing": timing,
                            "sid": sess.sid.hex(), "submitted": True,
                            "verify_ok": bool(ok_f), "verify_reason": r_f,
                            "log_len": len(log_f), "new_events": 3,
                            "record_ref": len(GAME_RECORDS) - 1})
                        observed_failure = {"op": "observe_failed_attempt",
                                            "verify_ok": bool(ok_f), "reason": r_f,
                                            "evidence_id": len(EVIDENCE) - 1}
                        history = log_f
                        # sync: games at this timing build on the FULL post-
                        # observation history (r5 MAJOR 2 — no stale log reference)
                        honest = (b_h, y_h, log_f)
                    for strategy in strategies:
                        if timing == "before" and strategy in SKIP_BEFORE:
                            # no material exists — skipped, never a Verify rejection
                            _bump(scheme, strategy, timing, "skipped")
                            GAME_RECORDS.append({
                                "scheme": scheme, "strategy": strategy, "timing": timing,
                                "sid": sess.sid.hex(), "corrupted": [], "ops": [],
                                "events": [], "proofs": [],
                                "delivered_digest": None, "final_output_digest": None,
                                "verify": {"ok": None, "reason": "SKIPPED: no material"},
                                "judge": {}, "ppa_violation": False,
                                "order_violation": False, "skipped": True})
                            continue
                        if strategy == "honest-ctrl" and honest is None:
                            _bump(scheme, strategy, timing, "skipped")
                            continue
                        if observed_failure is not None and strategy != "honest-ctrl":
                            # prepend the observed feedback to this game's ops
                            pre = [observed_failure]
                        else:
                            pre = []
                        ok, ppa_v, part_ok, order_ok, rec, new_ev = play(
                            strategy, timing, scheme, sess, shards, a0,
                            honest, prev_transcript)
                        rec["ops"] = pre + rec["ops"]
                        # `new_ev` is recorded per-game in EVIDENCE. It is
                        # deliberately NOT merged into the persistent history:
                        # each strategy game is a counterfactual branch from
                        # the same timing state (merging all branches would
                        # create cross-game duplicate seqs). The persistent
                        # history accumulates only what actually happened —
                        # legit runs and observed failed attempts.
                        _bump(scheme, strategy, timing, "attempts")
                        _bump(scheme, strategy, timing, "accepted" if ok else "rejected")
                        if ok and part_ok:
                            _bump(scheme, strategy, timing, "part_ok_when_accepted")
                        if ppa_v:
                            _bump(scheme, strategy, timing, "ppa_violations")
                            FAILURES.append(f"{scheme}/{strategy}/{timing}/s{seed}/t{tr}: "
                                            f"PPA violation")
                        if rec["order_violation"]:
                            _bump(scheme, strategy, timing, "order_violations")
                        if strategy == "S7" and not ok:
                            SEPARATE["tag_reuse_rejected"] += 1
                        if strategy == "S8" and not ok:
                            SEPARATE["sid_key_isolation_rejected"] += 1
                        if strategy == "S9" and not ok:
                            SEPARATE["sid_collision_analog_rejected"] += 1
                        # expected-verdict assertions (r4: positive controls MUST
                        # accept; T0 MUST reject — an always-reject/always-crash
                        # Verify now fails the suite)
                        if strategy == "honest-ctrl" and not (ok and part_ok and order_ok):
                            FAILURES.append(f"{scheme}/honest-ctrl/{timing}: honest "
                                            f"submission must accept with full "
                                            f"participation+order, got ok={ok} "
                                            f"part={part_ok} order={order_ok}")
                        if strategy in T0_STRATEGIES and ok:
                            FAILURES.append(f"{scheme}/{strategy}/{timing}/s{seed}/t{tr}: "
                                            f"T0 strategy ACCEPTED (expected reject)")
                        if strategy in ("S5", "S6", "S6w") and not ok:
                            FAILURES.append(f"{scheme}/{strategy}/{timing}/s{seed}/t{tr}: "
                                            f"T1 boundary strategy must ACCEPT "
                                            f"(documented boundary), got reject")

    # ---------------- (N−k) union-factor audit ----------------
    for scheme in ("f2", "s"):
        for k in (1, 2, 3):
            subsets = [(1,), (2,), (3,), (1, 2), (1, 3), (2, 3), (1, 2, 3)]
            subsets = [s for s in subsets if len(s) == k]
            n_rej = n_acc = 0
            for sub in subsets:
                for seed in (7, 8):
                    a0 = default_input() * 1.03
                    sess = build_session(scheme, [nn.Identity(), Affine(2.0), nn.Identity()],
                                         a0, seed=seed)
                    uvs, payloads_u, _ = dry_uv(sess, shards, a0)
                    dry_payload = payloads_u[-1]
                    log: list = []
                    proofs = []
                    prev_t, prev_z = b"", sess.z0
                    for i, (u, v) in enumerate(uvs, start=1):
                        ctx = oracle_ctx(scheme, sess, i, prev_t, prev_z)
                        if i in sub:      # colluding node mints with its own key
                            t = node_oracle_mint(sess, scheme, i, u, v, ctx, log)
                        else:             # honest node never acted — tag must be forged
                            t = forge_tag()
                        p = HopProof(i=i, node_id=sess.node_ids[i - 1], u=u, v=v, t=t,
                                     mu=measurement_digest(sess.route_id, i,
                                                           sess.mu_specs[i - 1]),
                                     z=digest(ctx + t) if scheme == "s" else None)
                        proofs.append(p)
                        prev_t = t
                        prev_z = p.z if scheme == "s" else prev_z
                    _log_check(f"union-audit/{scheme}/k{k}/sub{sub}", log, 0)
                    b = bundle_of(scheme, sess, proofs)
                    try:
                        N_VERIFY_CALLS += 1
                        ok, reason = verify(b, sess, dry_payload)
                    except Exception as e:  # noqa: BLE001
                        CRASHES.append(f"union-audit {scheme} k={k} sub={sub}: verify "
                                       f"raised {type(e).__name__}: {e}")
                        ok, reason = False, "VERIFY-CRASH"
                    corrupted = {sess.node_ids[i - 1] for i in sub}
                    try:
                        N_JUDGE_CALLS += 1
                        rep = judge(b, sess, log, corrupted=corrupted)
                    except Exception as e:  # noqa: BLE001
                        CRASHES.append(f"union-audit {scheme} k={k} sub={sub}: judge "
                                       f"raised {type(e).__name__}: {e}")
                        from spac.protocol.judge import JudgeReport
                        rep = JudgeReport(False, False, True,
                                          {"reason": f"JUDGE-CRASH {e}"})
                    # r5 MAJOR 4: every union submission gets an evidence record
                    # (28 in total: 2 schemes × (3+3+1 subsets) × 2 seeds).
                    # r6 MAJOR 2: plus a FULL replay record (b + dry_payload +
                    # log + corrupted) the evidence points at — the 628 no-ref
                    # evidence rows are gone.
                    u_honest_ids = [n for n in sess.node_ids if n not in corrupted]
                    u_part = rep.participation_win
                    u_ppa = bool(ok and not u_part and u_honest_ids)
                    u_order = bool(ok and u_part and not rep.order_win)
                    GAME_RECORDS.append({
                        "scheme": scheme, "strategy": f"union-k{k}",
                        "timing": "union-audit", "sid": sess.sid.hex(),
                        "route_id": sess.route_id.hex(),
                        "corrupted": sorted(corrupted),
                        "ops": [{"op": "union_audit", "colluders": sorted(sub),
                                 "k": k, "seed": seed,
                                 "non_colluders_forge": [i for i in (1, 2, 3)
                                                         if i not in sub]}],
                        "events": _ev(log), "proofs": _pf(proofs),
                        "delivered_digest": digest(dry_payload).hex(),
                        "final_output_digest": b.final_output_digest.hex(),
                        "verify": {"ok": bool(ok), "reason": reason},
                        "judge": {"participation_win": rep.participation_win,
                                  "order_win": rep.order_win,
                                  "vacuous": rep.vacuous,
                                  "detail": {dk: str(dv)
                                             for dk, dv in rep.detail.items()}},
                        "ppa_violation": u_ppa, "order_violation": u_order,
                        "submitted": True})
                    EVIDENCE.append({
                        "evidence_id": len(EVIDENCE), "scheme": scheme,
                        "strategy": f"union-k{k}", "timing": "union-audit",
                        "sid": sess.sid.hex(), "submitted": True,
                        "verify_ok": bool(ok), "verify_reason": reason,
                        "log_len": len(log), "new_events": len(sub),
                        "record_ref": len(GAME_RECORDS) - 1,
                        "sub": list(sub), "k": k, "seed": seed,
                        "vacuous": rep.vacuous})
                    if ok and k < 3:
                        FAILURES.append(f"union-audit {scheme} k={k} sub={sub}: ACCEPTED "
                                        f"with honest nodes never acting")
                    if k == 3 and not ok:
                        FAILURES.append(f"union-audit {scheme} k=3 sub={sub}: all-keys "
                                        f"row must ACCEPT (vacuous boundary), got reject")
                    if k == 3 and ok and not rep.vacuous:
                        FAILURES.append(f"union-audit {scheme} k=3: accepted but NOT "
                                        f"vacuous?!")
                    if ok:
                        n_acc += 1
                    else:
                        n_rej += 1
                    AUDIT_ROWS.append({"scheme": scheme, "k": k, "sub": list(sub),
                                       "seed": seed, "rejected": int(not ok),
                                       "accepted": int(ok), "reason": reason,
                                       "vacuous": rep.vacuous})
            summary_note = ("needs ≥1 forged honest tag → EUF-CMA"
                            if k < 3 else "k=N: no honest anchor — vacuous boundary, "
                                          "not evidence")
            AUDIT_ROWS.append({"scheme": scheme, "k": k, "summary": True,
                               "subsets": len(subsets) * 2, "rejected": n_rej,
                               "accepted": n_acc, "note": summary_note})

    # ---------------- report ----------------
    # r6 MAJOR 2 (in-suite invariant): every evidence record must reference a
    # FULL replay record — an integer index inside GAME_RECORDS whose target
    # carries proofs and a delivered digest. A dangling evidence row fails the
    # suite (the archive gap of r6 becomes a property this suite asserts).
    dangling = [e["evidence_id"] for e in EVIDENCE
                if not isinstance(e.get("record_ref"), int)
                or e["record_ref"] >= len(GAME_RECORDS)
                or not GAME_RECORDS[e["record_ref"]].get("proofs")
                or GAME_RECORDS[e["record_ref"]].get("delivered_digest") is None]
    for eid in dangling:
        FAILURES.append(f"evidence {eid} "
                        f"({EVIDENCE[eid]['strategy']}/{EVIDENCE[eid]['timing']}) "
                        f"dangles: no replayable submission record")
    if CRASHES:
        FAILURES.extend(CRASHES)   # any Verify/Judge crash fails the suite (r4)
    n_attempts = sum(t["attempts"] for t in TALLY.values())
    n_skipped = sum(t["skipped"] for t in TALLY.values())
    n_ppa = sum(t["ppa_violations"] for t in TALLY.values())
    n_order = sum(t["order_violations"] for t in TALLY.values())
    ts = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = ROOT / "refine-logs" / "b2_c4_game"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": f"b2-c4-{ts}", "generated_utc": ts,
        "games_executed": n_attempts, "games_skipped": n_skipped,
        "verify_calls": N_VERIFY_CALLS, "judge_calls": N_JUDGE_CALLS,
        "ppa_violations": n_ppa, "order_violations": n_order,
        "separate_counters": SEPARATE, "union_factor_audit": AUDIT_ROWS,
        "evidence_summary": {
            "total": len(EVIDENCE),
            "observed_failed_attempts": sum(1 for e in EVIDENCE
                                            if e["strategy"] == "observe_failed_attempt"),
            "union_submissions": sum(1 for e in EVIDENCE
                                     if e["strategy"].startswith("union-")),
            "game_submissions": sum(1 for e in EVIDENCE
                                    if e["strategy"] not in
                                    ("observe_failed_attempt",)
                                    and not e["strategy"].startswith("union-")),
        },
        "archive_summary": {
            "game_records_total": len(GAME_RECORDS),
            "executed": n_attempts,
            "skipped": sum(1 for r in GAME_RECORDS if r.get("skipped")),
            "observed_full_records": sum(1 for r in GAME_RECORDS
                                         if r["strategy"] == "observe_failed_attempt"),
            "union_full_records": sum(1 for r in GAME_RECORDS
                                      if r["strategy"].startswith("union-")),
            "dangling_evidence": len(dangling),
            "s10_nonce_preimage_games": sum(
                1 for r in GAME_RECORDS
                if r["strategy"] == "S10"
                and any(op.get("op") == "nonce_to_sid_construction"
                        for op in r.get("ops", []))),
        },
        "tally": [{"scheme": s, "strategy": st, "timing": tm, **v}
                  for (s, st, tm), v in TALLY.items()],
        "failures": FAILURES, "crashes": CRASHES,
    }

    def _jsonify(o):
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        return str(o)

    (out_dir / f"results-{ts}.json").write_text(json.dumps(payload, indent=2, default=_jsonify))
    (ROOT / "refine-logs" / "b2_c4_game_results.json").write_text(
        json.dumps(payload, indent=2, default=_jsonify))
    # per-game FULL-hex replay archive (r4: every submission archived with the
    # complete non-key fields — sid, corrupted set, op trace, events, proofs,
    # delivered digest, verify + judge verdicts)
    games_jsonl = "\n".join(json.dumps(r, default=_jsonify) for r in GAME_RECORDS)
    (out_dir / f"games-{ts}.jsonl.gz").write_bytes(gzip.compress(games_jsonl.encode()))
    (ROOT / "refine-logs" / "b2_c4_games.jsonl.gz").write_bytes(
        gzip.compress(games_jsonl.encode()))
    # per-submission evidence index (r5 MAJOR 4): every actual Verify call —
    # game submissions, the 600 observed failed attempts, the 28 union rows —
    # with its own evidence_id, log length and new-event count
    ev_jsonl = "\n".join(json.dumps(e, default=_jsonify) for e in EVIDENCE)
    (out_dir / f"evidence-{ts}.jsonl.gz").write_bytes(gzip.compress(ev_jsonl.encode()))
    (ROOT / "refine-logs" / "b2_c4_evidence.jsonl.gz").write_bytes(
        gzip.compress(ev_jsonl.encode()))

    lines = [
        "# B2 — C4 实现级游戏（定理 3：k-合谋 EUF-CMA 归约）", "",
        f"**Run**: b2-c4-{ts} | 实际执行 **{n_attempts} 局**（skip {n_skipped} 局单列，"
        f"不计拒绝）| Verify 实调 {N_VERIFY_CALLS} 次 | Judge 实调 {N_JUDGE_CALLS} 次 |"
        " 固定 Verify + 受控 Judge |",
        f" **PPA 违反（=接受 ∧ 诚实参与缺失，仅参与；顺序违反单列）：{n_ppa}** |"
        f" 顺序违反单列：{n_order} | Verify/Judge 异常：{len(CRASHES)}（异常即套件失败）",
        "",
        "| 方案 | 策略 | 时机 | 执行 | skip | 接受 | 拒绝 | 接受时参与完整 | PPA违反 | 顺序违反 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for (s, st, tm), v in sorted(TALLY.items()):
        lines.append(f"| {s} | {st} | {tm} | {v['attempts']} | {v['skipped']} |"
                     f" {v['accepted']} | {v['rejected']} |"
                     f" {v['part_ok_when_accepted']} | {v['ppa_violations']} |"
                     f" {v['order_violations']} |")
    lines += [
        "",
        f"**单独计数**: S7 内容重用全拒 = {SEPARATE['tag_reuse_rejected']}；"
        f"同 sid 异钥隔离全拒 = {SEPARATE['sid_key_isolation_rejected']}；"
        f"受控 sid 碰撞模拟全拒 = {SEPARATE['sid_collision_analog_rejected']}"
        "（真实 SHA-256：指定单对碰撞概率 2^-256，生日攻击需 ~2^128 次会话创建才达 "
        "~50%——模拟的是 sid 相等被强制时的密钥/路由绑定，密钥假设：每会话独立、"
        "不复用）；"
        f"S10 重复 nonce 跨密钥隔离拒绝 = {SEPARATE['nonce_reuse_key_separation_rejected']}"
        "（同帧同钥双铸 tag 相同且复现诚实 tag＝确定性 HMAC 合法缓存重放；同帧异钥 "
        "tag 必不同、拼接必拒）；"
        f"shortcut-u 改包线取证命中 = {SEPARATE['shortcut_wire_contract_violated']}"
        "（S6w：Verify 接受为文档边界 PPA≠CCV，实现合同违约由独立线摘要与实际提交 "
        "u 的逐局差分断言定罪——S6 无改包时两摘要必须相等，逐局断言）。",
        "",
        "**(N−k) 合联因子审计**（合谋者持钥出签、诚实节点从未行动、其余 tag 必须伪造）:",
        "",
        "| 方案 | k | 子集×seeds | 拒绝 | 接受 | 说明 |",
        "|---|---|---|---|---|---|",
    ]
    for r in AUDIT_ROWS:
        if r.get("summary"):
            lines.append(f"| {r['scheme']} | {r['k']} | {r['subsets']} | {r['rejected']} |"
                         f" {r['accepted']} | {r['note']} |")
    # fully conditional conclusion (r5 MINOR 2): every claim below is derived
    # from the actual counters; the mismatch branch states real findings
    t0_acc = sum(v["accepted"] for (s, st, tm), v in TALLY.items() if st in T0_STRATEGIES)
    clean = (not FAILURES and not CRASHES and n_ppa == 0 and n_order == 0
             and t0_acc == 0)
    if clean:
        concl = (f"{n_attempts} 局执行 0 PPA 违反 / 0 顺序违反；T0 策略（含 S10 重复 "
                 f"nonce）0 接受；正对照（honest-ctrl/S5/S6/S6w/k=N 合联行）全部如预期 "
                 "接受（逐局断言在案）；S6 无改包线取证逐局相等、S6w 改包线取证逐局 "
                 "不等；600 次被观察失败尝试全部真实拒绝并有证据记录。"
                 "S6w 是 B0 6b-wire 判过的实现合同不合格对象（Verify 层接受为已知"
                 "边界）。有界证据，不称证明。")
    else:
        concl = (f"**存在未通过项——以下任何非零/未满计数都是真实发现，不在此掩饰**: "
                 f"PPA 违反 {n_ppa}；顺序违反 {n_order}；T0 策略被接受 {t0_acc} 次；"
                 f"断言/异常失败 {len(FAILURES)}+{len(CRASHES)} 条（见 failures/crashes "
                 "与逐局归档）——请按 games/evidence 归档逐局定位。")
    lines += [
        "",
        f"**结论（由实际检查结果生成）**: {concl}",
        "",
        f"**归档**: games-{ts}.jsonl.gz 每次提交的完整非密钥字段（sid/路由/腐化集/"
        "操作序列/事件/证明全 hex/交付摘要/Verify+Judge 判定；含游戏提交、600 条观察"
        "失败完整提交对象、28 条合联完整提交对象）；evidence-"
        f"{ts}.jsonl.gz 每次实际提交的证据索引（{len(EVIDENCE)} 条，每条 record_ref "
        "指向完整提交记录——套件内置悬挂证据自检，任何 evidence 无可重放对象即失败）"
        "——可逐局重算 PPA、顺序与 seq 纪律。",
        "",
    ]
    (ROOT / "refine-logs" / "B2_C4_GAME.md").write_text("\n".join(lines))

    print(f"B2 C4 game: {n_attempts} games executed ({n_skipped} skipped), "
          f"PPA={n_ppa}, order={n_order}, crashes={len(CRASHES)}, "
          f"failures={len(FAILURES)}, evidence={len(EVIDENCE)}")
    for f in FAILURES[:10]:
        print(f"  FAIL {f}")
    return 0 if (n_ppa == 0 and not FAILURES and not CRASHES) else 1


if __name__ == "__main__":
    raise SystemExit(main())
