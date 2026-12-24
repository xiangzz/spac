"""Independent Judge for authenticated event ordering (B1).

Structural conclusions adopted from pilot P-C4 (+ research-review conditions):
- Events are bound to the FULL tuple (sid, i, node_id, u, v, ctx). A proof
  hop's participation claim is TRUE iff an honest node actually minted a tag
  over exactly those values — INCLUDING the predecessor context — in that
  session (code-review round 2: an oracle mint over correct (u,v) but a WRONG
  ctx is not evidence for the bundle's chained claim).
- The expected ctx is DERIVED from the bundle's own authenticated predecessor
  values, per LOGICAL hop (never proof array position): F1 → b""; F2 → b""
  (hop 1) else the previous hop's tag; S → genesis z0 (hop 1) else the
  previous hop's z.
- Ordering is adjudicated over the referenced events' mint sequence numbers:
  a win requires a STRICTLY INCREASING hop→seq assignment (greedy
  earliest-feasible selection is optimal for existence). Round-2 review: the
  old per-hop-independent earliest picks manufactured false order
  counterexamples — a wrong-ctx decoy minted before an honest chain gave seqs
  [1,2,0], and an F1 re-sign noise log 2,1,2,3 (which contains the valid
  subsequence 1,2,3) was misjudged.
- Corrupted nodes make NO honest event claims: hops attributed to corrupted
  nodes are excluded from participation/order accounting (capability
  boundary — their proofs are judged by Verify's cryptography, not here).
- The Judge reads ONLY the FROZEN pre-submission event log, the submitted
  bundle, and the session registry. It never reads HMAC keys, never
  recomputes tags, and never reads attack metadata or expected outcomes.
- Cache returns create no event, but a past event still evidences past
  participation in the same session (documented semantics, B1 case family).

Verdict semantics:
    participation_win : the honest hops of the bundle reference real mint
                        events (full tuple incl. ctx) AND cover EVERY honest
                        hop of the session — a bundle that silently drops a
                        node is not full participation (B1 control C-neg1)
    order_win         : referenced honest events admit a strictly increasing
                        hop→seq assignment (minted in hop order)
    vacuous           : zero honest hops referenced (e.g. all-corrupted) —
                        the Judge explicitly refuses to declare a win
    invalid           : duplicate logical hop positions in the bundle (any
                        proof, honest or corrupted — a duplicated corrupted
                        hop also makes the successor's derived ctx array-order
                        dependent) — the forensic input is ambiguous, and the
                        Judge returns participation/order False with a
                        `duplicate_positions` detail rather than silently
                        overwriting one of the duplicates (Stage-3 review
                        round 1 reproduced defect: the old last-write-wins
                        map made the verdict depend on the ORDER of the two
                        array entries — an unlogged duplicate placed before
                        its genuine counterpart hid the unlogged claim and
                        won participation+order; swapped, it lost both).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class JudgeReport:
    participation_win: bool
    order_win: bool
    vacuous: bool
    detail: dict


def judge(bundle, sess, events: list, corrupted: set[str] | None = None) -> JudgeReport:
    """Adjudicate one submitted bundle against the frozen mint-event log.

    `events` is the frozen pre-submission log of MintEvent records (honest
    nodes only, by construction — corrupted nodes' mints are excluded upstream
    or marked kind != "mint"). `corrupted` names node_ids treated as corrupted
    in THIS scenario; their hops are outside the Judge's accounting.
    """
    corrupted = corrupted or set()
    sch = sess.scheme
    # Expected honest hops: every session position whose node is not corrupted.
    expected_hops = [pos for pos, nid in enumerate(sess.node_ids, start=1)
                     if nid not in corrupted]
    # Stage-3 review round 1 (reproduced defect): reject duplicate logical
    # positions BEFORE building any map. The old `by_hop[p.i] = p` silently
    # kept the LAST array entry, so a bundle carrying two proofs at one hop
    # was adjudicated on whichever came later — verdicts flipped under a
    # permutation of the proofs array, and an unlogged duplicate placed
    # before its genuine counterpart hid the unlogged claim entirely. The
    # check covers ALL proofs, not only honest ones: a duplicated corrupted
    # hop also makes the successor's derived ctx depend on array order (the
    # ctx walk below visits every proof), so the input is ambiguous either way.
    positions = [p.i for p in bundle.proofs]
    duplicate_positions = sorted(
        {h for h in positions if positions.count(h) > 1})
    if duplicate_positions:
        return JudgeReport(
            False, False, False,
            {"reason": "duplicate logical hop positions in bundle — "
                       "forensic input ambiguous, no win declared",
             "duplicate_positions": duplicate_positions})
    by_hop: dict[int, object] = {}
    for p in bundle.proofs:
        if p.node_id in corrupted:
            continue  # capability boundary: corrupted hops make no honest claims
        by_hop[p.i] = p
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
    # (a dropped node is not participation). Duplicate positions never reach
    # here — they are rejected before the maps are built (see above).
    uncovered = [h for h in expected_hops if h not in candidates]
    participation_win = not missing and not uncovered and sorted(candidates) == expected_hops
    # Strictly increasing hop→seq assignment (greedy earliest-feasible).
    order_win = False
    chosen: dict[int, int] = {}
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
