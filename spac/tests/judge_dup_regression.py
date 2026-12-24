#!/usr/bin/env python3
"""Stage-3 auto-review-loop Round 1, weakness 3 — Judge duplicate-position
regression (reviewer construction mirrored verbatim from
review-stage/round1_independent_checks.py::probes).

Defect (reproduced by the reviewer on the pre-fix judge): `by_hop[p.i] = p`
silently kept the LAST array entry for a duplicated logical hop, so
    [dup(h3), genuine(h3)] → adjudicated on genuine → participation+order True
    [genuine(h3), dup(h3)] → adjudicated on dup      → participation/order False
i.e. the forensic verdict depended on the ORDER of two duplicate entries and
an unlogged duplicate placed before its genuine counterpart hid the unlogged
claim entirely.

Post-fix contract under test:
  R1  both orders return participation_win=False, order_win=False,
      vacuous=False, detail carries duplicate_positions == [duplicated hop];
  R2  the two orders return IDENTICAL JudgeReports (permutation invariance);
  R3  the honest bundle (no duplicates) is unchanged: participation+order True
      for f1/f2/s (no over-rejection regression);
  R4  chain.verify still rejects the duplicate bundle (hop-count mismatch —
      the two planes fail separately, as designed);
  R5  a duplicate whose BOTH entries are at a corrupted hop is also invalid
      (the successor ctx walk visits every proof — array-order dependent
      otherwise);
  R6  mutated-judge negative control: with the duplicate check removed
      (pre-fix behavior restored in memory), the two orders must DIVERGE on
      the reviewer construction — proving this suite actually detects the
      defect it claims to guard.

Writes nothing outside a tempdir; exit 0 iff all checks hold.
"""
import copy
import dataclasses
import importlib
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

from spac.protocol.chain import run_chain, verify  # noqa: E402
import spac.protocol.judge as judge_mod  # noqa: E402
from spac.protocol.judge import judge  # noqa: E402
from spac.tests.session_utils import Affine, build_session, default_input  # noqa: E402

FAILS: list[str] = []


def check(cond: bool, label: str) -> None:
    if not cond:
        FAILS.append(label)


def honest_setup(scheme: str):
    shards = [torch.nn.Identity(), Affine(2), torch.nn.Identity()]
    x = default_input()
    sess = build_session(scheme, shards, x)
    log: list = []
    bundle, _, y = run_chain(scheme, sess, shards, x, event_log=log)
    return sess, log, bundle, y


def reviewer_duplicate(bundle):
    """Unlogged duplicate hop 3 immediately before its genuine counterpart:
    changed u, predecessor-preserving token (t/z taken from hop 2 so the ctx
    walk stays consistent when the duplicate position is visited)."""
    bad = copy.deepcopy(bundle.proofs[-1])
    bad.u = b"\x00" * 32
    bad.t = bundle.proofs[-2].t
    bad.z = bundle.proofs[-2].z
    mutant = copy.deepcopy(bundle)
    mutant.proofs.insert(2, bad)
    return mutant, bad


def main() -> int:
    for scheme in ("f1", "f2", "s"):
        sess, log, bundle, y = honest_setup(scheme)

        # R3 — honest baseline unchanged (no over-rejection).
        j0 = judge(bundle, sess, log)
        check(j0.participation_win and j0.order_win and not j0.vacuous,
              f"R3 {scheme}: honest bundle must win participation+order, "
              f"got {j0}")

        # R1/R2/R4 — reviewer construction, both array orders.
        mutant, bad = reviewer_duplicate(bundle)
        unlogged_has_event = any(e.i == bad.i and e.u == bad.u for e in log)
        check(not unlogged_has_event,
              f"R1 {scheme}: construction premise — duplicate claim must be "
              f"unlogged")
        j_dup_first = judge(mutant, sess, log)
        mutant.proofs[-2:] = list(reversed(mutant.proofs[-2:]))
        j_dup_last = judge(mutant, sess, log)
        for tag, rep in (("dup-first", j_dup_first), ("dup-last", j_dup_last)):
            check(rep.participation_win is False and rep.order_win is False
                  and rep.vacuous is False,
                  f"R1 {scheme}/{tag}: duplicate must be an invalid forensic "
                  f"result (all-False), got {rep}")
            check(rep.detail.get("duplicate_positions") == [bad.i],
                  f"R1 {scheme}/{tag}: duplicate_positions must name the "
                  f"duplicated hop, got {rep.detail.get('duplicate_positions')}")
        check(dataclasses.asdict(j_dup_first) == dataclasses.asdict(j_dup_last),
              f"R2 {scheme}: verdicts must be identical under array "
              f"permutation")
        ok_verify, reason_verify = verify(mutant, sess, y)
        check(not ok_verify and "hop" in reason_verify.lower(),
              f"R4 {scheme}: chain.verify must still reject the duplicate "
              f"bundle at the hop-count check, got {reason_verify!r}")

        # R5 — duplicate at a corrupted hop is equally invalid.
        node3 = sess.node_ids[2]
        m2, _ = reviewer_duplicate(bundle)
        j_corrupted = judge(m2, sess, log, corrupted={node3})
        check(j_corrupted.participation_win is False
              and j_corrupted.order_win is False
              and j_corrupted.detail.get("duplicate_positions") == [bad.i],
              f"R5 {scheme}: duplicated corrupted hop must be invalid too, "
              f"got {j_corrupted}")

    # R6 — negative control: restore the pre-fix judge in memory (drop the
    # duplicate check) and confirm the two orders DIVERGE on the reviewer
    # construction. This proves the suite guards the actual defect.
    pre_fix_src = judge_mod.judge.__doc__  # keep import-time side effects away
    src = Path(judge_mod.__file__).read_text()
    needle = ("    positions = [p.i for p in bundle.proofs]\n"
              "    duplicate_positions = sorted(\n"
              "        {h for h in positions if positions.count(h) > 1})\n"
              "    if duplicate_positions:\n"
              "        return JudgeReport(\n"
              "            False, False, False,\n"
              "            {\"reason\": \"duplicate logical hop positions in bundle — \"\n"
              "                       \"forensic input ambiguous, no win declared\",\n"
              "             \"duplicate_positions\": duplicate_positions})\n")
    check(needle in src, "R6: pre-fix splice needle not found in judge.py")
    patched = src.replace(needle, "")
    ns = dict(judge_mod.__dict__)
    exec(compile(patched, judge_mod.__file__, "exec"), ns)  # noqa: S102
    old_judge = ns["judge"]
    sess, log, bundle, _ = honest_setup("f2")
    mutant, _ = reviewer_duplicate(bundle)
    old_first = (old_judge(mutant, sess, log).participation_win,
                 old_judge(mutant, sess, log).order_win)
    mutant.proofs[-2:] = list(reversed(mutant.proofs[-2:]))
    old_last = (old_judge(mutant, sess, log).participation_win,
                old_judge(mutant, sess, log).order_win)
    check(old_first != old_last,
          f"R6: pre-fix judge must be array-order dependent "
          f"(got {old_first} vs {old_last}) — suite would not detect the defect")
    check(old_first == (True, True),
          f"R6: pre-fix judge must hide the unlogged duplicate when it comes "
          f"first (reviewer finding), got {old_first}")
    assert pre_fix_src is not None  # noqa: S101 (docstring presence sanity)

    print("JUDGE_DUP_REGRESSION:",
          "PASS" if not FAILS else f"FAIL ({len(FAILS)})")
    for f in FAILS:
        print(f"  - {f}")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as _tmp:  # suite writes nothing anyway
        raise SystemExit(main())
