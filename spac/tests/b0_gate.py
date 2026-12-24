"""B0 protocol contract gate — use-case families 1–8 + round-1 review hardening.

Three-way verdict per case: accept / reject / raise (exceptions are captured
and classified, never crashing the suite). Every case records the actual
verdict, expected reason substring, and — where a before/after contrast is
meaningful — the ACTUAL verdict of the archived pre-B0 verifier (executed from
spac/protocol/attic/pre_b0/chain.py, never asserted from memory).

Round-1 code-review hardening (REJECT → fixes, all reproduced by the reviewer's
independent probes before fixing):
- CRITICAL: final-output binding now closes over the DELIVERED final payload
  (verify(bundle, sess, final_payload)); swapped-y-with-untouched-bundle is
  case 7i-delivered.
- 2b → real μ-binding differential (param / BUFFER / code digest / step /
  mode each change μ) — the fixed-string μ mutation is now gate-visible.
- 4/5 receiver-compute checks: captured shard inputs are compared against
  independently decoded recv_tensor — the "dequant ×2" mutation is now
  gate-visible.
- 5b re-mints from THAT run's own acts (not a separate float pass-through).
- 7c re-signs the full successor chain so only the μ check can fire.
- symmetric saturation [-127,127]; endpoint occupancy vs actual clip rate
  reported separately; negative overflow + half-integer tie cases.
- 6b additionally asserts the digest of the ACTUALLY-received wire bytes
  differs from the shortcut-submitted u — the shortcut implementation is
  judged contract-deficient at B0, not merely noted for B1.

Controllable two/three-hop modules (Identity / affine scale — the commutable
modules frozen for B1), deterministic seeds, CPU only. Run:

    python3 spac/tests/b0_gate.py

Writes refine-logs/b0_gate/results-<UTC>.json, copies to
refine-logs/b0_gate_results.json, and emits refine-logs/B0_GATE.md.
Exit 0 iff every case matches expectation.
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
    Session,
    mu_spec_for_shard,
    run_chain,
    verify,
)
from spac.protocol.crypto import digest, frame, gen_key, tag, tag_ok  # noqa: E402
from spac.protocol.encoding import (  # noqa: E402
    EncodingConfig,
    calibrate_W1_step,
    encode_W1,
    encode_digest,
    quant_sanity,
    wire_bytes,
    wire_digest,
)

CODE_DIGEST = digest(b"b0-gate-code-v1")  # stands in for the deployment code attestation


class Affine(nn.Module):
    """Shape-preserving commutable scale module WITH a parameter (real μ content)."""

    def __init__(self, factor: float = 2.0) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([float(factor)]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.weight


class BufferedScale(nn.Module):
    """Parameter + persistent buffer module — buffers feed inference (the
    round-1 μ-binding gap: BatchNorm-style state must be inside μ)."""

    def __init__(self, factor: float = 2.0, bias: float = 0.0) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([float(factor)]))
        self.register_buffer("running_bias", torch.tensor([float(bias)]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.weight + self.running_bias


class CaptureWrap(nn.Module):
    """Records every input tensor the wrapped shard actually computes on."""

    def __init__(self, inner: nn.Module, sink: list) -> None:
        super().__init__()
        self.inner, self.sink = inner, sink

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.sink.append(x.detach().clone())
        return self.inner(x)


def reference_execute(shards, a0, cfgs):
    """Wire-faithful reference: encode → decode per edge, compute on the decoded
    tensor (round-1 fix — pinned outputs must not come from float pass-through)."""
    x = a0
    shapes = [tuple(a0.shape)]
    for i, sh in enumerate(shards):
        payload = wire_bytes(cfgs[i], x)
        x_in = recv_tensor_ref(cfgs[i], payload, tuple(x.shape))
        x = sh(x_in)
        shapes.append(tuple(x.shape))
    return x, shapes


def recv_tensor_ref(cfg, payload, shape):
    from spac.protocol.encoding import recv_tensor
    return recv_tensor(cfg, payload, shape)


def recv_tensor_independent(cfg, payload, shape):
    """Round-2 review: an INLINE receiver formula, fixed in this test file —
    NOT the shared recv_tensor and NOT recv_tensor_ref. The F4 forensics
    compare the runner's captured shard inputs against this local formula, so
    mutating the shared decode implementation cannot make the check agree with
    itself (the r1 version was reference-execution self-attestation)."""
    n = int(np.prod(shape)) if shape else 1
    if cfg.mode in ("W0", "W2"):
        assert len(payload) == 4 * n, "W0/W2 length"
        a = np.frombuffer(payload, dtype="<f4").astype(np.float64)
        assert np.isfinite(a).all(), "non-finite"
        return torch.from_numpy(a.astype(np.float32).reshape(shape).copy())
    if cfg.mode == "W1":
        assert len(payload) == n, "W1 length"
        q = np.frombuffer(payload, dtype=np.int8)
        return torch.from_numpy((q.astype(np.float32) * cfg.scale).reshape(shape).copy())
    raise AssertionError(f"mode {cfg.mode}")


def calib_acts(n: int = 512, seed: int = 7) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.rand(n, generator=g) * 8.2  # pilot edge-1-like range


def step_for(mode: str, seed: int = 7) -> float:
    if mode in ("W1", "W2"):
        return calibrate_W1_step(calib_acts(seed=seed))
    return 0.0


def cfg_of(mode: str, seed: int = 7) -> EncodingConfig:
    return EncodingConfig(mode=mode, scale=step_for(mode, seed))


def build_session(
    scheme: str,
    shards: list[nn.Module],
    a0: torch.Tensor,
    modes: list[str] | None = None,
    seed: int = 7,
    pin_output: bool = False,
) -> Session:
    """Honest session build: keys, pinned shapes, REAL μ specs, registered input
    (and optionally output) digests. The pinned output comes from the
    wire-faithful reference execution (NOT a float dry pass)."""
    N = len(shards)
    torch.manual_seed(seed)
    modes = modes or ["W0"] * (N + 1)
    cfgs = [cfg_of(m, seed) for m in modes]
    with torch.no_grad():
        honest_out, shapes = reference_execute(shards, a0, cfgs)
    mu_specs = [
        mu_spec_for_shard(shards[i], CODE_DIGEST, cfgs[i], cfgs[i + 1]) for i in range(N)
    ]
    sess = Session(
        sid=digest(f"sid-{seed}-{scheme}".encode()),
        route_id=digest(f"route-{seed}".encode()),
        scheme=scheme,
        node_ids=[f"node{i + 1}" for i in range(N)],
        hop_keys={f"node{i + 1}": gen_key() for i in range(N)},
        edge_cfgs=cfgs,
        edge_shapes=shapes,
        mu_specs=mu_specs,
        registered_input_digest=wire_digest(cfgs[0], wire_bytes(cfgs[0], a0), shapes[0]),
        registered_output_digest=(
            encode_digest(cfgs[N], honest_out, shapes[N]) if pin_output else None
        ),
    )
    return sess


def default_input(shape=(16,)) -> torch.Tensor:
    g = torch.Generator().manual_seed(11)
    return torch.rand(shape, generator=g) * 4.0


RESULTS: list[dict] = []

_OLD_VERIFY = None


def old_verify():
    """Execute the ARCHIVED pre-B0 verifier (attic snapshot) and return it —
    before/after columns record what it ACTUALLY did, never a claimed memory."""
    global _OLD_VERIFY
    if _OLD_VERIFY is None:
        src = (ROOT / "spac" / "protocol" / "attic" / "pre_b0" / "chain.py").read_text()
        ns = {"ProofBundle": ProofBundle, "Session": Session, "frame": frame,
              "tag_ok": tag_ok, "digest": digest, "HopProof": HopProof}
        exec(src[src.index("def verify("):], ns)  # noqa: S102 - archived reference
        _OLD_VERIFY = ns["verify"]
    return _OLD_VERIFY


from spac.protocol.chain import HopProof, ProofBundle  # noqa: E402


def old_verdict(b, s) -> str:
    try:
        ok, r = old_verify()(b, s)
        return f"old: {'accept' if ok else 'reject'} ({r[:40]})"
    except Exception as e:  # noqa: BLE001
        return f"old: raise {type(e).__name__}"


def record(family: str, case: str, kind: str, got_kind: str, reason: str,
           expect_sub: str = "", before: str | None = None, note: str = "") -> bool:
    """kind/got_kind ∈ {accept, reject, raise} — the three-way verdict."""
    matched = expect_sub.lower() in reason.lower() if expect_sub else True
    passed = got_kind == kind and matched
    RESULTS.append({
        "family": family, "case": case, "expected": kind,
        "got": got_kind, "reason": reason, "expected_reason_substring": expect_sub,
        "pass": bool(passed), "pre_b0_actual": before, "note": note,
    })
    return passed


def try_verify(b, s, payload=None) -> tuple[str, str]:
    try:
        ok, r = verify(b, s, payload)
        return ("accept" if ok else "reject"), r
    except Exception as e:  # noqa: BLE001
        return "raise", f"{type(e).__name__}: {e}"


def main() -> int:
    torch.manual_seed(0)
    idn, aff = nn.Identity(), Affine(2.0)

    def chain(sch, sess, shards, a0, **kw):
        return run_chain(sch, sess, shards, a0, **kw)

    # ---------------- F1 实际输入 vs 声明摘要 ----------------
    a0 = default_input()
    sess = build_session("f2", [idn, aff], a0)
    b, _, y_payload = chain("f2", sess, [idn, aff], a0)
    record("F1-input-truth", "1a honest accept", "accept", *try_verify(b, sess, y_payload),
           "accepted")

    a0x = default_input() * 1.5
    sess_b = build_session("f2", [idn, aff], a0)
    b2, _, y2 = chain("f2", sess_b, [idn, aff], a0x)
    record("F1-input-truth", "1b honest chain on unregistered input", "reject",
           *try_verify(b2, sess_b, y2), "first hop input")

    b3, _, y3 = chain("f2", sess, [idn, aff], a0x)
    b3.proofs[0].u = sess.registered_input_digest  # submitter forges declaration, no re-sign
    record("F1-input-truth", "1c declared-digest override without re-sign", "reject",
           *try_verify(b3, sess, y3), "hmac fail")

    sess_w1 = build_session("f2", [idn, aff], a0, modes=["W1", "W0", "W1"])
    b4, _, y4 = chain("f2", sess_w1, [idn, aff], a0)
    record("F1-input-truth", "1d W1 first-edge pinned input accept", "accept",
           *try_verify(b4, sess_w1, y4), "accepted")

    # 1e (round-1): W1 first edge + pin_output=True — the float-dry-pass pinning
    # bug rejected honest chains; the wire-faithful reference fixes it.
    sess_w1p = build_session("f2", [idn, aff], a0, modes=["W1", "W0", "W0"], pin_output=True)
    b4p, _, y4p = chain("f2", sess_w1p, [idn, aff], a0)
    record("F1-input-truth", "1e W1 first edge + pinned output honest accept", "accept",
           *try_verify(b4p, sess_w1p, y4p), "accepted",
           before="round-1 bug: float pass-through pinning rejected this honest chain",
           note="regression case for the wire-faithful reference execution")

    # ---------------- F2 元信息篡改 + μ 绑定差分（round-1 强化） ----------------
    b5, _, _ = chain("f2", sess, [idn, aff], a0)
    b5.proofs[0].mu = b5.proofs[1].mu  # splice hop-2's mu into hop 1
    record("F2-metadata", "2a mu spliced from another hop", "reject",
           *try_verify(b5, sess, y_payload), "unregistered measurement",
           before=old_verdict(b5, sess))

    # 2b μ-binding differential: param / buffer / code digest / step / mode each
    # MUST change mu_spec_for_shard (round-1: fixed-string μ mutation was
    # gate-invisible; buffer omission was gate-invisible).
    base = BufferedScale(2.0, 0.0)
    cfg_in, cfg_out = cfg_of("W0"), cfg_of("W1")
    mu0 = mu_spec_for_shard(base, CODE_DIGEST, cfg_in, cfg_out)
    mod_param = BufferedScale(3.0, 0.0)
    mu_param = mu_spec_for_shard(mod_param, CODE_DIGEST, cfg_in, cfg_out)
    record("F2-metadata", "2b1 μ differential: parameter change", "accept",
           "accept" if mu_param != mu0 else "reject",
           "changed" if mu_param != mu0 else "unchanged!",
           note="property: param change must change μ")
    mod_buf = BufferedScale(2.0, 0.0)
    with torch.no_grad():
        mod_buf.running_bias.fill_(1.5)
    mu_buf = mu_spec_for_shard(mod_buf, CODE_DIGEST, cfg_in, cfg_out)
    record("F2-metadata", "2b2 μ differential: BUFFER change (BN-style state)", "accept",
           "accept" if mu_buf != mu0 else "reject",
           "changed" if mu_buf != mu0 else "unchanged!",
           before="round-1 gap: named_parameters() only — buffer change left μ invariant",
           note="the BatchNorm running-stat binding gap, closed")
    mu_code = mu_spec_for_shard(base, digest(b"other-code"), cfg_in, cfg_out)
    record("F2-metadata", "2b3 μ differential: code digest change", "accept",
           "accept" if mu_code != mu0 else "reject",
           "changed" if mu_code != mu0 else "unchanged!")
    cfg_step2 = EncodingConfig(mode="W1", scale=cfg_out.scale * 1.01)
    mu_step = mu_spec_for_shard(base, CODE_DIGEST, cfg_in, cfg_step2)
    record("F2-metadata", "2b4 μ differential: quant step change", "accept",
           "accept" if mu_step != mu0 else "reject",
           "changed" if mu_step != mu0 else "unchanged!")
    mu_mode = mu_spec_for_shard(base, CODE_DIGEST, cfg_in,
                                EncodingConfig(mode="W2", scale=cfg_out.scale))
    record("F2-metadata", "2b5 μ differential: mode change (same step)", "accept",
           "accept" if mu_mode != mu0 else "reject",
           "changed" if mu_mode != mu0 else "unchanged!",
           note="W1 vs W2 same-step configs differ by mode in the header (R-Wire)")

    t = torch.arange(0, 8).float()
    d1 = encode_digest(cfg_of("W1"), t.reshape(2, 4))
    d2 = encode_digest(cfg_of("W1"), t.reshape(8))
    record("F2-metadata", "2c shape-bound digest (same elements, different shape)", "accept",
           "accept" if d1 != d2 else "reject",
           "shape-bound" if d1 != d2 else "collision!",
           note="property: digests must differ")

    try:
        encode_W1(torch.tensor([float("nan"), 1.0]), step_for("W1"))
        raised = False
        err = "no-raise"
    except ValueError:
        raised, err = True, "non-finite"
    record("F2-metadata", "2d non-finite input gate (encode side)", "raise",
           "raise" if raised else "accept", err,
           note="property: encode_W1 must raise ValueError on NaN/Inf")

    # 2d2 (round-1): NaN injected into a W0 WIRE payload — receiver rejects at
    # parse, before any compute (run_chain raises; classified, no crash).
    def nan_inject(name, payload):
        if name != "wire_into_2":
            return payload
        arr = bytearray(payload)
        struct_nan = float("nan")
        import struct as _struct
        arr[0:4] = _struct.pack("<f", struct_nan)
        return bytes(arr)

    try:
        chain("f2", sess, [idn, aff], a0, tamper=nan_inject)
        got, err = "accept", "no-raise"
    except ValueError as e:
        got, err = "raise", str(e)
    record("F2-metadata", "2d2 non-finite on W0 wire (receiver-side gate)", "raise",
           got, err, "non-finite",
           note="receiver rejects NaN before computing (round-1 gap: parse allowed NaN)")

    # 2e2 (round-1): malformed EncodingConfig values rejected (closed vocabulary)
    for j, bad in enumerate([
        dict(mode="W9"), dict(qdtype="int16"), dict(granularity="a|b"),
    ]):
        try:
            EncodingConfig(**{**dict(mode="W1", scale=0.1), **bad})
            got, err = "accept", "no-raise"
        except ValueError:
            got, err = "raise", "unsupported"
        record("F2-metadata", f"2e{chr(97 + j)} malformed config {bad} rejected", "raise",
               got, err, "unsupported",
               note="closed field vocabulary — spec_bytes '|' join stays unambiguous")

    big = calib_acts() * 50  # far beyond calibration range
    codes = np.frombuffer(encode_W1(big, step_for("W1")), dtype=np.int8).astype(np.int32)
    record("F2-metadata", "2e overflow saturates at +127 without error", "accept",
           "accept" if bool(codes.max() == 127) else "reject",
           f"max code {int(codes.max())}",
           note="symmetric clip [-127,127]")
    neg = -calib_acts() * 50
    ncodes = np.frombuffer(encode_W1(neg, step_for("W1")), dtype=np.int8).astype(np.int32)
    record("F2-metadata", "2f negative overflow saturates at -127 (symmetric)", "accept",
           "accept" if bool(ncodes.min() == -127) else "reject",
           f"min code {int(ncodes.min())}",
           before="round-1 gap: clip was [-128,127] — asymmetric vs frozen contract")

    # ---------------- F3 跨版本 / 跨会话 ----------------
    sessA = build_session("f2", [idn, aff], a0, seed=1)
    sessB = build_session("f2", [idn, aff], a0, seed=2)
    bA, _, yA = chain("f2", sessA, [idn, aff], a0)
    record("F3-session", "3a bundle of session A vs registry B", "reject",
           *try_verify(bA, sessB, yA), "")

    b7, _, _ = chain("f2", sessA, [idn, aff], a0)
    bB, _, _ = chain("f2", sessB, [idn, aff], a0)
    b7.proofs[1] = bB.proofs[1]  # splice a foreign hop proof
    record("F3-session", "3b cross-session proof splice (foreign mu route)", "reject",
           *try_verify(b7, sessA, yA), "unregistered measurement",
           before=old_verdict(b7, sessA))

    b8, _, _ = chain("f2", sessA, [idn, aff], a0)
    b8.route_id = sessB.route_id
    record("F3-session", "3c route_id mismatch", "reject",
           *try_verify(b8, sessA, yA), "route")

    record("F3-session", "3d old-run vs new-registry replay (same class as 3a)", "reject",
           *try_verify(bA, sessB, yA), "",
           note="HONEST relabel (round-1): duplicates 3a's registry mismatch — there is "
                "no independent expiry mechanism in this protocol version; no '有效期' claim")

    # ---------------- F4 W1/W2 首输入 codec 等价门禁 + 接收端计算取证 ----------------
    for j, m0 in enumerate(["W0", "W1", "W2"]):
        modes = [m0, "W1", "W0"]
        sink: list = []
        wrapped = [CaptureWrap(idn, sink), CaptureWrap(aff, sink)]
        s = build_session("f2", wrapped, a0, modes=modes)
        # round-2 review: build_session's reference execution ALSO ran the
        # wrapped shards and wrote records into the sink — reading sink[i]
        # compared the REFERENCE records against a reference expectation
        # (self-attestation). Drop them: only the FORMAL run's records count,
        # and the record count itself is asserted (a leak fails loudly).
        sink.clear()
        bb, _, yb = chain("f2", s, wrapped, a0)
        assert len(sink) == len(wrapped), (
            f"capture count {len(sink)} != N — reference-execution leak into the sink")
        record("F4-first-codec", f"4{'abc'[j]} first-edge {m0} honest accept", "accept",
               *try_verify(bb, s, yb), "accepted")
        # receiver-compute check: the shard's ACTUAL input must equal the
        # INLINE formula's decode of the edge payload (round-2: the formula
        # lives in this file, so a mutation of the shared recv_tensor — or of
        # the shared decode AND its reference callers — cannot make both sides
        # move together; the r1 "dequant×2" mutation breaks the equality).
        x_ref = a0
        ok_all = True
        detail = []
        for i, w in enumerate(wrapped):
            exp = recv_tensor_independent(s.edge_cfgs[i], wire_bytes(s.edge_cfgs[i], x_ref),
                                          s.edge_shapes[i])
            got_in = sink[i]
            same = torch.equal(got_in, exp)
            ok_all = ok_all and same
            detail.append(f"hop{i + 1}:{'==' if same else '!='}")
            x_ref = w.inner(exp)  # independent recompute of the produced object
        record("F4-first-codec", f"4{'abc'[j]}-recv first-edge {m0} computes on decoded wire",
               "accept", "accept" if ok_all else "reject",
               "; ".join(detail),
               note="r2: sink cleared + count asserted + inline decode formula — "
                    "no longer self-attestation")

    # ---------------- F5 边 codec 语义 ----------------
    shards5 = [idn, aff, idn]
    s5 = build_session("f2", shards5, a0, modes=["W1", "W2", "W1", "W0"])
    b9, _, y9 = chain("f2", s5, shards5, a0)
    record("F5-edge-codec", "5a mixed edge codecs honest accept", "accept",
           *try_verify(b9, s5, y9), "accepted")

    # 5b (round-1 fix): v minted with the INPUT-edge codec, re-signed — using
    # THAT run's own acts[2] (not a separate float pass-through object).
    b10, acts10, _ = chain("f2", s5, shards5, a0)
    produced2 = acts10[2]  # hop-2's actual produced tensor from THIS run
    p = b10.proofs[1]
    p.v = encode_digest(s5.edge_cfgs[1], produced2, tuple(produced2.shape))  # input-edge codec
    m2 = frame(s5.sid, s5.route_id, str(p.i).encode(), p.node_id.encode(), p.mu, p.u, p.v,
               b10.proofs[0].t)  # F2 hop-2 ctx = t_1
    p.t = tag(s5.hop_keys[p.node_id], m2)
    p3 = b10.proofs[2]  # F2 binds t_{i-1}: changing hop-2's tag cascades — re-sign hop 3
    m3 = frame(s5.sid, s5.route_id, str(p3.i).encode(), p3.node_id.encode(), p3.mu, p3.u,
               p3.v, p.t)
    p3.t = tag(s5.hop_keys[p3.node_id], m3)
    record("F5-edge-codec", "5b v minted with input-edge codec (re-signed, same-run object)",
           "reject", *try_verify(b10, s5, y9), "continuity break",
           before="round-1 note: prior 5b used a float pass-through oracle object — "
                  "reproduced the rejection for the wrong reason",
           note="positive control for the correct codec: see 5b-ctl")
    # 5b-ctl: same re-sign machinery but the CORRECT output codec → must accept
    # (isolates the codec as the only difference).
    b10c, acts10c, y10c = chain("f2", s5, shards5, a0)
    pc = b10c.proofs[1]
    pc.v = encode_digest(s5.edge_cfgs[2], acts10c[2], tuple(acts10c[2].shape))  # correct
    mc = frame(s5.sid, s5.route_id, str(pc.i).encode(), pc.node_id.encode(), pc.mu, pc.u,
               pc.v, b10c.proofs[0].t)
    pc.t = tag(s5.hop_keys[pc.node_id], mc)
    p3c = b10c.proofs[2]
    m3c = frame(s5.sid, s5.route_id, str(p3c.i).encode(), p3c.node_id.encode(), p3c.mu,
                p3c.u, p3c.v, pc.t)
    p3c.t = tag(s5.hop_keys[p3c.node_id], m3c)
    record("F5-edge-codec", "5b-ctl same re-sign with CORRECT output codec (accept)", "accept",
           *try_verify(b10c, s5, y10c), "accepted",
           note="differential pair with 5b: only the codec differs")

    b11, _, _ = chain("f2", s5, shards5, a0)
    b11.proofs[1].v = digest(b"tamper")
    record("F5-edge-codec", "5c post-hoc v edit", "reject",
           *try_verify(b11, s5, y9), "hmac fail")

    def flip_byte(payload: bytes) -> bytes:
        b_ = bytearray(payload)
        b_[0] ^= 0x01
        return bytes(b_)

    b12, _, _ = chain("f2", s5, shards5, a0,
                      tamper=lambda n, pl: flip_byte(pl) if n == "wire_into_3" else pl)
    record("F5-edge-codec", "5d wire tamper into hop 3, honest receiver", "reject",
           *try_verify(b12, s5, y9), "continuity break")

    # ---------------- F6 C19 回归：u=prev_v 捷径差分 ----------------
    s6 = build_session("f2", [idn, aff], a0, modes=["W0", "W0", "W0"])
    b13, _, y13 = chain("f2", s6, [idn, aff], a0,
                        tamper=lambda n, pl: flip_byte(pl) if n == "wire_into_2" else pl)
    record("F6-c19-shortcut", "6a T1: wire tamper, honest u minting", "reject",
           *try_verify(b13, s6, y13), "continuity break")

    received_into_2: list = []

    def tap_and_flip(name, payload):
        if name == "wire_into_2":
            out = flip_byte(payload)
            # capture the bytes the hop ACTUALLY received (post-tamper —
            # capturing pre-tamper bytes would trivially equal the sender's v
            # for W0 and prove nothing)
            received_into_2.append(out)
            return out
        return payload

    def shortcut(bundle, proof, prev_ctx):
        if proof.i >= 2 and bundle.proofs:
            proof.u = bundle.proofs[-1].v  # contract-forbidden shortcut
            m = frame(s6.sid, s6.route_id, str(proof.i).encode(), proof.node_id.encode(),
                      proof.mu, proof.u, proof.v, prev_ctx)
            proof.t = tag(s6.hop_keys[proof.node_id], m)

    b14, _, y14 = chain("f2", s6, [idn, aff], a0, tamper=tap_and_flip, proof_hook=shortcut)
    k14, r14 = try_verify(b14, s6, y14)
    record("F6-c19-shortcut", "6b T5: wire tamper + u=prev_v shortcut", "accept", k14, r14,
           "accepted",
           note="KNOWN Verify boundary (PPA≠CCV class) — see 6b-wire below for the "
                "contract-level detection")
    # 6b-wire (round-1 hardening): independently digest the ACTUALLY received
    # wire bytes and assert the shortcut-submitted u does NOT match them — the
    # shortcut implementation fails the "u = encode of actually received object"
    # contract, established HERE, not deferred to B1.
    recv_digest = wire_digest(s6.edge_cfgs[1], received_into_2[0], s6.edge_shapes[1])
    shortcut_u = b14.proofs[1].u
    contract_ok = recv_digest != shortcut_u  # True ⇒ shortcut u ≠ received digest ⇒ violation
    record("F6-c19-shortcut", "6b-wire received-bytes digest != shortcut u (contract check)",
           "accept", "accept" if contract_ok else "reject",
           "violated" if contract_ok else "u matched (unexpected!)",
           note="independent wire capture: the shortcut-u implementation is CONTRACT-DEFICIENT "
                "(合同不合格) — Verify cannot see it, B1 Judge + this wire assertion can")

    b15, _, y15 = chain("f2", s6, [idn, aff], a0, proof_hook=shortcut)
    record("F6-c19-shortcut", "6c shortcut without tamper (indistinguishable)", "accept",
           *try_verify(b15, s6, y15), "accepted",
           note="structurally identical to honest run; documents boundary")

    # ---------------- F7 Verify 合同负例族 ----------------
    shards3 = [idn, aff, idn]
    s7 = build_session("s", shards3, a0)
    b16, _, y16 = chain("s", s7, shards3, a0)
    record("F7-verify-contract", "7a0 scheme-S honest accept", "accept",
           *try_verify(b16, s7, y16), "accepted")

    b17, _, _ = chain("s", s7, shards3, a0)
    b17.proofs = b17.proofs[:1]
    record("F7-verify-contract", "7a missing node proofs (N=3, submit 1)", "reject",
           *try_verify(b17, s7, y16), "hop count",
           before=old_verdict(b17, s7),
           note="HONEST before-column (round-1): the archived verifier ALSO rejected this "
                "by hop count — the pre-B0 gap lived in the pc4 judge, not in verify")

    b18, _, _ = chain("s", s7, shards3, a0)
    b18.proofs.pop(1)
    record("F7-verify-contract", "7b missing middle proof", "reject",
           *try_verify(b18, s7, y16), "hop count",
           before=old_verdict(b18, s7))

    # 7c (round-1 fix): foreign mu at hop 2, correctly re-signed AND the full
    # successor z-chain recomputed — only the μ registration check can fire.
    b19, _, _ = chain("s", s7, shards3, a0)
    p = b19.proofs[1]
    p.mu = digest(b"foreign-mu")
    z1 = digest(s7.z0 + b19.proofs[0].t)
    m1 = frame(s7.sid, s7.route_id, b"2", p.node_id.encode(), p.mu, p.u, p.v, z1)
    p.t = tag(s7.hop_keys[p.node_id], m1)
    p.z = digest(z1 + p.t)
    p3 = b19.proofs[2]
    m3s = frame(s7.sid, s7.route_id, str(p3.i).encode(), p3.node_id.encode(), p3.mu,
                p3.u, p3.v, p.z)
    p3.t = tag(s7.hop_keys[p3.node_id], m3s)
    p3.z = digest(p.z + p3.t)
    record("F7-verify-contract", "7c unregistered mu (foreign spec, successor chain re-signed)",
           "reject", *try_verify(b19, s7, y16), "unregistered measurement",
           before=old_verdict(b19, s7),
           note="successors re-signed: the μ check is isolated — removing it WOULD accept")

    b20, _, _ = chain("s", s7, shards3, a0)
    p = b20.proofs[0]
    p.i = 999
    m0v = frame(s7.sid, s7.route_id, b"999", p.node_id.encode(), p.mu, p.u, p.v, s7.z0)
    p.t = tag(s7.hop_keys[p.node_id], m0v)
    p.z = digest(s7.z0 + p.t)  # r2: self-consistent z (like 7c) …
    p2 = b20.proofs[1]
    m2v = frame(s7.sid, s7.route_id, b"2", p2.node_id.encode(), p2.mu, p2.u, p2.v, p.z)
    p2.t = tag(s7.hop_keys[p2.node_id], m2v)
    p2.z = digest(p.z + p2.t)
    p3 = b20.proofs[2]
    m3v = frame(s7.sid, s7.route_id, b"3", p3.node_id.encode(), p3.mu, p3.u, p3.v, p2.z)
    p3.t = tag(s7.hop_keys[p3.node_id], m3v)
    p3.z = digest(p2.z + p3.t)
    # … and the full successor chain re-signed, so ONLY the position check can
    # fire (r2 review: the r1 version left a stale z — removing the position
    # check would have failed at chain-state instead of accepting).
    record("F7-verify-contract", "7d position 999 (re-signed, z-chain completed)", "reject",
           *try_verify(b20, s7, y16), "position",
           before=old_verdict(b20, s7),
           note="isolates the position check: removing it WOULD accept")

    b21, _, _ = chain("s", s7, shards3, a0)
    b21.final_output_digest = None
    record("F7-verify-contract", "7e missing final output declaration", "reject",
           *try_verify(b21, s7, y16), "missing final output",
           before=old_verdict(b21, s7))

    b22, _, _ = chain("s", s7, shards3, a0)
    b22.proofs[2].z = digest(b"corrupt-z")
    record("F7-verify-contract", "7f corrupted S chain state z_3", "reject",
           *try_verify(b22, s7, y16), "chain state",
           before=old_verdict(b22, s7))

    s7f2 = build_session("f2", shards3, a0)
    b23, _, y23 = chain("f2", s7f2, shards3, a0)
    b23.scheme = "plain"
    record("F7-verify-contract", "7g scheme='plain' escape on f2 session", "reject",
           *try_verify(b23, s7f2, y23), "scheme mismatch",
           before=old_verdict(b23, s7f2),
           note="the archived verifier ACCEPTED this (locally reproduced full bypass)")

    b24, _, _ = chain("f2", s7f2, shards3, a0)
    b24.scheme = "s"
    record("F7-verify-contract", "7h scheme confusion f1/s vs f2 session", "reject",
           *try_verify(b24, s7f2, y23), "scheme mismatch")

    # 7i (round-1 CRITICAL fix): swap the DELIVERED payload, proofs untouched —
    # the declaration-only comparison passed this; the delivered-payload check
    # must reject.
    b25, _, y25 = chain("f2", s7f2, shards3, a0)
    y_swapped = wire_bytes(s7f2.edge_cfgs[-1], torch.full_like(acts_of(y25, s7f2), 999.0))
    record("F7-verify-contract", "7i delivered output swapped (client handed different y)",
           "reject", *try_verify(b25, s7f2, y_swapped), "delivered final output",
           before="round-1 CRITICAL: declaration-to-declaration comparison accepted this",
           note="the client-side payload closes R-Verify④")

    # 7p–7s (round-2 review): the DELIVERED PAYLOAD FORMAT gate — wire_digest's
    # W0/W1 path digests raw bytes, so a truncated, NaN, wrong-type, or
    # −128-code payload used to reach the digest layer unvalidated.
    b25b, _, y25b = chain("f2", s7f2, shards3, a0)
    record("F7-verify-contract", "7p delivered payload truncated (2 of 64 bytes)", "reject",
           *try_verify(b25b, s7f2, y25b[:2]), "delivered final output rejected",
           note="r2: format gate before digesting — length checked first")
    y_nan = np.frombuffer(y25b, dtype="<f4").copy()
    y_nan[0] = np.nan
    record("F7-verify-contract", "7q delivered payload contains NaN (right length)", "reject",
           *try_verify(b25b, s7f2, y_nan.tobytes()), "delivered final output rejected",
           note="r2: non-finite payload rejected before digesting")
    record("F7-verify-contract", "7r delivered payload is an int (wrong type)", "reject",
           *try_verify(b25b, s7f2, 512), "delivered final output rejected",
           before="r2 gap: bytes(512) fabricated 512 zero bytes — implicit coercion",
           note="type gate: no implicit bytes() coercion of non-bytes payloads")
    s7w1 = build_session("f2", shards3, a0, modes=["W0", "W0", "W0", "W1"])
    b26w, _, y26w = chain("f2", s7w1, shards3, a0)
    y_m128 = bytearray(y26w)
    y_m128[0] = 0x80  # int8 −128: never emitted by the symmetric encoder
    record("F7-verify-contract", "7s W1 delivered payload uses the unused −128 code", "reject",
           *try_verify(b26w, s7w1, bytes(y_m128)), "delivered final output rejected",
           note="r2: −128 is outside the encoder's [−127,127] output — rejected on sight")
    b_none = ProofBundle(scheme="f2", sid=s7f2.sid, route_id=s7f2.route_id,
                         proofs=[None, None, None])  # type: ignore[list-item]
    b_none.final_output_digest = b25b.proofs[-1].v
    record("F7-verify-contract", "7t proofs list contains None objects", "reject",
           *try_verify(b_none, s7f2, y25b), "malformed: hop 1 proof object",
           before="r2 gap: attribute access on None raised AttributeError, not a verdict",
           note="proof-object type gate before any field reads")

    # 7i2: declaration tamper alone also rejects (both layers of ④)
    b25b, _, _ = chain("f2", s7f2, shards3, a0,
                       output_digest_hook=lambda v: digest(b"other-y"))
    record("F7-verify-contract", "7i2 output declaration tampered", "reject",
           *try_verify(b25b, s7f2, y23), "final output digest")

    # 7m (round-1): malformed tag TYPES — classified rejection, never a crash
    for j, bad_t in enumerate([17, "x" * 32]):
        bm, _, _ = chain("f2", s7f2, shards3, a0)
        bm.proofs[1].t = bad_t
        record("F7-verify-contract", f"7m{j + 1} malformed tag type {type(bad_t).__name__}",
               "reject", *try_verify(bm, s7f2, y23), "malformed",
               before="round-1 gap: TypeError crash instead of classified rejection")

    # 7n (round-1): missing final_payload → fail-closed
    bn, _, _ = chain("f2", s7f2, shards3, a0)
    record("F7-verify-contract", "7n verify without delivered payload (fail-closed)", "reject",
           *try_verify(bn, s7f2, None), "missing delivered final output",
           note="R-Verify④(b): the delivered payload is required input")

    s7p = build_session("f2", shards3, a0, pin_output=True)

    def bump_tensor(t):
        t = t.clone()
        t[0] += 1.0  # tamper the produced object itself (out_of hooks see tensors)
        return t

    b26, _, y26 = chain("f2", s7p, shards3, a0,
                        tamper=lambda n, obj: bump_tensor(obj) if n == "out_of_3" else obj)
    record("F7-verify-contract", "7j tampered final output vs pinned registry", "reject",
           *try_verify(b26, s7p, y26), "final output")

    b27, _, _ = chain("f2", s7f2, shards3, a0)
    b27.proofs[1].u = b"short"
    record("F7-verify-contract", "7k malformed u length", "reject",
           *try_verify(b27, s7f2, y23), "malformed")

    # 7l (round-1): last hop produces the WRONG SHAPE (4,4) vs pinned (16,) —
    # run_chain's pinned-shape contract raises (execution side).
    try:
        chain("f2", s7f2, [idn, aff, Reshape43()], a0)
        got, err = "accept", "no-raise"
    except ValueError as e:
        got, err = "raise", "pinned" if "pinned" in str(e) else str(e)[:40]
    record("F7-verify-contract", "7l last hop wrong-shape output vs pinned shape", "raise",
           got, err, "pinned",
           note="execution-side shape contract; receiver-side length gates reject "
                "mismatched payloads at parse")

    # 7o (round-1): extra shards for the session — no silent drop
    try:
        chain("f2", s7f2, [idn, aff, idn, idn], a0)
        got, err = "accept", "no-raise"
    except ValueError as e:
        got, err = "raise", "shards" if "shards" in str(e) else str(e)[:40]
    record("F7-verify-contract", "7o extra shard for 3-node session (no silent drop)",
           "raise", got, err, "shards",
           before="round-1 gap: zip truncation silently dropped the 4th shard")

    # ---------------- F8 量化自检族（round-1: 对称端点 + 双指标 + ties） ----------------
    step = step_for("W1")
    rep = quant_sanity(cfg_of("W1"), calib_acts())
    record("F8-quant-selfcheck", "8a code-domain utilization > 2 distinct codes", "accept",
           "accept" if rep["utilization"] > 2 else "reject",
           f"utilization={rep['utilization']}",
           before="pre-B0: codes collapsed to {0,1} (locally reproduced)",
           note=f"report={rep}")
    in_range = quant_sanity(cfg_of("W1"), calib_acts())
    record("F8-quant-selfcheck", "8b in-range batch: clip_frac ~0, endpoints sparse",
           "accept",
           "accept" if in_range["clip_frac"] < 0.001 else "reject",
           f"clip_frac={in_range['clip_frac']:.4f}; endpoint_frac={in_range['endpoint_frac']:.4f}",
           note="round-1: endpoint occupancy and actual clip rate are SEPARATE metrics "
                "(old sat_frac conflated them — [-127,127] step-1 data reported sat=1.0)")
    over = quant_sanity(cfg_of("W1"), calib_acts() * 50)
    record("F8-quant-selfcheck", "8b2 out-of-range batch: clip_frac > 0.9", "accept",
           "accept" if over["clip_frac"] > 0.9 else "reject",
           f"clip_frac={over['clip_frac']:.4f}",
           note="actual clipping (pre-clip |q|>127), not endpoint occupancy")
    record("F8-quant-selfcheck", "8c roundtrip encode(dequant(q))==q on batch", "accept",
           "accept" if rep["roundtrip"] == 1.0 else "reject",
           f"roundtrip={rep['roundtrip']}",
           note="continuity does not depend on this (payload-byte digests); C5 re-encode does")
    r_absmax = calib_acts().abs().max().item()
    q_at_absmax = int(np.frombuffer(encode_W1(torch.tensor([r_absmax]), step), dtype=np.int8)[0])
    record("F8-quant-selfcheck", "8d step semantics: +absmax maps to code 127", "accept",
           "accept" if q_at_absmax == 127 else "reject", f"code(absmax)={q_at_absmax}",
           before="pre-B0: absmax mapped to code 1 (divided by range, not step)")
    q_at_neg = int(np.frombuffer(encode_W1(torch.tensor([-r_absmax]), step), dtype=np.int8)[0])
    record("F8-quant-selfcheck", "8d2 −absmax maps to code −127 (symmetric)", "accept",
           "accept" if q_at_neg == -127 else "reject", f"code(−absmax)={q_at_neg}",
           note="r2 honesty fix: the archived encoder ALSO gave −127 here (−absmax/Δ=−127 "
                "needs no clip) — the asymmetric gap is negative OVERFLOW, see 8d3")
    q_over = int(np.frombuffer(encode_W1(torch.tensor([-2.0 * r_absmax]), step),
                               dtype=np.int8)[0])
    record("F8-quant-selfcheck", "8d3 negative overflow clamps to −127 (not −128)", "accept",
           "accept" if q_over == -127 else "reject", f"code(−2·absmax)={q_over}",
           before="pre-B0 asymmetric clip [-128,127] produced −128 here")
    # ties-to-even at half-integer multiples of Δ (step=1.0 so the tie points
    # are exact in IEEE — a calibrated step makes fl(1.5Δ)/Δ land ε off the
    # tie and the case would test float luck, not the rounding rule)
    half = torch.tensor([0.5, 1.5, 2.5, -0.5])
    q_ties = np.frombuffer(encode_W1(half, 1.0), dtype=np.int8).astype(int)
    ties_ok = q_ties.tolist() == [0, 2, 2, 0]  # RTN ties-to-even: 0.5→0, 1.5→2, 2.5→2
    record("F8-quant-selfcheck", "8e half-integer ties round to even", "accept",
           "accept" if ties_ok else "reject", f"codes={q_ties.tolist()}",
           note="np.rint ties-to-even semantics frozen by contract")
    # r2 review: quant_sanity must handle REAL activation shapes — the r1 body
    # compared a 1-D re-encode against the multi-dim codes array and raised
    # ValueError on (2,3)/(1,2,2,2) inputs.
    for tag8, shp in (("8f", (2, 3)), ("8g", (1, 2, 2, 2))):
        acts_md = torch.arange(int(np.prod(shp)), dtype=torch.float32).reshape(shp) * 0.37 - 1.0
        try:
            r_md = quant_sanity(cfg_of("W1"), acts_md)
            got_md = ("accept" if (r_md["roundtrip"] == 1.0 and r_md["span"] > 0) else "reject")
            err_md = f"roundtrip={r_md['roundtrip']}; span={r_md['span']}"
        except Exception as e:  # noqa: BLE001
            got_md, err_md = "raise", f"{type(e).__name__}: {e}"
        record("F8-quant-selfcheck", f"{tag8} quant_sanity on {shp} activation", "accept",
               got_md, err_md,
               before="r2 gap: 1-D re vs multi-dim codes broadcast ValueError",
               note="codes read from the actual encoder output (1-D)")

    # ---------------- summary ----------------
    n_pass = sum(c["pass"] for c in RESULTS)
    n_all = len(RESULTS)
    by_fam: dict[str, list[dict]] = {}
    for c in RESULTS:
        by_fam.setdefault(c["family"], []).append(c)

    ts = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = ROOT / "refine-logs" / "b0_gate"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": f"b0-gate-{ts}",
        "generated_utc": ts,
        "round": "code-review round-2 fixes applied",
        "families": {k: len(v) for k, v in by_fam.items()},
        "total": n_all,
        "passed": n_pass,
        "failed": n_all - n_pass,
        "cases": RESULTS,
    }

    def _jsonify(o):
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        return str(o)

    (out_dir / f"results-{ts}.json").write_text(json.dumps(payload, indent=2, default=_jsonify))
    (ROOT / "refine-logs" / "b0_gate_results.json").write_text(
        json.dumps(payload, indent=2, default=_jsonify))

    lines = [
        "# B0 Gate — 协议契约与输入真实性门禁（round-2 评审修复后）",
        "",
        f"**Run**: b0-gate-{ts} | 方案覆盖: f2/s（plain 为会话钉扎的参考态） |"
        " 模块: Identity/Affine/BufferedScale（B1 冻结可控模块）",
        "",
        f"**结果: {n_pass}/{n_all} 通过**（三分: accept / reject / raise——**verify 调用与"
        "显式标记的异常路径**逐例捕获分类；其余构造步骤的意外异常按 fail-loud 直接中断套件，"
        "这是有意为之：门禁不应吞掉未预期的崩溃）",
        "",
        "| 族 | 用例 | 预期 | 实际 | 判定 | 修复前行为（attic 实测 / 评审复现） |",
        "|---|---|---|---|---|---|",
    ]
    for c in RESULTS:
        actual = c["got"]
        lines.append(
            f"| {c['family']} | {c['case']} | {c['expected']} | {actual}: {c['reason'][:60]} |"
            f" {'✅' if c['pass'] else '❌'} | {c.get('pre_b0_actual') or '—'} |"
        )
    lines += [
        "",
        "**round-1 评审修复清单落地**: ①交付输出闭包（verify 收 final_payload，7i/7i2/7n）"
        "②malformed 类型门禁（7m/2e*）③对称饱和 [-127,127]（2f/8d2/8d3）+ 端点占用 vs 实际裁剪"
        "双指标（8b/8b2）④μ 含 buffers 长度分帧绑定（2b2）⑤run_chain 前置长度检查 + 钉扎"
        " shape 合同（7l/7o）⑥门禁变异可见性（2b* μ 差分、4*-recv 接收端计算取证、5b 同运"
        "行对象 + 5b-ctl 正对照、7c 后继链重签）⑦三分记录 + attic 实测前后对照（3d 如实"
        "重标）⑧6b-wire 独立线取证：捷径实现判合同不合格。",
        "",
        "**round-2 评审修复清单落地**: ①F4 接收端取证去自证（sink 清空 + 记录数断言 + 测试"
        "文件内联解码公式，4*-recv——参考执行记录与共享实现变异均不再影响判定）②quant_sanity"
        "多维激活修复（codes 取自真实编码器一维输出；8f/8g 二维/四维用例）③交付载荷 FORMAT "
        "门禁（check_wire_payload：类型/长度/非有限/W1 −128 拒绝；7p/7q/7r/7s）④proof 对象"
        "类型门禁（7t）⑤7d 补全 z 链与后继重签（隔离位置检查）⑥8d2 如实描述 + 8d3 负向溢出"
        "真差异用例。Judge 的 ctx 全元组匹配与严格递增子序列判定属 B1 侧修复（judge.py 重写，"
        "对照 C-ord1/C-ord2）。",
        "",
        "**已知边界（正确行为，非失败）**: 6b/6c（T5 捷径——Verify 单独不可见；B0 以独立"
        "线取证判定实现合同不合格，B1 Judge 事件比对检测；差分 6a/6b 证明“编码实际接收对象”"
        "条款 load-bearing）。",
        "",
    ]
    (ROOT / "refine-logs" / "B0_GATE.md").write_text("\n".join(lines))

    print(f"B0 gate: {n_pass}/{n_all} passed")
    for c in RESULTS:
        if not c["pass"]:
            print(f"  FAIL {c['family']} / {c['case']}: expected {c['expected']}"
                  f" ({c['expected_reason_substring']!r}), got {c['got']}: {c['reason']}")
    return 0 if n_pass == n_all else 1


def acts_of(final_payload, sess):
    """Decode the honest final payload into the delivered tensor shape (helper
    for the 7i swap — builds a same-shape payload of 999s)."""
    from spac.protocol.encoding import parse_W0
    if sess.edge_cfgs[-1].mode in ("W0", "W2"):
        return parse_W0(final_payload, sess.edge_shapes[-1])
    q = np.frombuffer(final_payload, dtype=np.int8)
    return torch.from_numpy(q.astype(np.float32).reshape(sess.edge_shapes[-1]) * 0 + 999.0)


class Reshape43(nn.Module):
    """Spec-violating shard: outputs (4,4) where the session pins (16,)."""

    def forward(self, x):
        return x.reshape(4, 4)


if __name__ == "__main__":
    raise SystemExit(main())
