"""SPAC chained proof objects + per-scheme hop logic and verification (B0-fixed).

Message (scheme S, per docs/theory.md):
    m_i = frame(sid, route_id, i, ID_i, mu_i, u_i, v_i, z_{i-1})
    t_i = HMAC_{K_i}(m_i);  z_i = H(z_{i-1} ‖ t_i)

Scheme variants (MINIMAL_PROJECT §5, differing ONLY in the last context field):
    F1: m_i ends after v_i          (no predecessor dependence)
    F2: m_i ends with t_{i-1}       (authenticates predecessor tag)
    S : m_i ends with z_{i-1}       (recursive state)

B0 fixes from research-review 2026-10-06 (see attic/pre_b0/ for the unfixed
snapshot whose defects these close):

R-Verify — the verifier contract:
    ① scheme is pinned by the SESSION registry; `bundle.scheme` is advisory
       metadata that must match — a submitter can no longer downgrade someone
       else's session to "plain" (pre-B0: full bypass, locally reproduced);
    ② strict position: proof slot k must carry i == k and the registered
       node id for that slot (pre-B0: only i ≥ 1);
    ③ registered μ: every hop's μ is recomputed from the session's mu_specs
       and compared (pre-B0: sess.mu_specs was never read by verify);
    ④ final-output binding: verify receives the ACTUAL delivered final wire
       payload (handed by the client channel, never by the submitter's
       bundle), re-derives its digest under the session-registered last-edge
       codec + pinned shape, and requires equality with the last hop's
       authenticated v. The bundle's final_output_digest field is an advisory
       declaration that must also match (pre-B0: no output binding at all;
       round-1 review: the interim fix only compared declaration to
       declaration — a swapped y with an untouched bundle still passed);
    ⑤ scheme-S terminal state: per-hop z_i is checked against the recomputed
       chain (pre-B0: z fields were never validated);
    ⑥ malformed-input gate: field types/lengths checked before any HMAC.

R-Wire — the transport: each edge puts `wire_bytes` on the wire (W1 sends
int8 codes and the receiver computes on the DEQUANTIZED tensor; W2 sends
floats and authenticates the lossy encode). The receiver mints u from the
payload bytes it actually received (wire_digest), never from the sender's v.

Verify NEVER reads attack metadata, expected outcomes, or event logs — it sees
only the proof bundle + session registry. Judge (separate) does ground truth.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Sequence

from .crypto import TAG_LEN, digest, frame, tag, tag_ok
from .encoding import (
    EncodingConfig,
    check_wire_payload,
    encode_digest,
    recv_tensor,
    wire_bytes,
    wire_digest,
)

SCHEMES = ("plain", "f1", "f2", "s")
Z0 = digest(b"spac-genesis")  # documented genesis constant
DL = 32                       # digest length (SHA-256)


@dataclass(frozen=True)
class MintEvent:
    """One tag minting by an honest node — the Judge's ground-truth atom.

    Events are bound to (sid, i, u, v, ctx) per the P-C4 structural
    conclusion: a proof's participation claim is TRUE iff an honest node
    actually minted a tag over exactly these five values in this session.
    `seq` is the global mint order in the frozen log. `kind` distinguishes
    fresh mints from bookkeeping records (cache returns create NO event).
    """

    sid: bytes
    i: int
    node_id: str
    u: bytes
    v: bytes
    ctx: bytes
    seq: int
    kind: str = "mint"


@dataclass
class Session:
    sid: bytes
    route_id: bytes
    scheme: str                          # R-Verify①: pinned by the registry, not by bundles
    node_ids: list[str]
    hop_keys: dict[str, bytes]           # ID_i -> HMAC key (never archived)
    edge_cfgs: list[EncodingConfig]      # edge i codec (a_i); edges 0..N — input, N-1 intermediates, output
    edge_shapes: list[tuple[int, ...]]   # pinned shapes of a_0..a_N (bound into every digest header)
    mu_specs: list[bytes]                # REAL binding: E_θ(θ_i) ‖ h_code ‖ q_i (see mu_spec_for_shard)
    registered_input_digest: bytes       # session-pinned digest of a_0 (wire_digest under edge-0 cfg)
    registered_output_digest: bytes | None = None  # pinned sessions: expected final v
    z0: bytes = Z0


@dataclass
class HopProof:
    i: int
    node_id: str
    mu: bytes
    u: bytes
    v: bytes
    t: bytes | None = None              # None for plain
    z: bytes | None = None              # only scheme S materializes z_i


@dataclass
class ProofBundle:
    scheme: str                          # advisory; must equal sess.scheme (R-Verify①)
    sid: bytes
    route_id: bytes
    proofs: list[HopProof] = field(default_factory=list)
    final_output_digest: bytes | None = None  # R-Verify④: digest of the y handed to the client


def measurement_digest(route_id: bytes, i: int, mu_spec: bytes) -> bytes:
    """μ_i = H(route_id ‖ i ‖ E_θ(θ_i) ‖ h_code ‖ q_i). Caller passes the last four
    combined as mu_spec in frozen order; B0 pins the exact split. sid is bound
    separately inside m_i."""
    return digest(frame(route_id, str(i).encode(), mu_spec))


def mu_spec_for_shard(
    shard,
    code_digest: bytes,
    in_cfg: EncodingConfig,
    out_cfg: EncodingConfig,
) -> bytes:
    """REAL μ binding (R-Wire): SHA-256 over the shard's full inference-relevant
    registered state — parameters AND persistent buffers (BatchNorm
    running_mean/var affect inference; round-1 review caught their omission) —
    each length-framed with name/dtype/shape, then framed with the deployment
    code digest and the two edge quant specs. The pre-B0 snapshot used
    placeholder strings; verify now compares against these (R-Verify③)."""
    h = hashlib.sha256()

    def _feed(kind: str, name: str, t) -> None:
        arr = t.detach().cpu().contiguous()
        b = arr.numpy().tobytes()
        h.update(frame(f"{kind}:{name}".encode(), str(arr.dtype).encode(),
                       repr(tuple(arr.shape)).encode(), b))

    entries = [(f"p:{n}", p) for n, p in shard.named_parameters()]
    entries += [(f"b:{n}", b) for n, b in shard.named_buffers()
                if b is not None and getattr(b, "persistent", True)]
    for key, t in sorted(entries, key=lambda kv: kv[0]):
        kind, name = key.split(":", 1)
        _feed(kind, name, t)
    param_sha = h.digest()
    q = frame(in_cfg.spec_bytes(), out_cfg.spec_bytes())
    return frame(param_sha, code_digest, q)


def make_proof(
    scheme: str,
    sess: Session,
    i: int,
    node_id: str,
    u: bytes,
    v: bytes,
    prev_ctx: bytes,
) -> HopProof:
    """MAC layer for hop i. u/v are minted by the transport (run_chain) — u from
    the payload bytes ACTUALLY RECEIVED under the input edge codec, v from the
    produced tensor under the output edge codec. u is never copied from the
    predecessor's v (contract rule; the differential probe is pilot T5 / B0
    family 6)."""
    mu = measurement_digest(sess.route_id, i, sess.mu_specs[i - 1])
    ctx = b"" if scheme == "f1" else prev_ctx  # f2 passes t_{i-1}; s passes z_{i-1}
    m = frame(sess.sid, sess.route_id, str(i).encode(), node_id.encode(), mu, u, v, ctx)
    p = HopProof(i=i, node_id=node_id, mu=mu, u=u, v=v)
    if scheme != "plain":
        p.t = tag(sess.hop_keys[node_id], m)
        if scheme == "s":
            p.z = digest(prev_ctx + p.t)
    return p


def run_chain(
    scheme: str,
    sess: Session,
    shards: Sequence,
    a0,
    tamper=None,
    proof_hook=None,
    output_digest_hook=None,
    event_log=None,
):
    """Execute the N-hop chain over the true three-state wire (R-Wire).

    `tamper(name, obj)` hooks named wire points: `wire_into_i` receives the
    incoming WIRE BYTES, `out_of_i` receives the produced TENSOR (different
    object types on purpose — the transport is bytes, the compute is tensors).
    `proof_hook(bundle, proof, prev_ctx)` runs after each proof is built but
    BEFORE it is appended — a spec-violating or malicious node rewrites its own
    proof there (shortcut-u, forgery attempts). `output_digest_hook(final_v)`
    lets a caller forge the final-output declaration (output-swap attacks); by
    default the bundle declares the honest final v. `event_log` (list) collects
    MintEvent records of every tag actually minted — the B1 Judge consumes the
    FROZEN log, never the live run.

    Round-1 review gates: shard/config counts are checked UP FRONT (extra
    shards are no longer silently dropped by zip truncation) and every hop's
    produced shape must equal the session-pinned edge shape.

    Returns (bundle, per-hop compute tensors acts, delivered_final_payload) —
    the last wire payload is what the client actually receives; the verifier
    needs it to close the final-output binding (R-Verify④).
    """
    assert scheme in SCHEMES
    assert scheme == sess.scheme, "chain must run under the session-pinned scheme"
    N = len(sess.node_ids)
    if N == 0:
        raise ValueError("empty route (no nodes)")
    if len(shards) != N:
        raise ValueError(f"{len(shards)} shards for a {N}-node session (no silent drop)")
    if len(sess.mu_specs) != N:
        raise ValueError(f"{len(sess.mu_specs)} mu_specs for {N} nodes")
    if len(sess.edge_cfgs) != N + 1 or len(sess.edge_shapes) != N + 1:
        raise ValueError(f"edges misconfigured: {len(sess.edge_cfgs)} cfgs / "
                         f"{len(sess.edge_shapes)} shapes for {N}+1 edges")
    for nid in sess.node_ids:
        if nid not in sess.hop_keys:
            raise ValueError(f"no key registered for node {nid!r}")
    bundle = ProofBundle(scheme=scheme, sid=sess.sid, route_id=sess.route_id)
    acts = [a0]
    payload = wire_bytes(sess.edge_cfgs[0], a0)  # edge-0 wire form of the input
    ctx = sess.z0  # scheme S genesis; for f2 the running token is t_{i-1}
    prev_tag = b""
    for i, (shard, node_id) in enumerate(zip(shards, sess.node_ids), start=1):
        cfg_in, cfg_out = sess.edge_cfgs[i - 1], sess.edge_cfgs[i]
        shape_in = sess.edge_shapes[i - 1]
        if tamper is not None:
            payload = tamper(f"wire_into_{i}", payload)
        u = wire_digest(cfg_in, payload, shape_in)        # from RECEIVED bytes only
        x_in = recv_tensor(cfg_in, payload, shape_in)     # dequant (W1) / parse (W0, W2)
        produced = shard(x_in)
        if tamper is not None:
            produced = tamper(f"out_of_{i}", produced)
        if tuple(produced.shape) != sess.edge_shapes[i]:
            raise ValueError(f"hop {i} produced shape {tuple(produced.shape)} != pinned "
                             f"{sess.edge_shapes[i]} (session-pinned shape contract)")
        v = encode_digest(cfg_out, produced, sess.edge_shapes[i])
        prev_ctx = ctx if scheme == "s" else (prev_tag if scheme == "f2" else b"")
        p = make_proof(scheme, sess, i, node_id, u, v, prev_ctx)
        if event_log is not None:
            event_log.append(MintEvent(
                sid=sess.sid, i=i, node_id=node_id, u=u, v=v, ctx=prev_ctx,
                seq=len(event_log), kind="mint",
            ))
        if proof_hook is not None:
            proof_hook(bundle, p, prev_ctx)
        if scheme == "s":
            ctx = p.z
        elif scheme == "f2":
            prev_tag = p.t
        bundle.proofs.append(p)
        acts.append(produced)
        payload = wire_bytes(cfg_out, produced)
    final_v = bundle.proofs[-1].v
    bundle.final_output_digest = (
        output_digest_hook(final_v) if output_digest_hook is not None else final_v
    )
    return bundle, acts, payload


def _well_formed(bundle: ProofBundle, sch: str) -> str | None:
    """R-Verify⑥: structural gate before any cryptography.

    Round-1 review: tag and S-state TYPE checks (a non-bytes t crashed verify
    with TypeError instead of a classified rejection)."""
    if not isinstance(bundle.proofs, list):
        return "malformed: proofs container"
    for k, p in enumerate(bundle.proofs, start=1):
        if not isinstance(p, HopProof):  # round-2: proofs=[None] crashed on attribute access
            return f"malformed: hop {k} proof object"
        if isinstance(p.i, bool) or not isinstance(p.i, int):
            return f"malformed: hop {k} index not an integer"
        if not isinstance(p.node_id, str) or not p.node_id:
            return f"malformed: hop {k} node id"
        for name, bfield in (("mu", p.mu), ("u", p.u), ("v", p.v)):
            if not isinstance(bfield, (bytes, bytearray)) or len(bfield) != DL:
                return f"malformed: hop {k} {name} digest"
        if sch != "plain":
            if not isinstance(p.t, (bytes, bytearray)) or len(p.t) != TAG_LEN:
                return f"malformed: hop {k} tag"
        if sch == "s":
            if not isinstance(p.z, (bytes, bytearray)) or len(p.z) != DL:
                return f"malformed: hop {k} chain state z"
    if not isinstance(bundle.final_output_digest, (bytes, bytearray)) or len(
        bundle.final_output_digest
    ) != DL:
        return "malformed: missing final output digest"
    return None


def verify(
    bundle: ProofBundle,
    sess: Session,
    final_payload: bytes | None = None,
) -> tuple[bool, str]:
    """Verifier check WITHOUT re-running inference.

    Reads the bundle + session registry + the ACTUAL delivered final wire
    payload (`final_payload` — the bytes the client channel received; it comes
    from the client side, never from the submitter's bundle). Fail-closed when
    it is missing (round-1 review: declaration-to-declaration comparison let a
    swapped y through untouched bundles).
    """
    sch = sess.scheme  # R-Verify①: the session registry fixes the scheme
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
        if p.i != pos or p.node_id != nid:  # R-Verify② strict position + identity
            return False, f"identity/position mismatch at slot {pos}"
        if p.mu != measurement_digest(sess.route_id, pos, sess.mu_specs[pos - 1]):
            return False, f"unregistered measurement at hop {pos}"  # R-Verify③
        m = frame(
            sess.sid, sess.route_id, str(p.i).encode(), p.node_id.encode(), p.mu, p.u, p.v,
            b"" if sch == "f1" else (prev_tag if sch == "f2" else ctx),
        )
        if not tag_ok(sess.hop_keys[p.node_id], m, p.t):
            return False, f"HMAC fail at hop {p.i}"
        if sch == "s":  # R-Verify⑤ per-hop z against the recomputed chain
            z_expected = digest(ctx + p.t)
            if p.z != z_expected:
                return False, f"chain state mismatch at hop {p.i}"
            ctx = z_expected
        elif sch == "f2":
            prev_tag = p.t
    # continuity: v_i == u_{i+1} and first-hop input pinning
    if bundle.proofs[0].u != sess.registered_input_digest:
        return False, "first hop input != registered session input"
    for a, b in zip(bundle.proofs, bundle.proofs[1:]):
        if a.v != b.u:
            return False, f"continuity break: v_{a.i} != u_{b.i}"
    # R-Verify④: final output binding.
    # (a) the bundle's declaration must match the last hop's authenticated v;
    if bundle.final_output_digest != bundle.proofs[-1].v:
        return False, "final output digest != last hop authenticated output"
    # (b) the ACTUAL delivered payload, digested under the session-registered
    # last-edge codec and pinned shape, must equal the same v. W2 same-encoding
    # replacement survives this by design (codes equal ⇒ digest equal) — that
    # boundary belongs to C6/B3, not to the contract here.
    if final_payload is None:
        return False, "missing delivered final output (fail-closed)"
    try:
        # round-2 review: the FORMAT gate fires before any digesting — a
        # truncated, NaN, non-bytes, or −128-code payload is a classified
        # rejection, not something wire_digest's raw-bytes path silently digests.
        check_wire_payload(sess.edge_cfgs[-1], final_payload, sess.edge_shapes[-1])
        delivered = wire_digest(sess.edge_cfgs[-1], bytes(final_payload), sess.edge_shapes[-1])
    except ValueError as e:
        return False, f"delivered final output rejected: {e}"
    if delivered != bundle.proofs[-1].v:
        return False, "delivered final output != last hop authenticated output"
    # (c) pinned sessions: the registered output.
    if sess.registered_output_digest is not None and bundle.proofs[-1].v != sess.registered_output_digest:
        return False, "final output != registered output digest"
    return True, "accepted"
