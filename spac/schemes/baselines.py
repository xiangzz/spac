"""B2-C baselines — reimplemented per reference_impl/B2_C_BASELINE_MAPPING.md.

The mapping audit (frozen 2026-09-17) records the acceptance rules the old
repository ACTUALLY implemented. This module re-implements those rules from
the audit text; it imports NO historical code. Historical FAR/AIR numbers are
not reused, and nothing here is claimed to reproduce an external SANA/ESDRA.

Baselines (audit labels):
    A `Output` — verifier recomputes the registered reference output and
      accepts iff ||y − y_ref||_p <= delta (repo predicate; delta=0 in our
      deterministic fixtures ⇒ exact equality). No path/session claim.
    B `Last` — HMAC_{K_N}(sid ‖ E(y)) under the last-hop key over the
      delivered final bytes; the verifier recomputes the MAC, never the model.
    C `OrigC` — each hop independently authenticates
      (sid, route_id, i, ID_i, μ_i, u_i, v_i); verifier checks input binding,
      identities, registered μ, encoded continuity, every MAC, final output
      binding. NO predecessor state.
    E `Reg` — each hop authenticates (sid, route_id, i, ID_i, μ_i, z_prev);
      z_i = H(z_prev ‖ t_i) forms a recursive registration chain. No u/v and
      no output digest are authenticated.

Strong controls F1/F2/S are the fixed protocol in spac/protocol/chain.py —
B2 reports them alongside these baselines.

All baseline runners share run_chain's wire transport (R-Wire) so attack
inputs reach every scheme/baseline through the identical channel.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from spac.protocol.chain import (
    MintEvent,
    Session,
    measurement_digest,
    mu_spec_for_shard,
)
from spac.protocol.crypto import TAG_LEN, digest, frame, tag, tag_ok
from spac.protocol.encoding import (
    check_wire_payload,
    encode_digest,
    recv_tensor,
    wire_bytes,
    wire_digest,
)

BASELINES = ("output", "last", "origc", "reg")


@dataclass
class BaseHop:
    i: int
    node_id: str
    mu: bytes
    u: bytes | None = None      # OrigC only
    v: bytes | None = None      # OrigC only
    t: bytes | None = None
    z: bytes | None = None      # Reg only


@dataclass
class BaselineBundle:
    name: str
    sid: bytes
    y: bytes | None = None                  # delivered final wire payload
    y_tensor: object | None = None          # final produced tensor (Output)
    last_tag: bytes | None = None           # Last only
    hops: list[BaseHop] = field(default_factory=list)
    final_output_digest: bytes | None = None  # OrigC final binding


# --------------------------------------------------------------------------
# runners — mirror run_chain's transport (encode → wire → recv → compute)
# --------------------------------------------------------------------------

def run_baseline(
    name: str,
    sess: Session,
    shards: Sequence,
    a0,
    tamper=None,
    proof_hook=None,
    output_hook=None,
    event_log: list | None = None,
):
    """Execute the honest chain under baseline `name`'s minting rule.

    The WIRE is identical for every scheme/baseline (R-Wire); only what each
    hop authenticates differs. Hooks mirror run_chain's contract:
    tamper(name, obj) on wire_into_i / out_of_i; proof_hook(bundle, hop,
    prev_state) after minting; output_hook(final_payload) to forge delivery.
    Returns (bundle, acts, delivered_payload).
    """
    if name not in BASELINES:
        raise ValueError(f"unknown baseline {name!r}")
    N = len(sess.node_ids)
    if len(shards) != N:
        raise ValueError(f"{len(shards)} shards for a {N}-node session")
    bundle = BaselineBundle(name=name, sid=sess.sid)
    acts = [a0]
    payload = wire_bytes(sess.edge_cfgs[0], a0)
    z = sess.z0
    for i, (shard, node_id) in enumerate(zip(shards, sess.node_ids), start=1):
        cfg_in, cfg_out = sess.edge_cfgs[i - 1], sess.edge_cfgs[i]
        shape_in = sess.edge_shapes[i - 1]
        if tamper is not None:
            payload = tamper(f"wire_into_{i}", payload)
        u = wire_digest(cfg_in, payload, shape_in)
        x_in = recv_tensor(cfg_in, payload, shape_in)
        produced = shard(x_in)
        if tamper is not None:
            produced = tamper(f"out_of_{i}", produced)
        if tuple(produced.shape) != sess.edge_shapes[i]:
            raise ValueError(f"hop {i} produced shape {tuple(produced.shape)} != pinned "
                             f"{sess.edge_shapes[i]}")
        v = encode_digest(cfg_out, produced, sess.edge_shapes[i])
        mu = measurement_digest(sess.route_id, i, sess.mu_specs[i - 1])
        hop = BaseHop(i=i, node_id=node_id, mu=mu)
        if name == "origc":
            hop.u, hop.v = u, v
            hop.t = tag(sess.hop_keys[node_id],
                        frame(sess.sid, sess.route_id, str(i).encode(),
                              node_id.encode(), mu, u, v))
        elif name == "reg":
            hop.t = tag(sess.hop_keys[node_id],
                        frame(sess.sid, sess.route_id, str(i).encode(),
                              node_id.encode(), mu, z))
            hop.z = digest(z + hop.t)
            z = hop.z
        elif name == "last":
            pass  # the single MAC is minted over the delivered bytes, after the loop
        if name in ("origc", "reg"):
            if event_log is not None:
                event_log.append(MintEvent(
                    sid=sess.sid, i=i, node_id=node_id, u=u, v=v,
                    ctx=b"" if name == "origc" else z,  # OrigC: no predecessor state
                    seq=len(event_log), kind="mint",
                ))
            if proof_hook is not None:
                proof_hook(bundle, hop)
        bundle.hops.append(hop)
        acts.append(produced)
        payload = wire_bytes(cfg_out, produced)
    # Last mints the MAC over the last node's PRODUCED final bytes FIRST, then
    # the delivery channel (output_hook) may tamper what the verifier receives.
    # The tag stays over the produced bytes, so a flipped delivery breaks the
    # MAC — r3 review: minting over the post-tamper bytes re-authenticated the
    # tampered output and made final-delivery tampering invisible.
    if name == "last":
        y_produced = payload
        node_id = sess.node_ids[-1]
        bundle.last_tag = tag(sess.hop_keys[node_id],
                              frame(sess.sid, digest(y_produced)))
        if event_log is not None:
            event_log.append(MintEvent(
                sid=sess.sid, i=N, node_id=node_id, u=b"", v=digest(y_produced),
                ctx=b"", seq=len(event_log), kind="mint",
            ))
        y = output_hook(y_produced) if output_hook is not None else y_produced
        bundle.y = y
        return bundle, acts, y
    if name == "output":
        y = output_hook(payload) if output_hook is not None else payload
        bundle.y = y
        bundle.y_tensor = acts[-1]
        return bundle, acts, y
    # origc
    y = output_hook(payload) if output_hook is not None else payload
    bundle.y = y
    bundle.final_output_digest = bundle.hops[-1].v
    return bundle, acts, y


# --------------------------------------------------------------------------
# verifiers — each returns (bool, reason); malformed → classified rejection
# --------------------------------------------------------------------------

def verify_output(bundle: BaselineBundle, y_ref, delta: float = 0.0, p: str = "inf"):
    """Baseline A: functional output agreement only. Deterministic fixtures use
    delta=0 (exact); the historical repo predicate was ||y − y_ref||_p <= delta."""
    if bundle.name != "output" or bundle.y is None:
        return False, "output baseline: no delivered y"
    ya = _as_float(bundle.y)
    yr = _as_float(y_ref)
    if ya is None or yr is None or ya.shape != yr.shape:
        return False, "output baseline: shape/parse mismatch"
    if p == "inf":
        d = float((ya - yr).abs().max().item())
    else:
        d = float((ya - yr).norm(int(p)).item())
    return (d <= delta), (f"accepted (dist={d:.3e}<=δ)" if d <= delta
                          else f"rejected (dist={d:.3e}>δ)")


def verify_last(bundle: BaselineBundle, sess: Session):
    """Baseline B: recompute HMAC_{K_N}(sid ‖ E(y)) over the delivered bytes."""
    if bundle.name != "last" or bundle.y is None or bundle.last_tag is None:
        return False, "last baseline: missing y/tag"
    node_id = sess.node_ids[-1]
    m = frame(sess.sid, digest(bytes(bundle.y)))
    if not tag_ok(sess.hop_keys[node_id], m, bundle.last_tag):
        return False, "last: HMAC fail"
    return True, "accepted"


def verify_origc(bundle: BaselineBundle, sess: Session, final_payload=None):
    """Baseline C: per-hop (sid, route, i, ID, μ, u, v) MACs, no predecessor
    state. Checks input binding, identities, registered μ, continuity, final
    output binding (declaration + delivered payload)."""
    if bundle.name != "origc":
        return False, "origc baseline: wrong bundle"
    if bundle.sid != sess.sid:
        return False, "session mismatch"
    if len(bundle.hops) != len(sess.node_ids):
        return False, "hop count mismatch"
    for k, h in enumerate(bundle.hops, start=1):
        if not isinstance(h.t, (bytes, bytearray)) or len(h.t) != TAG_LEN:
            return False, f"malformed: hop {k} tag"
        if h.i != k or h.node_id != sess.node_ids[k - 1]:
            return False, f"identity/position mismatch at slot {k}"
        if h.mu != measurement_digest(sess.route_id, k, sess.mu_specs[k - 1]):
            return False, f"unregistered measurement at hop {k}"
        m = frame(sess.sid, sess.route_id, str(h.i).encode(), h.node_id.encode(),
                  h.mu, h.u, h.v)
        if not tag_ok(sess.hop_keys[h.node_id], m, h.t):
            return False, f"HMAC fail at hop {h.i}"
    if bundle.hops[0].u != sess.registered_input_digest:
        return False, "first hop input != registered session input"
    for a, b in zip(bundle.hops, bundle.hops[1:]):
        if a.v != b.u:
            return False, f"continuity break: v_{a.i} != u_{b.i}"
    if bundle.final_output_digest != bundle.hops[-1].v:
        return False, "final output digest != last hop authenticated output"
    if final_payload is None:
        return False, "missing delivered final output (fail-closed)"
    # r3 review: OrigC must enforce the SAME delivered-payload format contract
    # as the main protocol — the old bare-digest path accepted any bytes-like
    # that happened to digest to the declared v (e.g. a 2-byte payload with a
    # matching re-signed declaration).
    try:
        check_wire_payload(sess.edge_cfgs[-1], final_payload, sess.edge_shapes[-1])
    except ValueError as e:
        return False, f"delivered final output rejected: {e}"
    delivered = wire_digest(sess.edge_cfgs[-1], bytes(final_payload), sess.edge_shapes[-1])
    if delivered != bundle.hops[-1].v:
        return False, "delivered final output != last hop authenticated output"
    if sess.registered_output_digest is not None and bundle.hops[-1].v != sess.registered_output_digest:
        return False, "final output != registered output digest"
    return True, "accepted"


def verify_reg(bundle: BaselineBundle, sess: Session):
    """Baseline E: recursive z_prev registration chain; NO u/v, NO output
    digest — dataflow continuity is invisible to this rule by construction."""
    if bundle.name != "reg":
        return False, "reg baseline: wrong bundle"
    if bundle.sid != sess.sid:
        return False, "session mismatch"
    if len(bundle.hops) != len(sess.node_ids):
        return False, "hop count mismatch"
    z = sess.z0
    for k, h in enumerate(bundle.hops, start=1):
        if not isinstance(h.t, (bytes, bytearray)) or len(h.t) != TAG_LEN:
            return False, f"malformed: hop {k} tag"
        if h.i != k or h.node_id != sess.node_ids[k - 1]:
            return False, f"identity/position mismatch at slot {k}"
        if h.mu != measurement_digest(sess.route_id, k, sess.mu_specs[k - 1]):
            return False, f"unregistered measurement at hop {k}"
        m = frame(sess.sid, sess.route_id, str(h.i).encode(), h.node_id.encode(),
                  h.mu, z)
        if not tag_ok(sess.hop_keys[h.node_id], m, h.t):
            return False, f"HMAC fail at hop {h.i}"
        z_exp = digest(z + h.t)
        if h.z != z_exp:
            return False, f"registration chain mismatch at hop {h.i}"
        z = z_exp
    return True, "accepted"


def _as_float(y):
    import numpy as np
    import torch
    if isinstance(y, torch.Tensor):
        return y.detach().cpu().to(torch.float32)
    try:
        a = np.frombuffer(bytes(y), dtype="<f4")
        return torch.from_numpy(a.astype(np.float32).copy())
    except (ValueError, TypeError):
        return None
