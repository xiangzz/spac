"""Shared session-building utilities for B1/B2 experiment scripts.

Mirrors the B0 gate's builder (spac/tests/b0_gate.py build_session) so B-block
experiments share one honest-session construction path. b0_gate.py stays
self-contained and frozen (39/39 artifact); new blocks import from here.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spac.protocol.chain import MintEvent, Session, mu_spec_for_shard  # noqa: E402
from spac.protocol.crypto import digest, frame, gen_key, tag  # noqa: E402
from spac.protocol.encoding import (  # noqa: E402
    EncodingConfig,
    calibrate_W1_step,
    encode_digest,
    recv_tensor,
    wire_bytes,
    wire_digest,
)


class Affine(nn.Module):
    """Shape-preserving commutable scale module WITH a parameter (real μ content)."""

    def __init__(self, factor: float = 2.0) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([float(factor)]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.weight


CODE_DIGEST = digest(b"b-block-code-v1")


def calib_acts(n: int = 512, seed: int = 7) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.rand(n, generator=g) * 8.2


def cfg_of(mode: str, seed: int = 7) -> EncodingConfig:
    scale = calibrate_W1_step(calib_acts(seed=seed)) if mode in ("W1", "W2") else 0.0
    return EncodingConfig(mode=mode, scale=scale)


def reference_execute(shards, a0, cfgs):
    """Wire-faithful reference execution: every edge encodes, the receiver
    decodes (dequant under W1) before computing — exactly run_chain's data
    flow. Pinned output digests must come from THIS, not a float pass-through
    (round-1 review: float pinning + W1 first edge rejected honest chains)."""
    x = a0
    shapes = [tuple(a0.shape)]
    for i, sh in enumerate(shards):
        payload = wire_bytes(cfgs[i], x)
        x_in = recv_tensor(cfgs[i], payload, tuple(x.shape))
        x = sh(x_in)
        shapes.append(tuple(x.shape))
    return x, shapes


def sid_from_nonce(nonce: bytes, expiry: bytes, route_id: bytes, version: bytes,
                   input_digest: bytes) -> bytes:
    """Frozen-spec session-id construction: sid = H(ν ‖ expiry ‖ route_id ‖
    version ‖ input_digest) under canonical len-prefixed framing. Fixture-side
    only — the protocol core treats sid as an opaque registry-bound value.
    The B2 S10 nonce-reuse experiment builds sessions THROUGH this
    construction, so a duplicated ν is a real preimage collision created at
    session-creation time, not a dataclasses.replace key swap (r6 MAJOR 1)."""
    return digest(frame(b"spac-sid-v1", nonce, expiry, route_id, version,
                        input_digest))


def build_session(
    scheme: str,
    shards: list[nn.Module],
    a0: torch.Tensor,
    modes: list[str] | None = None,
    seed: int = 7,
    pin_output: bool = False,
    nonce: bytes | None = None,
    expiry: bytes | None = None,
    version: bytes = b"spac-b2-v1",
    route_id: bytes | None = None,
) -> Session:
    """Honest session build: secure keys, pinned shapes, REAL μ specs,
    registered input (and optionally output) digests. The pinned output is
    computed by the wire-faithful reference execution (see reference_execute).

    r6 MAJOR 1: when `nonce` is given, the sid is routed through the
    frozen-spec construction sid_from_nonce(ν, expiry, route, version,
    input_digest) — used by the S10 nonce-reuse experiment so duplicate
    nonces are genuine preimage collisions. Omitting `nonce` keeps the
    legacy seeded derivation byte-identical (B0/B1 archives unchanged).
    `route_id` lets callers pin a common route across a session family;
    hop keys are ALWAYS fresh per call (os.urandom — per-session key
    lifecycle, never reused)."""
    N = len(shards)
    torch.manual_seed(seed)
    modes = modes or ["W0"] * (N + 1)
    cfgs = [cfg_of(m, seed) for m in modes]
    with torch.no_grad():
        honest_out, shapes = reference_execute(shards, a0, cfgs)
    mu_specs = [
        mu_spec_for_shard(shards[i], CODE_DIGEST, cfgs[i], cfgs[i + 1]) for i in range(N)
    ]
    route = route_id if route_id is not None else digest(f"route-{seed}-b".encode())
    input_digest = wire_digest(cfgs[0], wire_bytes(cfgs[0], a0), shapes[0])
    if nonce is not None:
        if expiry is None:
            raise ValueError("nonce-derived sid requires an expiry preimage field")
        sid = sid_from_nonce(nonce, expiry, route, version, input_digest)
    else:
        sid = digest(f"sid-{seed}-{scheme}-b".encode())
    return Session(
        sid=sid,
        route_id=route,
        scheme=scheme,
        node_ids=[f"node{i + 1}" for i in range(N)],
        hop_keys={f"node{i + 1}": gen_key() for i in range(N)},
        edge_cfgs=cfgs,
        edge_shapes=shapes,
        mu_specs=mu_specs,
        registered_input_digest=input_digest,
        registered_output_digest=(
            encode_digest(cfgs[N], honest_out, shapes[N]) if pin_output else None
        ),
    )


def default_input(shape=(16,)) -> torch.Tensor:
    g = torch.Generator().manual_seed(11)
    return torch.rand(shape, generator=g) * 4.0


def node_oracle_mint(
    sess: Session,
    scheme: str,
    i: int,
    u: bytes,
    v: bytes,
    prev_ctx: bytes,
    event_log: list,
) -> bytes:
    """Node-i signing oracle for adversary models: signs whatever it is asked
    over (recording the mint honestly in the event log — the node really did
    mint this tag; what the adversary does with it is their problem)."""
    from spac.protocol.chain import measurement_digest
    mu = measurement_digest(sess.route_id, i, sess.mu_specs[i - 1])
    node_id = sess.node_ids[i - 1]
    ctx = b"" if scheme == "f1" else prev_ctx
    m = frame(sess.sid, sess.route_id, str(i).encode(), node_id.encode(), mu, u, v, ctx)
    t = tag(sess.hop_keys[node_id], m)
    event_log.append(MintEvent(
        sid=sess.sid, i=i, node_id=node_id, u=u, v=v, ctx=ctx,
        seq=len(event_log), kind="mint",
    ))
    return t
