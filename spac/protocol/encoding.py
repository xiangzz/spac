"""Encoding contracts W0 / W1 / W2 (B0-fixed, R-Quant + R-Wire).

Contract rules (MINIMAL_PROJECT §6, as amended by research-review 2026-10-06):
- each hop encodes THE ACTUALLY RECEIVED OBJECT independently (u_i is never
  taken as previous v — the u=prev_v shortcut is contract-forbidden, see
  pilot T-cases and the B0 gate);
- the same edge's sender and receiver use the same frozen encoding config;
- W1 main config: signed uniform 8-bit, round-to-nearest ties-to-even,
  explicit SYMMETRIC saturation to [-127, 127] (the -128 code is unused),
  FIXED calibration STEP Δ = absmax/127 (R-Quant fix: the pre-B0 snapshot
  returned absmax and divided by it, collapsing the code domain to {0,1}).
  The step is frozen per (model, edge) and bound into μ_i through
  EncodingConfig.spec_bytes();
- every authenticated digest binds a canonical header (mode / qdtype /
  granularity / scale_version / scale / SHAPE) so that two tensors with the
  same element sequence but different shapes never share a digest (R-Wire);
- true three-state wire (R-Wire):
    W0: lossless FP32 LE C-order bytes on the wire, digest over those bytes;
    W1: int8 codes on the wire, receiver DEQUANTIZES before computing,
        digest over the code bytes;
    W2: FP32 bytes on the wire (float transport), digest over the LOSSY
        int8 encoding of the floats — semantic freedom is the C6 object.
  The receiver mints its u from the payload bytes it actually received
  (auth_bytes_from_wire), never from the predecessor's digest.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .crypto import digest, frame


@dataclass(frozen=True)
class EncodingConfig:
    mode: str                 # "W0" | "W1" | "W2"
    # quant fields (used by W1 codes; W2 digest; ignored for W0 payload)
    qdtype: str = "int8"      # signed 8-bit
    granularity: str = "per-tensor"
    scale_version: int = 1
    scale: float = 0.0        # quantization STEP Δ (= absmax/127 from frozen calibration)

    # Closed field sets (code-review round 1: free strings made spec_bytes()'s
    # '|' join ambiguous — 'a|b' vs 'b|a' aliased. With a closed, '|'-free
    # vocabulary the join is unambiguous; unknown values are rejected.)
    _MODES = ("W0", "W1", "W2")
    _QDTYPES = ("int8",)
    _GRANULARITIES = ("per-tensor",)

    def __post_init__(self) -> None:
        if self.mode not in self._MODES:
            raise ValueError(f"unsupported encoding mode {self.mode!r}")
        if self.qdtype not in self._QDTYPES:
            raise ValueError(f"unsupported qdtype {self.qdtype!r}")
        if self.granularity not in self._GRANULARITIES:
            raise ValueError(f"unsupported granularity {self.granularity!r}")
        if not (np.isfinite(self.scale) and self.scale >= 0.0):
            raise ValueError(f"invalid scale {self.scale!r}")
        if self.mode in ("W1", "W2") and self.scale <= 0.0:
            raise ValueError(f"{self.mode} requires a positive frozen step")

    def spec_bytes(self) -> bytes:
        """Serialization of the config identity that gets bound into μ_i."""
        s = f"{self.mode}|{self.qdtype}|{self.granularity}|v{self.scale_version}"
        if self.mode in ("W1", "W2"):
            s += f"|step={self.scale!r}"
        return s.encode()

    def header_bytes(self, shape: tuple[int, ...]) -> bytes:
        """Canonical digest header binding shape + config (R-Wire).

        Bound into EVERY authenticated digest so equal element sequences under
        different shapes/configs never collide.
        """
        return self.spec_bytes() + b"|" + repr(tuple(shape)).encode()


def encode_W0(t: torch.Tensor) -> bytes:
    """W0 payload: the actually-transmitted lossless normalized FP32 bytes (C-order, LE)."""
    a = t.detach().cpu().contiguous().to(torch.float32).numpy().astype("<f4", copy=False)
    return a.tobytes(order="C")


def parse_W0(payload: bytes, shape: tuple[int, ...]) -> torch.Tensor:
    """W0/W2 receive: parse FP32 LE C-order bytes back to a tensor.

    Receiver-side gate (code-review round 1): payload length must match the
    pinned shape exactly, and non-finite floats are rejected BEFORE any compute
    happens downstream.
    """
    if not isinstance(payload, (bytes, bytearray)):
        raise ValueError("W0 payload must be bytes")
    n = int(np.prod(shape)) if shape else 1
    if len(payload) != 4 * n:
        raise ValueError(f"W0 payload length {len(payload)} != 4*{n} for shape {shape}")
    a = np.frombuffer(payload, dtype="<f4").astype(np.float32, copy=True).reshape(shape)
    _finite_or_raise(a)
    return torch.from_numpy(a)


def _finite_or_raise(x: np.ndarray) -> None:
    if not np.isfinite(x).all():
        raise ValueError("non-finite value in tensor to encode (B0 input gate)")


def encode_W1(t: torch.Tensor, step: float) -> bytes:
    """W1 authenticated encoding: int8 uniform quantization, RTN ties-to-even, saturating.

    q = clip(rint(x / Δ), -127, 127); payload = int8 C-order bytes.
    The clip range is SYMMETRIC [-127, 127] per the frozen R-Quant contract
    (EXPERIMENT_PLAN §1: 对称饱和 — the int8 code -128 is deliberately unused,
    so clipping is symmetric; code-review round 1 caught the [-128,127] slip).
    `step` is the quantization STEP (Δ = absmax/127), NOT the range — the
    pre-B0 snapshot divided by the absmax range, which collapsed codes to
    {0,1}; R-Quant fixes the unit and quant_sanity() guards it.
    """
    if step <= 0 or not np.isfinite(step):
        raise ValueError(f"invalid quantization step {step!r}")
    x = t.detach().cpu().contiguous().to(torch.float32).numpy()
    _finite_or_raise(x)
    q = np.rint(x / step)
    q = np.clip(q, -127, 127).astype(np.int8)
    return q.tobytes(order="C")


def encode(cfg: EncodingConfig, t: torch.Tensor) -> bytes:
    """AUTHENTICATED encoding bytes (what digests are taken over).

    W0 → FP32 bytes; W1 → int8 codes; W2 → int8 codes of the float tensor
    (the lossy encode is authenticated even though floats travel on the wire).
    """
    if cfg.mode == "W0":
        x = t.detach().cpu().contiguous().to(torch.float32).numpy()
        _finite_or_raise(x)
        return encode_W0(t)
    if cfg.mode in ("W1", "W2"):
        return encode_W1(t, cfg.scale)
    raise ValueError(f"unsupported encoding mode {cfg.mode!r}")


def encode_digest(cfg: EncodingConfig, t: torch.Tensor, shape: tuple[int, ...] | None = None) -> bytes:
    """digest(header ‖ encode(cfg, t)) — sender-side (v) digest, header-bound (R-Wire).

    A provided `shape` must match the tensor's actual shape exactly (round-1
    review: a mismatched shape mint silently re-headered the digest)."""
    if shape is not None and tuple(shape) != tuple(t.shape):
        raise ValueError(f"encode_digest shape {tuple(shape)} != tensor shape {tuple(t.shape)}")
    sh = tuple(t.shape) if shape is None else tuple(shape)
    return digest(frame(cfg.header_bytes(sh), encode(cfg, t)))


def wire_bytes(cfg: EncodingConfig, t: torch.Tensor) -> bytes:
    """Bytes actually put on the wire: W0/W2 → FP32; W1 → int8 codes (R-Wire)."""
    if cfg.mode in ("W0", "W2"):
        x = t.detach().cpu().contiguous().to(torch.float32).numpy()
        _finite_or_raise(x)
        return encode_W0(t)
    if cfg.mode == "W1":
        return encode_W1(t, cfg.scale)
    raise ValueError(f"unsupported encoding mode {cfg.mode!r}")


def auth_bytes_from_wire(cfg: EncodingConfig, payload: bytes, shape: tuple[int, ...]) -> bytes:
    """Receiver-side authenticated bytes, minted from the payload ACTUALLY RECEIVED.

    W0/W1: the wire bytes are themselves the authenticated encoding.
    W2: the wire carries floats; the authenticated encoding is the int8 codes
        of the parsed floats (byte-exact re-encode — parsing is lossless).
    """
    if cfg.mode in ("W0", "W1"):
        return payload
    if cfg.mode == "W2":
        t = parse_W0(payload, shape)
        return encode_W1(t, cfg.scale)
    raise ValueError(f"unsupported encoding mode {cfg.mode!r}")


def wire_digest(cfg: EncodingConfig, payload: bytes, shape: tuple[int, ...]) -> bytes:
    """Receiver-side (u) digest over the received payload — never the predecessor's v."""
    return digest(frame(cfg.header_bytes(tuple(shape)), auth_bytes_from_wire(cfg, payload, shape)))


def recv_tensor(cfg: EncodingConfig, payload: bytes, shape: tuple[int, ...]) -> torch.Tensor:
    """Reconstruct the compute tensor from received wire bytes.

    W0/W2 → parsed floats; W1 → DEQUANTIZED tensor (receiver computes on
    dequantized activations — the true W1 wire, R-Wire). Receiver-side gates:
    payload length must match the pinned shape; non-finite floats rejected.
    """
    if cfg.mode in ("W0", "W2"):
        return parse_W0(payload, shape)
    if cfg.mode == "W1":
        n = int(np.prod(shape)) if shape else 1
        if len(payload) != n:
            raise ValueError(f"W1 payload length {len(payload)} != {n} for shape {shape}")
        q = np.frombuffer(payload, dtype=np.int8).reshape(shape)
        return torch.from_numpy(q.astype(np.float32) * cfg.scale)
    raise ValueError(f"unsupported encoding mode {cfg.mode!r}")


def check_wire_payload(cfg: EncodingConfig, payload, shape: tuple[int, ...]) -> None:
    """Unified wire-payload FORMAT gate (round-2 review) — the same contract
    recv_tensor enforces on every hop, applied to any payload a verifier is
    about to digest (the delivered final output). Raises ValueError on
    violation; callers translate to a classified rejection.

    Checks, per mode:
      W0/W2 : payload is bytes-like, length == 4*numel, all floats finite
      W1    : payload is bytes-like, length == numel, and NO −128 code (the
              encoder's symmetric clip never emits it — its presence means the
              bytes were not produced by the registered encoder)
    Non-bytes types are rejected outright: `bytes(int)` would fabricate a zero
    payload of any requested length, so no implicit coercion happens here.
    """
    if not isinstance(payload, (bytes, bytearray)):
        raise ValueError(f"wire payload must be bytes, got {type(payload).__name__}")
    n = int(np.prod(shape)) if shape else 1
    if cfg.mode in ("W0", "W2"):
        if len(payload) != 4 * n:
            raise ValueError(f"{cfg.mode} payload length {len(payload)} != {4 * n} "
                             f"for shape {shape}")
        a = np.frombuffer(bytes(payload), dtype="<f4")
        if not np.isfinite(a).all():
            raise ValueError(f"{cfg.mode} payload contains non-finite values")
    elif cfg.mode == "W1":
        if len(payload) != n:
            raise ValueError(f"W1 payload length {len(payload)} != {n} for shape {shape}")
        q = np.frombuffer(bytes(payload), dtype=np.int8).astype(np.int16)
        if (q == -128).any():
            raise ValueError("W1 payload uses the unused −128 code "
                             "(encoder emits [−127,127] only)")
    else:
        raise ValueError(f"unsupported encoding mode {cfg.mode!r}")


def calibrate_W1_step(acts: torch.Tensor, mode: str = "absmax") -> float:
    """Fixed per-edge quantization STEP from CALIBRATION activations (R-Quant).

    Δ = absmax/127 (never live abs-max, never the raw absmax itself).
    Deterministic given frozen calibration data and frozen model.
    Round-1 review gate: empty or non-finite calibration input raises instead
    of silently degrading to a default step.
    """
    a = acts.detach().cpu().to(torch.float32).abs()
    if a.numel() == 0:
        raise ValueError("calibration batch is empty")
    if not np.isfinite(a.numpy()).all():
        raise ValueError("non-finite value in calibration batch")
    m = float(a.max().item()) if mode == "absmax" else float(torch.quantile(a.flatten(), 0.999).item())
    R = m if m > 0 else 1.0
    return R / 127.0


def quant_sanity(cfg: EncodingConfig, acts: torch.Tensor) -> dict:
    """B0 family-8 self-checks over a calibration-like batch (R-Quant).

    utilization  : distinct int8 codes produced (guard against {0,1} collapse)
    span         : (max_code - min_code) over the code domain
    endpoint_frac: fraction of codes AT the ±127 endpoints (occupancy)
    clip_frac    : fraction of PRE-CLIP quantized values outside [-127, 127]
                   (actual clipping rate — round-1 review: the old sat_frac
                   conflated endpoint occupancy with clipping)
    roundtrip    : fraction of elements where encode(dequant(q)) == q
                   (W1 re-encode consistency; continuity does NOT depend on it,
                   but C5 cross-device re-encode does)
    """
    x = acts.detach().cpu().contiguous().to(torch.float32)
    if x.numel() == 0:
        return {"utilization": 0, "span": 0, "endpoint_frac": 0.0,
                "clip_frac": 0.0, "roundtrip": 0.0}
    pre = np.rint(x.numpy() / cfg.scale)  # before the symmetric clip (clip_frac only)
    # codes come from the ACTUAL encoder output — 1-D by construction, so the
    # comparisons below never broadcast against the tensor's original dims
    # (round-2 review: 1-D `re` vs multi-dim `codes` raised ValueError on
    # real (2,3)/(1,2,2,2) activations). This also reuses encode_W1's own
    # non-finite gate instead of duplicating it.
    codes = np.frombuffer(encode_W1(x, cfg.scale), dtype=np.int8)
    back = torch.from_numpy(codes.astype(np.float32) * cfg.scale)
    re = np.frombuffer(encode_W1(back, cfg.scale), dtype=np.int8)
    rt = float(np.mean(re == codes))
    return {
        "utilization": int(np.unique(codes).size),
        "span": int(int(codes.max()) - int(codes.min())),
        "endpoint_frac": float(np.mean(np.abs(codes.astype(np.int32)) == 127)),
        "clip_frac": float(np.mean(np.abs(pre) > 127.0)),
        "roundtrip": rt,
    }
