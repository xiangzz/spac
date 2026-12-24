"""Crypto primitives for SPAC (pilot-grade, HMAC-SHA256 core).

Keys come from os.urandom (secure randomness). Keys are NEVER serialized into
run archives — only key handles/ids are recorded. This is a project red line.
"""
from __future__ import annotations

import hashlib
import hmac
import os

TAG_LEN = 32  # HMAC-SHA256 truncated to nothing — full tag in pilot; truncation studied in B5-R3


def gen_key(nbytes: int = 32) -> bytes:
    return os.urandom(nbytes)


def digest(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def tag(key: bytes, msg: bytes) -> bytes:
    return hmac.new(key, msg, hashlib.sha256).digest()


def tag_ok(key: bytes, msg: bytes, claimed: bytes) -> bool:
    return hmac.compare_digest(tag(key, msg), claimed)


def frame(*fields: bytes) -> bytes:
    """Canonical byte framing for authenticated messages: len(u32 LE) ‖ field.

    Concrete instantiation of the paper's ‖-concatenation: every field is
    length-prefixed so concatenation is unambiguous. Any change here is a
    SPEC change — B0 contract tests pin it.
    """
    out = bytearray()
    for f in fields:
        out += len(f).to_bytes(4, "little") + f
    return bytes(out)
