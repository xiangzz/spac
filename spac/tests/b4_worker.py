"""B4 deployment worker — hosts ONE shard of the split model over TCP.

Deployment realism for B4 (frozen plan §5): "same-process / localhost TCP /
real multi-host". This worker is the unit for the latter two: identical code,
started as a subprocess on localhost or via ssh on a real host (the launcher
registers what it actually used — never fakes a host).

Model/shard state is process-wide (loaded once per config); SESSION state is
PER-CONNECTION, so concurrent chains (concurrency {1,2,4}) each drive their
own session over their own socket while the shard's compute is serialized by
one lock — the realistic queueing of one shard per host.

Wire protocol (one JSON control line per request; raw bytes where declared):
  setup   {"cmd":"setup", "n":N, "hop":i, "node_id":..., "device":...,
          "session": {"scheme","sid","route_id","node_ids","mu_specs":[hex..],
                      "edge_cfgs":[{"mode","scale"}..], "edge_shapes":[[..]..],
                      "z0":hex, "hop_key":hex}}   # ONLY this hop's key is sent
          → "ok"
  resession {"cmd":"resession", "scheme","sid","route_id","z0","hop_key"(hex)}
          — per-session update over the wire (mu/edges/shard fixed per config)
  fwd     control line + payload bytes + ctx bytes (lengths in the control):
          performs the SAME hop semantics as chain.run_chain hop i:
            u = wire_digest(cfg_in, payload, shape)   # from RECEIVED bytes only
            x = recv_tensor(cfg_in, payload, shape)   # W1 dequant / W0 W2 parse
            produced = shard(x)                       # THIS host's compute
            v = encode_digest(cfg_out, produced, shape_out)
            proof = make_proof(scheme, sess, i, node_id, u, v, ctx)
            out = wire_bytes(cfg_out, produced)
          → JSON head + b"\\n" + 8-byte BE length + out bytes
  ping    → "pong" (RTT registration)
  hello   → {"pid": os.getpid()} — startup identity (r5 review): the
          orchestrator matches this against the Popen pid it spawned on
          EVERY new data connection, so an untracked process that took the
          port can never be measured against

Key-transport disclosure: the orchestrator generates fresh per-hop keys per
session and sends each worker ONLY its own hop key over the deployment
channel at setup. Keys are never archived, never reused across sessions.

Run: python3 spac/tests/b4_worker.py PORT   (blocks serving one port)
"""
from __future__ import annotations

import json
import os
import socket
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# numpy MUST initialize mkl-service BEFORE torch loads libgomp: a parent that
# imported numpy first exports MKL_THREADING_LAYER=INTEL at the C level
# (invisible to Python's os.environ, inherited by this subprocess via exec),
# and torch-first then dies at import ("MKL_THREADING_LAYER=INTEL is
# incompatible with libgomp.so.1"). numpy-first is mkl-service's own
# recommendation. Verified on this machine: both orders survive in a clean
# env; only torch-first dies under the inherited var (official-run crash
# 2026-10-07 13:48 local — every spawned worker exited rc=1 pre-bind).
import numpy  # noqa: E402,F401
import torch  # noqa: E402

from spac.protocol.chain import Session, make_proof  # noqa: E402
from spac.protocol.encoding import (  # noqa: E402
    EncodingConfig,
    encode_digest,
    recv_tensor,
    wire_bytes,
    wire_digest,
)
from spac.models.split_resnet import load_frozen_resnet  # noqa: E402

SHARD = {"module": None, "n": None}
LOCK = threading.Lock()
SESSIONS: dict = {}     # conn -> {"sess": Session, "node_id": str, "hop": int}


def _session_from(d: dict) -> Session:
    sess = Session(
        scheme=d["scheme"],
        sid=bytes.fromhex(d["sid"]),
        route_id=bytes.fromhex(d["route_id"]),
        node_ids=list(d["node_ids"]),
        mu_specs=[bytes.fromhex(x) for x in d["mu_specs"]],
        edge_cfgs=[EncodingConfig(mode=c["mode"], scale=c["scale"])
                   for c in d["edge_cfgs"]],
        edge_shapes=[tuple(s) for s in d["edge_shapes"]],
        registered_input_digest=bytes.fromhex(d["registered_input_digest"]),
        registered_output_digest=(bytes.fromhex(d["registered_output_digest"])
                                  if d.get("registered_output_digest") else None),
        z0=bytes.fromhex(d["z0"]),
        hop_keys={},          # this worker knows ONLY its own key (below)
    )
    sess.hop_keys[d["node_id_self"]] = bytes.fromhex(d["hop_key"])
    return sess


def do_setup(conn, msg: dict) -> str:
    global SHARD
    if SHARD["n"] != msg["n"]:
        from spac.tests.b3_utils import CKPT
        model, _ = load_frozen_resnet(str(CKPT))
        shards = model.split(msg["n"])
        SHARD = {"module": shards[msg["hop"] - 1]
                 .to(msg.get("device", "cpu")).eval(), "n": msg["n"]}
    d = dict(msg["session"])
    d["node_id_self"] = msg["node_id"]
    SESSIONS[conn] = {"sess": _session_from(d), "node_id": msg["node_id"],
                      "hop": msg["hop"]}
    return "ok"


def do_resession(conn, msg: dict) -> str:
    st = SESSIONS[conn]
    sess: Session = st["sess"]
    sess.scheme = msg["scheme"]
    sess.sid = bytes.fromhex(msg["sid"])
    sess.route_id = bytes.fromhex(msg["route_id"])
    sess.z0 = bytes.fromhex(msg["z0"])
    sess.hop_keys[st["node_id"]] = bytes.fromhex(msg["hop_key"])
    return "ok"


def do_fwd(conn, msg: dict) -> tuple[bytes, bytes]:
    st = SESSIONS[conn]
    sess: Session = st["sess"]
    i = st["hop"]
    payload, ctx = msg["payload"], msg["ctx"]
    cfg_in, cfg_out = sess.edge_cfgs[i - 1], sess.edge_cfgs[i]
    shape_in = sess.edge_shapes[i - 1]
    with torch.no_grad():
        u = wire_digest(cfg_in, payload, shape_in)
        x = recv_tensor(cfg_in, payload, shape_in)
        produced = SHARD["module"](x)
        v = encode_digest(cfg_out, produced, sess.edge_shapes[i])
        p = make_proof(sess.scheme, sess, i, st["node_id"], u, v, ctx)
        out = wire_bytes(cfg_out, produced)
    reply = {"u": u.hex(), "v": v.hex(), "mu": p.mu.hex(),
             "t": p.t.hex() if p.t else None,
             "z": p.z.hex() if p.z else None}
    return json.dumps(reply).encode(), out


def serve(port: int, bind: str = "127.0.0.1") -> None:
    # r1 review MINOR: the localhost arm binds loopback (matches the arm's
    # definition; a remote host runs this same file and chooses its own bind)
    srv = socket.create_server((bind, port))
    print(f"b4-worker ready on {bind}:{port}", flush=True)
    while True:
        conn, _ = srv.accept()
        threading.Thread(target=handle, args=(conn,), daemon=True).start()


def handle(conn: socket.socket) -> None:
    with conn:
        buf = b""
        try:
            while True:
                while b"\n" not in buf:
                    chunk = conn.recv(65536)
                    if not chunk:
                        return
                    buf += chunk
                line, buf = buf.split(b"\n", 1)
                msg = json.loads(line)
                if msg["cmd"] == "setup":
                    with LOCK:
                        out = do_setup(conn, msg).encode() + b"\n"
                    conn.sendall(out)
                elif msg["cmd"] == "resession":
                    with LOCK:
                        out = do_resession(conn, msg).encode() + b"\n"
                    conn.sendall(out)
                elif msg["cmd"] == "ping":
                    conn.sendall(b"pong\n")
                elif msg["cmd"] == "hello":
                    conn.sendall(json.dumps({"pid": os.getpid()}).encode()
                                 + b"\n")
                elif msg["cmd"] == "fwd":
                    need = msg["n_payload"] + msg["n_ctx"]
                    while len(buf) < need:
                        chunk = conn.recv(65536)
                        if not chunk:
                            return
                        buf += chunk
                    payload, ctx = buf[:msg["n_payload"]], buf[msg["n_payload"]:]
                    buf = b""
                    with LOCK:
                        head, out = do_fwd(conn, {"payload": payload, "ctx": ctx})
                    conn.sendall(head + b"\n" + len(out).to_bytes(8, "big") + out)
                else:
                    conn.sendall(b"unknown-cmd\n")
        finally:
            SESSIONS.pop(conn, None)


if __name__ == "__main__":
    serve(int(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "127.0.0.1")
