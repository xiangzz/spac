"""B4 — cost & deployment matrix (frozen plan §5) — r1-review rewrite.

Main matrix: Plain / F1 / F2 / S × N={3,5,10} × W0, plus W1 / W2 codec arms at
N=5. Deployments, REGISTERED as what they actually are (never faked):
  inproc     — same process: chain.run_chain + chain.verify (reference);
  tcp        — N b4_worker.py subprocesses on 127.0.0.1 (loopback-bound), one
               shard each; concurrency drives one socket set per chain;
  multihost  — workers on real remote hosts via --hosts host:port,... with
               EXACTLY N endpoints (connection init implemented; without
               --hosts the arm is recorded NOT EXECUTED, never faked).

Timing (r1 MAJOR-1): the END-TO-END clock starts BEFORE session creation and
stops after the verifier — the frozen gate metric includes session creation
(the common workload is disclosed; phase splits session_s / resession_s /
chain_s / verify_s are reported SEPARATELY for interpretation, never
substituted for wall time). Cold (first request of the config) and hot
(median over reps after warmup) separated.

Concurrency {1,2,4} (r1 MAJOR-6 / r2 MAJOR-2): every batch AND every request
record carries an explicit phase — cold (rep 0) / warmup (0 < rep < WARMUP) /
hot (rep ≥ WARMUP) — and ONLY hot records enter hot statistics. Throughput is
three honest medians over per-hot-batch rates: attempted (conc / wall),
completed, and succeeded (n_ok / wall) — a batch with timeouts or failures can
never report the full-concurrency rate as its success throughput. Raw-request
p50/p95 summaries exist for EVERY config × concurrency (hot and cold
separately); the paired gate keeps its own computation.

Sizes (r1 MAJOR-4): this deployment is a CENTRAL-COLLECTION architecture —
each request carries payload+ctx only and proofs return per hop. We MEASURE
the actual wire bytes (framing and control inclusive, from socket counters)
and report the O(N²) cumulative prefix-forward figure ONLY as a clearly
labeled ANALYTIC estimate for a prefix-forwarding architecture (per hop:
full proof prefix + output payload, final delivery included), per scheme
(S carries the extra z field). Collection-architecture latency is never
passed off as prefix-architecture endorsement.

Gate (frozen): S vs Plain and F2 vs Plain PAIRED median end-to-end
acceptance-latency ratio (same inputs, hot, concurrency 1) — 95% bootstrap
upper ≤ 1.10, p95 and absolute ms public. ONLY accepted honest requests
enter the gate (r1 MAJOR-3): any rejected/exception/timed-out honest request
is a suite FAIL with its reason archived; at official scale an INSUFFICIENT
PAIRS row is an incomplete run (nonzero exit), not a quiet pass.

Request isolation and terminal-state discipline (r2 MAJOR-1 + r3 MAJOR):
each request thread receives its ENTIRE context (deployment, config,
connections, input list) as explicit Thread arguments — no closure over
loop-rebindable state — and publishes its result through a per-request
terminal cell (_ReqState) guarded by that cell's lock, against an ABSOLUTE
monotonic deadline fixed before thread creation. Publication counts as
official only if it beats the deadline; a completion after the deadline is
a TIMEOUT with its row kept as a late diagnostic, and can neither
overwrite the frozen failure record nor land in another rep's archive. The
coordinator marks unfinalized cells timed-out under the same locks, then
derives completed/n_ok/timed_out/samples/throughput ONLY from that frozen
snapshot, with per-batch consistency assertions (success XOR timeout per
request; sample success count == n_ok; exactly one terminal state each).
Threads are daemons; after a timeout the connection set is retired and
rebuilt before the next batch, so no socket is ever shared with an
in-flight request. At process exit a single global drain window runs and
non-drained threads are honestly recorded (daemon status does NOT cancel
native calls — no process-level hard deadline is claimed). Failure records
(reject / exception / timeout placeholders with late diagnostics) are
archived UNCONDITIONALLY — warmup included — with their phase; only the
phase decides what enters statistics.

Codec identity (r1 MAJOR-2): every sample/size/gate key carries the FULL
codec list ("W0/W1/..."), and the gate selects the all-W0 arm only — the
r1 collision ("W" for W0/W1/W2) that let mixed rows dilute a W0 gate is
structurally impossible now.

Inputs (r1 MINOR): a class-spread deterministic pool (stride 101 over the
stratified test index list, uniqueness + class counts archived); official
scale = 20 inputs × 2 hot observations each. Device: cpu only (recv_tensor
returns CPU tensors — CUDA is not a supported path here, refused up front).

Scale vocabulary (r2 non-blocking): the official matrix runs 2,520 BATCHES
per deployment (5 codec arms × 4 schemes × 3 conc × 42 reps); attempted
REQUESTS = Σ_conc conc × 5 × 4 × 42 = 5,880 (archived counts are computed
from the run itself, never asserted from this text). multihost hosts may be
given per N as "3=h:p,...;5=..." so one invocation can cover N={3,5,10}.

Key-transport disclosure: fresh per-hop keys per session, each worker
receives ONLY its own key over the deployment channel; keys never archived.
Plain still computes u/v/μ unsigned proofs — the cost comparison shares that
common workload by construction and the report says so.

Run:  python3 spac/tests/b4_cost_matrix.py [--device cpu] [--deploy inproc,tcp]
        [--hosts h1:p1,...] [--smoke]
Writes refine-logs/b4_cost/results-<UTC>.json, samples-<ts>.jsonl,
batches-<ts>.jsonl, B4_COST.md. Exit 0 iff gates evaluated at the run's scale
pass AND every honest request was accepted (smoke: gates not claimed).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from spac.protocol.chain import (  # noqa: E402
    HopProof,
    ProofBundle,
    run_chain,
    verify,
)
from spac.protocol.encoding import wire_bytes  # noqa: E402
from spac.tests.b3_utils import (  # noqa: E402
    MEAN,
    STD,
    build_real_session,
    calibrate_edge_steps,
    load_split_model,
    stratified_test_indices,
)

SCHEMES = ("plain", "f1", "f2", "s")
M_INPUTS = 20
HOT_REPS = 40          # × per-input: every pool input gets exactly 2 hot obs
WARMUP = 2             # rep0 = cold (recorded), rep1 = warmup (discarded)
CONC = (1, 2, 4)
GATE_RATIO = 1.10
BOOT_N = 10000
POOL_STRIDE = 101      # 10×100 class-major stratified list: coprime stride
                       # steps one class-block per input → all 10 classes at
                       # M=20 (2 per class); uniqueness asserted in spread_pool
THREAD_DEADLINE_S = 180.0
ELT_BYTES = {"W0": 4, "W2": 4, "W1": 1}

FAILS: list[str] = []
NOTES: list[str] = []


def fail(msg: str) -> None:
    FAILS.append(msg)


def modes_key(modes: list[str]) -> str:
    """Unambiguous codec key (r1 MAJOR-2: m[0] collided across W0/W1/W2)."""
    return "/".join(modes)


class WorkerConn:
    def __init__(self, host: str, port: int):
        self.sock = socket.create_connection((host, port), timeout=120)
        self.buf = b""
        self.rtt_ms = None
        self.sent = 0        # framing-inclusive bytes actually sent
        self.recv = 0        # framing-inclusive bytes actually received

    def _send_line(self, obj: dict, extra: bytes = b"") -> None:
        data = json.dumps(obj).encode() + b"\n" + extra
        self.sock.sendall(data)
        self.sent += len(data)

    def _recv_line(self) -> bytes:
        while b"\n" not in self.buf:
            chunk = self.sock.recv(1 << 20)
            if not chunk:
                raise ConnectionError("worker closed")
            self.recv += len(chunk)
            self.buf += chunk
        line, self.buf = self.buf.split(b"\n", 1)
        return line

    def _recv_n(self, n: int) -> bytes:
        while len(self.buf) < n:
            chunk = self.sock.recv(1 << 20)
            if not chunk:
                raise ConnectionError("worker closed mid-reply")
            self.recv += len(chunk)
            self.buf += chunk
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def ping(self) -> float:
        t0 = time.perf_counter()
        self._send_line({"cmd": "ping"})
        assert self._recv_line() == b"pong"
        return (time.perf_counter() - t0) * 1000

    def hello(self) -> int:
        """Server-side pid of THIS connection's worker (r5 review identity
        check — run before setup/resession/fwd on every new data
        connection)."""
        self._send_line({"cmd": "hello"})
        return json.loads(self._recv_line())["pid"]

    def setup(self, msg: dict) -> None:
        self._send_line({"cmd": "setup", **msg})
        assert self._recv_line() == b"ok", "worker setup failed"

    def resession(self, scheme: str, sess) -> None:
        self._send_line({"cmd": "resession", "scheme": scheme,
                         "sid": sess.sid.hex(),
                         "route_id": sess.route_id.hex(),
                         "z0": sess.z0.hex(),
                         "hop_key": sess.hop_keys[self.node_id].hex()})
        assert self._recv_line() == b"ok"

    def fwd(self, payload: bytes, ctx: bytes) -> tuple[dict, bytes]:
        self._send_line({"cmd": "fwd", "n_payload": len(payload),
                         "n_ctx": len(ctx)}, payload + ctx)
        head = json.loads(self._recv_line())
        n = int.from_bytes(self._recv_n(8), "big")
        return head, self._recv_n(n)

    node_id: str = ""


def session_fields(sess, own_node: str, own_key: bytes) -> dict:
    return {
        "scheme": sess.scheme, "sid": sess.sid.hex(),
        "route_id": sess.route_id.hex(), "node_ids": list(sess.node_ids),
        "mu_specs": [m.hex() for m in sess.mu_specs],
        "edge_cfgs": [{"mode": c.mode, "scale": c.scale}
                      for c in sess.edge_cfgs],
        "edge_shapes": [list(s) for s in sess.edge_shapes],
        # worker's Session reconstruction requires the registered digests
        # (Session dataclass fields) — smoke-caught: setup died with the
        # worker closing the connection when these were missing
        "registered_input_digest": sess.registered_input_digest.hex(),
        "registered_output_digest": (sess.registered_output_digest.hex()
                                     if sess.registered_output_digest else None),
        "z0": sess.z0.hex(), "hop_key": own_key.hex(),
    }


def tcp_chain(conns: list[WorkerConn], sess, a0) -> tuple[ProofBundle, bytes]:
    """One chain over TCP. Mirrors run_chain hop semantics; workers hold the
    shards and sign their own hops (ctx relayed by the orchestrator)."""
    bundle = ProofBundle(scheme=sess.scheme, sid=sess.sid, route_id=sess.route_id)
    payload = wire_bytes(sess.edge_cfgs[0], a0)
    ctx = sess.z0 if sess.scheme == "s" else b""      # f2 first-hop prev_tag b""
    for i, conn in enumerate(conns, start=1):
        head, out = conn.fwd(payload, ctx)
        p = HopProof(i=i, node_id=sess.node_ids[i - 1],
                     u=bytes.fromhex(head["u"]), v=bytes.fromhex(head["v"]),
                     mu=bytes.fromhex(head["mu"]),
                     t=bytes.fromhex(head["t"]) if head["t"] else None,
                     z=bytes.fromhex(head["z"]) if head["z"] else None)
        bundle.proofs.append(p)
        payload = out
        if sess.scheme == "s":
            ctx = p.z
        elif sess.scheme == "f2":
            ctx = p.t
    bundle.final_output_digest = bundle.proofs[-1].v
    return bundle, payload


def timed_run(deploy, scheme, sess, shards_dev, a0, conns):
    """Phase splits + (for socket deploys) MEASURED wire bytes. The e2e wall
    clock lives in the CALLER and spans session creation → verify end."""
    ph: dict = {}
    if deploy == "inproc":
        t0 = time.perf_counter()
        b, _, y = run_chain(scheme, sess, shards_dev, a0)
        ph["chain_s"] = time.perf_counter() - t0
        t1 = time.perf_counter()
        ok, r = verify(b, sess, y)
        ph["verify_s"] = time.perf_counter() - t1
        return ok, ph, b, y, r
    s0, r0 = sum(c.sent for c in conns), sum(c.recv for c in conns)
    t0 = time.perf_counter()
    for conn in conns:
        conn.resession(scheme, sess)
    ph["resession_s"] = time.perf_counter() - t0
    ph["resession_wire_sent"] = sum(c.sent for c in conns) - s0
    s1, r1 = sum(c.sent for c in conns), sum(c.recv for c in conns)
    t1 = time.perf_counter()
    b, y = tcp_chain(conns, sess, a0)
    ph["chain_s"] = time.perf_counter() - t1
    ph["chain_wire_sent"] = sum(c.sent for c in conns) - s1
    ph["chain_wire_recv"] = sum(c.recv for c in conns) - r1
    t2 = time.perf_counter()
    ok, r = verify(b, sess, y)
    ph["verify_s"] = time.perf_counter() - t2
    return ok, ph, b, y, r


def _port_open(host: str, port: int) -> bool:
    """True iff something already ACCEPTS on (host, port) — the stale-listener
    probe used before spawning tcp workers (an untracked process serving the
    target port must fail the run, never satisfy the readiness poll)."""
    try:
        s = socket.create_connection((host, port), timeout=0.5)
        s.close()
        return True
    except OSError:
        return False


def _worker_identity(host: str, port: int) -> int:
    """Ask whoever answers on (host, port) for its pid (r5 review): connect-
    success alone proves a listener exists, not WHOSE it is."""
    s = socket.create_connection((host, port), timeout=1.0)
    try:
        s.sendall(b'{"cmd": "hello"}\n')
        buf = b""
        while b"\n" not in buf:
            chunk = s.recv(4096)
            if not chunk:
                raise ConnectionError(
                    f"worker on port {port} closed without answering hello")
            buf += chunk
        return json.loads(buf.split(b"\n", 1)[0])["pid"]
    finally:
        s.close()


def _dead_worker_error(dead) -> ConnectionError:
    """Archived-log-tail error for workers that died during startup — the
    cause (e.g. the mkl-service MKL_THREADING_LAYER clash) must be readable
    from the traceback alone."""
    tails = []
    for p_, proc in dead:
        try:
            tail = (ROOT / "refine-logs" / "b4_cost" /
                    f"worker-{p_}.log").read_bytes()[-200:].decode(
                        errors="replace").strip()
        except OSError:
            tail = "<no log>"
        tails.append(f"port {p_} rc={proc.returncode}: {tail}")
    return ConnectionError("worker(s) died during startup — "
                           + " | ".join(tails))


def _await_workers(ports, spawned, timeout_s: float = 60.0) -> None:
    """Poll-connect until every spawned worker accepts (torch import + model
    load takes seconds; a fixed sleep raced — smoke-caught).

    Spawn-health discipline (official-run post-mortem + r5 review): readiness
    is (a) every port accepting, (b) each answerer's hello pid == the Popen
    pid we spawned (a foreign listener that took the port after the pre-spawn
    stale guard must fail here, never satisfy the poll), (c) a final
    liveness re-check right before returning. A worker that DIED during
    startup fails the run immediately, with its archived log tail."""
    t0 = time.time()
    pending = list(ports)
    expected = {p_: proc.pid for p_, proc in spawned}
    while pending and time.time() - t0 < timeout_s:
        dead = [(p_, proc) for p_, proc in spawned
                if proc.poll() is not None]
        if dead:
            raise _dead_worker_error(dead)
        for host, port in list(pending):
            try:
                s = socket.create_connection((host, port), timeout=1.0)
                s.close()
                pending.remove((host, port))
            except OSError:
                pass
        if pending:
            time.sleep(0.3)
    if pending:
        raise ConnectionError(f"workers not ready within {timeout_s}s: {pending}")
    for host, port in ports:
        got = _worker_identity(host, port)
        if got != expected[port]:
            raise ConnectionError(
                f"worker on port {port} IDENTITY MISMATCH: hello pid {got} "
                f"!= spawned pid {expected[port]} — an untracked process is "
                f"answering on this port; refusing to measure against it")
    dead = [(p_, proc) for p_, proc in spawned if proc.poll() is not None]
    if dead:
        raise _dead_worker_error(dead)


def proof_bytes(p: HopProof) -> int:
    return len(p.u) + len(p.v) + len(p.mu) + (len(p.t) if p.t else 0) \
        + (len(p.z) if p.z else 0)


def bundle_sizes(bundle: ProofBundle, modes: list[str], shapes) -> dict:
    """O(N) proof bytes (actual field bytes) + the O(N²) prefix-forward
    figure as an ANALYTIC estimate (r1 MAJOR-4: this deployment is
    central-collection; the prefix-forward number is NOT measured here)."""
    n = len(bundle.proofs)
    pfs = [proof_bytes(p) for p in bundle.proofs]
    payloads = [ELT_BYTES[modes[i]] * int(np.prod(shapes[i]))
                for i in range(1, n + 1)]
    prefix_total = sum((i + 1) * pfs[i] + payloads[i] for i in range(n))
    return {"n": n, "proof_bytes_total": int(sum(pfs)),
            "proof_bytes_per_hop": [int(x) for x in pfs],
            "payload_bytes_per_edge": [int(x) for x in payloads],
            "prefix_forward_bytes_analytic": int(prefix_total),
            "analytic_note": ("prefix-forwarding architecture estimate "
                              "(per hop: full proof prefix + output payload, "
                              "final delivery included) — NOT measured in "
                              "this central-collection deployment")}


def spread_pool(strat: list[int], m: int) -> list[int]:
    """Class-spread deterministic input pool (r1 MINOR: stride-101 over the
    10×100 class-major stratified list; uniqueness asserted, classes
    archived — smoke-caught: stride 37 against 100-wide class blocks kept
    the pool single-class early on)."""
    if len(set(strat)) != len(strat):
        fail("stratified index list has duplicates — pool construction invalid")
    pool = [strat[(i * POOL_STRIDE) % len(strat)] for i in range(m)]
    if len(set(pool)) != m:
        fail(f"input pool has duplicates (stride {POOL_STRIDE} vs list "
             f"len {len(strat)}) — refusing to run on a degenerate pool")
    return pool


class _ReqState:
    """Per-request terminal-state cell (r3 MAJOR: the check-then-act slot
    protocol raced — a late completion could overwrite the timeout sentinel,
    counts could contradict samples, and a request finishing after the
    deadline but before the coordinator looked was reported as a success).

    Exactly one transition — publish() or mark_timeout() — wins, under this
    cell's own lock. Publication is an OFFICIAL result only if the request
    completed by the ABSOLUTE monotonic deadline captured before thread
    creation; completing after the deadline is a TIMEOUT whose late row is
    kept as a diagnostic. After mark_timeout() the terminal state is
    immutable, so the coordinator's snapshot needs no further locking."""

    __slots__ = ("idx", "deadline", "lock", "final", "late")

    def __init__(self, idx: int, deadline: float):
        self.idx = idx
        self.deadline = deadline            # absolute time.monotonic() value
        self.lock = threading.Lock()
        self.final: tuple | None = None     # ("done", row) | ("timeout",)
        self.late: tuple | None = None      # diagnostic-only late row

    def publish(self, row) -> None:
        with self.lock:
            if self.final is not None:
                self.late = row             # lost the race — diagnostic only
                return
            if time.monotonic() <= self.deadline:
                self.final = ("done", row)
            else:
                self.final = ("timeout",)
                self.late = row             # completed, but after deadline

    def mark_timeout(self) -> None:
        with self.lock:
            if self.final is None:
                self.final = ("timeout",)


def _late_diag(late: tuple | None) -> dict | None:
    """Small diagnostic summary of a late/overwritten row — never official."""
    if late is None:
        return None
    return {"ok": bool(late[1]), "e2e_s": late[2],
            "note": (late[5] or "")[:60]}


def _request_task(ctx, k, idx, state: _ReqState):
    """One honest request (r2 MAJOR-1 + r3 MAJOR): the ENTIRE per-rep context
    arrives as an explicit Thread argument tuple — deploy, scheme, modes,
    steps, shards, shards_dev, conn-set SNAPSHOT, inputs — so a
    late-completing thread from rep r resolves its own rep's objects, never
    the re-bound state of rep r+1 (Python closures capture variables, not
    values). The result is PUBLISHED through the per-request terminal cell,
    which alone decides official-vs-timeout-vs-late."""
    deploy, scheme, modes, steps, shards, shards_dev, conns, inputs = ctx
    t_start = time.perf_counter()
    try:
        a0 = inputs[idx]
        # r1 MAJOR-1: the e2e clock spans session creation → verify end
        # (the frozen gate metric; phase splits are interpretation columns)
        t0 = time.perf_counter()
        sess = build_real_session(scheme, shards, a0, modes, steps,
                                  seed=7100 + idx)
        ph = {"session_s": time.perf_counter() - t0}
        ok, ph2, b, y, reason = timed_run(deploy, scheme, sess, shards_dev,
                                          a0, conns[k] if conns else None)
        ph.update(ph2)
        row = (idx, ok, time.perf_counter() - t_start, ph, b, reason)
    except Exception as e:  # noqa: BLE001
        row = (idx, False, time.perf_counter() - t_start,
               {"exc": f"{type(e).__name__}: {e}"}, None,
               f"EXC {type(e).__name__}: {e}")
    state.publish(row)


def _build_conn_sets(deploy, ports, sess0, n, dev, count, ping_first=False,
                     pid_map: dict[int, int] | None = None):
    """Build `count` independent connection sets (one per concurrent chain).
    Called once per config and AGAIN after any timeout retires a set (r2
    MAJOR-1: a socket with a possibly-still-running request is never reused;
    the old set is closed and a fresh one takes its place).

    Identity discipline (r5 review): with pid_map (local tcp spawns), EVERY
    new data connection — initial sets and post-timeout rebuilds alike —
    verifies the answerer's hello pid against the spawned Popen pid BEFORE
    setup/measurement; a mismatch is an immediate hard failure (an untracked
    process must never receive a request). pid_map=None (multihost) skips the
    check — remote processes are not our spawns (disclosed)."""
    sets: list[list[WorkerConn]] = []
    for k in range(count):
        cset = []
        for i, (host, port) in enumerate(ports, start=1):
            conn = WorkerConn(host, port)
            if pid_map is not None:
                got = conn.hello()
                if got != pid_map[port]:
                    try:
                        conn.sock.close()
                    except OSError:
                        pass
                    raise ConnectionError(
                        f"worker on port {port} IDENTITY MISMATCH on data "
                        f"connection: hello pid {got} != spawned pid "
                        f"{pid_map[port]} — an untracked process is answering; "
                        f"refusing to send requests to it")
            conn.node_id = sess0.node_ids[i - 1]
            conn.setup({
                "n": n, "hop": i,
                "node_id": sess0.node_ids[i - 1],
                "device": dev,
                "session": session_fields(
                    sess0, sess0.node_ids[i - 1],
                    sess0.hop_keys[sess0.node_ids[i - 1]])})
            if ping_first and k == 0:
                conn.rtt_ms = conn.ping()
            cset.append(conn)
        sets.append(cset)
    return sets


def _retire_conn_sets(conn_sets) -> None:
    """Close a retired connection set best-effort (a late daemon thread may
    still hold one of these sockets; its row lands in its own request's
    terminal cell as a late diagnostic, never in official records)."""
    for cset in conn_sets:
        for conn in cset:
            try:
                conn.sock.close()
            except OSError:
                pass


def evaluate_gates(samples, batches, deploys, ns, codec_arms,
                   m_inputs, official, skipped=frozenset()):
    """Gate + throughput + raw-latency evaluation, separated from I/O so the
    reviews' negative controls (mixed-codec dilution, insufficient pairs,
    warmup-in-hot-throughput) can run as unit-level probes on synthetic
    samples.

    Phase discipline (r2 MAJOR-2): batch/sample filters use the explicit
    `phase` field ("cold"/"warmup"/"hot") — `not cold` alone let rep-1
    warmup batches into hot statistics. Throughput medians are computed over
    PER-BATCH rates (attempted = conc/wall, completed, succeeded = n_ok/wall)
    so an incomplete batch can never report the full-concurrency rate as its
    success throughput.

    r3 MINOR: `skipped` carries (deploy, n) arms that were deliberately NOT
    EXECUTED (e.g. multihost with no endpoint group for that N). Those arms
    keep their NOT EXECUTED note and never produce INSUFFICIENT PAIRS
    failures — only arms that RAN and lack samples are judged incomplete.

    Returns (gate_rows, thr_rows, lat_rows); gate failures append to FAILS
    only when official (smoke reports structure, never claims the gate).
    """
    thr_rows = []
    for deploy in deploys:
        for n in ns:
            if (deploy, n) in skipped:
                continue        # NOT EXECUTED — no empty rows, no failures
            for modes in codec_arms[n]:
                key = modes_key(modes)
                for scheme in SCHEMES:
                    for c in CONC:
                        hot = [b for b in batches
                               if b["deploy"] == deploy and b["n"] == n
                               and b["modes"] == key and b["scheme"] == scheme
                               and b["conc"] == c and b["phase"] == "hot"]
                        if hot:
                            walls = [b["batch_wall_s"] for b in hot]
                            thr_rows.append({
                                "deploy": deploy, "n": n, "modes": key,
                                "scheme": scheme, "conc": c,
                                "n_hot_batches": len(hot),
                                "median_batch_wall_s": float(
                                    np.median(walls)),
                                "thr_attempted": float(np.median(
                                    [c / b["batch_wall_s"] for b in hot])),
                                "thr_completed": float(np.median(
                                    [b["completed"] / b["batch_wall_s"]
                                     for b in hot])),
                                "throughput_req_per_s": float(np.median(
                                    [b["n_ok"] / b["batch_wall_s"]
                                     for b in hot]))})
    lat_rows = []
    for deploy in deploys:
        for n in ns:
            if (deploy, n) in skipped:
                continue
            for modes in codec_arms[n]:
                key = modes_key(modes)
                for scheme in SCHEMES:
                    for c in CONC:
                        row = {"deploy": deploy, "n": n, "modes": key,
                               "scheme": scheme, "conc": c}
                        for phase in ("hot", "cold"):
                            d = [s["e2e_s"] for s in samples
                                 if (s["deploy"] == deploy and s["n"] == n
                                     and s["modes"] == key
                                     and s["scheme"] == scheme
                                     and s["conc"] == c
                                     and s["phase"] == phase and s["ok"])]
                            row[f"{phase}_n"] = len(d)
                            row[f"{phase}_p50_ms"] = (float(np.quantile(d, .5))
                                                      * 1000 if d else None)
                            row[f"{phase}_p95_ms"] = (float(np.quantile(d, .95))
                                                      * 1000 if d else None)
                        lat_rows.append(row)
    gate_rows = []
    for deploy in deploys:
        for n in ns:
            if (deploy, n) in skipped:
                gate_rows.append({"deploy": deploy, "n": n,
                                  "scheme": None, "modes": None,
                                  "status": "NOT EXECUTED"})
                continue
            w0 = modes_key(codec_arms[n][0])      # the all-W0 arm ONLY

            def lat(scheme):
                per_input = {}
                for s in samples:
                    if (s["deploy"] == deploy and s["n"] == n
                            and s["modes"] == w0 and s["scheme"] == scheme
                            and s["conc"] == 1 and s["phase"] == "hot"
                            and s["ok"]):
                        per_input.setdefault(s["input"], []).append(s["e2e_s"])
                return {i: float(np.median(v))
                        for i, v in per_input.items()}

            def raw_p95(scheme):
                d = [s["e2e_s"] for s in samples
                     if (s["deploy"] == deploy and s["n"] == n
                         and s["modes"] == w0 and s["scheme"] == scheme
                         and s["conc"] == 1 and s["phase"] == "hot"
                         and s["ok"])]
                return float(np.quantile(d, 0.95)) * 1000 if d else None

            base = lat("plain")
            for sch in ("f2", "s"):
                tre = lat(sch)
                common = sorted(set(base) & set(tre))
                if len(common) < max(3, m_inputs // 2):
                    gate_rows.append({"deploy": deploy, "n": n,
                                      "scheme": sch, "modes": w0,
                                      "status": "INSUFFICIENT PAIRS",
                                      "n_pairs": len(common)})
                    if official:
                        # r1 MAJOR-3: incomplete official run, not a quiet pass
                        fail(f"gate {deploy}/N={n}/{sch}: INSUFFICIENT PAIRS "
                             f"({len(common)} < {max(3, m_inputs // 2)}) — "
                             f"official run incomplete")
                    continue
                obs_counts = {i: len([1 for s in samples
                                      if s["deploy"] == deploy and s["n"] == n
                                      and s["modes"] == w0
                                      and s["scheme"] == sch and s["conc"] == 1
                                      and s["phase"] == "hot" and s["ok"]
                                      and s["input"] == i]) for i in common}
                ratios = np.array([tre[i] / base[i] for i in common])
                med = float(np.median(ratios))
                rng = np.random.default_rng(0)
                idx = rng.integers(0, len(ratios), (BOOT_N, len(ratios)))
                boots = np.median(ratios[idx], axis=1)
                upper = float(np.quantile(boots, 0.95))
                gate_rows.append({
                    "deploy": deploy, "n": n, "scheme": sch, "modes": w0,
                    "n_pairs": len(common),
                    "hot_obs_per_input_min": int(min(obs_counts.values())),
                    "median_ratio": med, "ci95_upper": upper,
                    "plain_p95_ms": raw_p95("plain"),
                    "sch_p95_ms": raw_p95(sch),
                    "evaluated": official})
                if official and upper > GATE_RATIO:
                    fail(f"gate {deploy}/N={n}/{sch}: paired median ratio "
                         f"CI95 upper {upper:.3f} > {GATE_RATIO}")
    return gate_rows, thr_rows, lat_rows


def main() -> int:
    global M_INPUTS, HOT_REPS, CONC
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--deploy", default="inproc,tcp")
    ap.add_argument("--hosts", default="",
                    help="multihost endpoints: a flat list host:port,... "
                         "(applies to the N it matches) OR per-N groups "
                         "'3=h:p,h:p;5=...' so one invocation covers "
                         "N={3,5,10} (r2 non-blocking: a single flat list "
                         "cannot satisfy several N at once); without it the "
                         "arm is recorded NOT EXECUTED, never faked")
    ap.add_argument("--smoke", action="store_true",
                    help="explicit reduced scale (N=3, 4 inputs, 3 reps, "
                         "concurrency {1}); frozen gates NOT claimed")
    args = ap.parse_args()
    if args.device != "cpu":
        # r1 MINOR: recv_tensor returns CPU tensors — CUDA is not a supported
        # path in this suite; refuse up front instead of mis-running it
        print(f"ERROR: --device {args.device} unsupported (cpu only)")
        return 2
    dev = args.device
    if args.smoke:
        M_INPUTS, HOT_REPS, CONC = 4, 3, (1,)
    deploys = [d.strip() for d in args.deploy.split(",") if d.strip()]
    hosts_map: dict[int, list[str]] = {}
    if args.hosts:
        if "=" in args.hosts:
            for grp in args.hosts.split(";"):
                g = grp.strip()
                if not g:
                    continue
                nn, hs = g.split("=", 1)
                hosts_map[int(nn)] = [h.strip() for h in hs.split(",")
                                      if h.strip()]
        else:
            # r3 MINOR: a flat list is an endpoint group for EXACTLY the N it
            # matches — never a fallback applied to every N (the old fallback
            # turned "no group for N=5" into a confusing "3 endpoints for
            # N=5" count error instead of an honest NOT EXECUTED)
            flat = [h.strip() for h in args.hosts.split(",") if h.strip()]
            hosts_map[len(flat)] = flat
    if "tcp" in deploys and args.hosts:
        # r1 MAJOR-5: tcp is the LOCALHOST arm by definition; remote
        # endpoints belong to multihost — refuse the contradictory combo
        print("ERROR: tcp deploy is localhost-only; use --deploy multihost "
              "with --hosts for remote endpoints")
        return 2
    if "multihost" in deploys and not args.hosts:
        NOTES.append("multihost arm NOT EXECUTED: no --hosts given (recorded, "
                     "not faked as a deployment)")
        deploys = [d for d in deploys if d != "multihost"]
    if not deploys:
        # r1 MAJOR-5: refusing up front beats silently "running" nothing
        print("ERROR: no runnable deployment after filtering "
              "(multihost needs --hosts host:port,... with exactly N)")
        return 2

    strat = stratified_test_indices()
    pool = spread_pool(strat, M_INPUTS)
    from torchvision.datasets import CIFAR10
    from spac.tests.run_context import cifar_root
    from torchvision.transforms import Compose, Normalize, ToTensor
    tf = Compose([ToTensor(), Normalize(MEAN, STD)])
    ds = CIFAR10(str(cifar_root()), train=False, transform=tf)
    inputs = [ds[i][0].unsqueeze(0) for i in pool]
    pool_classes = [int(ds[i][1]) for i in pool]

    env = {"device": dev, "deployments": list(deploys),
           "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
           "cpu_count": os.cpu_count(),
           "torch_num_threads": torch.get_num_threads(),
           "worker_bind": {"tcp": "127.0.0.1 (loopback; r1 MINOR)",
                           "multihost": "chosen by each remote operator "
                                        "(unknown to this orchestrator)"},
           "worker_identity_check": "tcp arm: worker hello pid matched "
                                    "against the spawned Popen pid on "
                                    "EVERY new data connection (readiness, "
                                    "initial sets, post-timeout rebuilds); "
                                    "multihost: remote processes are not "
                                    "our spawns — check skipped (disclosed)",
           "input_pool": [int(i) for i in pool],
           "input_pool_classes": pool_classes}
    try:
        env["cpu_governor"] = open(
            "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read().strip()
    except OSError:
        env["cpu_governor"] = "unknown"
    try:
        env["cpu_model"] = subprocess.run(
            ["grep", "-m1", "model name", "/proc/cpuinfo"],
            capture_output=True, text=True).stdout.split(":")[-1].strip()
    except Exception:  # noqa: BLE001
        env["cpu_model"] = "unknown"

    ns = [3] if args.smoke else [3, 5, 10]
    codec_arms = {3: [["W0"] * 4], 5: [["W0"] * 6,
                                       ["W0", "W1", "W1", "W1", "W1", "W1"],
                                       ["W0", "W2", "W2", "W2", "W2", "W2"]],
                  10: [["W0"] * 11]}

    samples: list[dict] = []
    batches: list[dict] = []
    # r3 MINOR: arms deliberately not executed (multihost N without an
    # endpoint group) — kept out of gate/thr/lat evaluation so they never
    # surface as INSUFFICIENT PAIRS, only as their NOT EXECUTED note
    skipped_ns: set[tuple] = set()
    size_rows: list[dict] = []
    procs: list[subprocess.Popen] = []
    all_threads: list[threading.Thread] = []
    port_base = [18600]

    try:
        for deploy in deploys:
            for n in ns:
                model, shards, _, _ = load_split_model(n)
                shards_dev = [sh.to(dev).eval() for sh in shards]
                steps, sanity, shapes = calibrate_edge_steps(n, device="cpu")
                if deploy == "multihost":
                    # r2 non-blocking + r3 MINOR: resolve THIS N's endpoint
                    # group up front (per-N groups; a flat list is keyed to
                    # its own length — no cross-N fallback)
                    raw = hosts_map.get(n)
                    if not raw:
                        NOTES.append(f"multihost N={n}: no endpoint group for "
                                     f"this N — arm recorded NOT EXECUTED "
                                     f"for this N (not faked)")
                        skipped_ns.add((deploy, n))
                        continue
                for modes in codec_arms[n]:
                    key = modes_key(modes)
                    conn_sets: list[list[WorkerConn]] = []
                    ports: list[tuple[str, int]] = []
                    # r5 review: port → spawned Popen pid for the local tcp
                    # arm; every new data connection verifies identity
                    # against this map before any request is sent
                    pid_map: dict[int, int] = {}
                    sess0 = None
                    if deploy in ("tcp", "multihost"):
                        if deploy == "tcp":
                            port_base[0] += 20      # unique ports per config
                            ports = [(f"127.0.0.1", port_base[0] + i)
                                     for i in range(1, n + 1)]
                            # spawn from THIS file's real location (not the
                            # possibly-redirected ROOT — smoke-caught);
                            # worker stdout/stderr archived per port so a
                            # crashed worker is diagnosable from products
                            worker_py = Path(__file__).resolve().with_name(
                                "b4_worker.py")
                            wlog_dir = ROOT / "refine-logs" / "b4_cost"
                            wlog_dir.mkdir(parents=True, exist_ok=True)
                            # stale-listener guard: this arm's ports must be
                            # FREE before we spawn — an untracked process
                            # already accepting on them would satisfy the
                            # readiness poll and silently serve the whole arm
                            # (official-run post-mortem 2026-10-07: orphan
                            # workers from an earlier run did exactly that
                            # while every fresh spawn died pre-bind)
                            busy = [p_ for h_, p_ in ports
                                    if _port_open(h_, p_)]
                            if busy:
                                fail(f"tcp {key}: port(s) {busy} already "
                                     f"accepting connections from an "
                                     f"untracked process — refusing to run "
                                     f"this arm against a stale listener "
                                     f"(kill it and rerun)")
                                continue
                            spawned = []
                            for host, port in ports:
                                wlog = open(wlog_dir /
                                            f"worker-{port}.log", "wb")
                                proc = subprocess.Popen(
                                    [sys.executable, str(worker_py),
                                     str(port)],
                                    stdout=wlog, stderr=subprocess.STDOUT)
                                procs.append(proc)
                                spawned.append((port, proc))
                                pid_map[port] = proc.pid
                            _await_workers(ports, spawned, timeout_s=120.0)
                        else:
                            endpoints = [(h.split(":")[0], int(h.split(":")[1]))
                                         for h in hosts_map[n]]
                            if len(endpoints) != n:
                                fail(f"multihost: {len(endpoints)} endpoints "
                                     f"for N={n} — need exactly N")
                                continue
                            ports = endpoints
                            env.setdefault("multihost_endpoints", []).append(
                                {"n": n, "modes": key,
                                 "endpoints": [f"{h}:{p}" for h, p in ports],
                                 "trust": "trusted network; transport "
                                          "security is the deployer's "
                                          "responsibility (disclosed)"})
                        sess0 = build_real_session("f2", shards, inputs[0],
                                                   modes, steps, seed=7100)
                        conn_sets = _build_conn_sets(
                            deploy, ports, sess0, n, dev, max(CONC),
                            ping_first=True,
                            pid_map=pid_map if deploy == "tcp" else None)
                        env.setdefault("tcp_rtt_ms", []).extend(
                            round(c.rtt_ms, 3) for c in conn_sets[0])
                    conns_poisoned = False
                    for scheme in SCHEMES:
                        for c in CONC:
                            for rep in range(HOT_REPS + WARMUP):
                                cold = rep == 0
                                phase = ("cold" if cold else
                                         "warmup" if rep < WARMUP else "hot")
                                idxs = ([rep % M_INPUTS] if c == 1 else
                                        [(rep + k) % M_INPUTS for k in range(c)])
                                if conn_sets and conns_poisoned:
                                    # r2 MAJOR-1: retire sockets that a
                                    # timed-out request may still hold; the
                                    # next batch runs on a fresh set
                                    # (r5: the rebuilt connections re-verify
                                    # worker identity — every new data
                                    # connection checks hello pid)
                                    _retire_conn_sets(conn_sets)
                                    conn_sets = _build_conn_sets(
                                        deploy, ports, sess0, n, dev,
                                        max(CONC),
                                        pid_map=pid_map if deploy == "tcp"
                                        else None)
                                    conns_poisoned = False
                                    conns_rebuilt = True
                                else:
                                    conns_rebuilt = False
                                # r2 MAJOR-1: the FULL per-rep context is a
                                # frozen tuple — no closure over loop-rebound
                                # state, so a late thread from this rep can
                                # only ever touch this rep's objects
                                ctx = (deploy, scheme, modes, steps, shards,
                                       shards_dev,
                                       list(conn_sets) if conn_sets else None,
                                       inputs)
                                # r3 MAJOR: ONE absolute monotonic deadline
                                # for the whole batch, fixed BEFORE thread
                                # creation and carried by every request's
                                # terminal cell — publication compares against
                                # THIS deadline, never against slot emptiness
                                # alone, so a request finishing after it can
                                # never be reported as a success even if the
                                # coordinator looks late
                                deadline = time.monotonic() + THREAD_DEADLINE_S
                                states = [_ReqState(idx, deadline)
                                          for idx in idxs]
                                t_batch = time.perf_counter()
                                threads = [threading.Thread(
                                    target=_request_task, daemon=True,
                                    args=(ctx, k, idx, states[k]))
                                    for k, idx in enumerate(idxs)]
                                all_threads.extend(threads)
                                for t in threads:
                                    t.start()
                                for t in threads:
                                    t.join(timeout=max(
                                        0.0, deadline - time.monotonic()))
                                batch_wall = time.perf_counter() - t_batch
                                # r3 MAJOR: freeze every cell's terminal
                                # state under its lock, then derive ALL batch
                                # statistics from that snapshot alone
                                for st in states:
                                    st.mark_timeout()
                                alive = [k for k, t in enumerate(threads)
                                         if t.is_alive()]
                                finals = [st.final for st in states]
                                completed = sum(1 for f in finals
                                                if f[0] == "done")
                                n_ok = sum(1 for f in finals
                                           if f[0] == "done" and f[1][1])
                                timed_out = sum(1 for f in finals
                                                if f[0] == "timeout")
                                # r3 consistency assertions (prescription 4):
                                # exactly one terminal state per request;
                                # success and timeout mutually exclusive
                                if completed + timed_out != c:
                                    fail(f"{deploy}/{key}/{scheme}/c{c}/rep"
                                         f"{rep}: terminal-state accounting "
                                         f"broken ({completed} done + "
                                         f"{timed_out} timeout != {c})")
                                if n_ok > completed:
                                    fail(f"{deploy}/{key}/{scheme}/c{c}/rep"
                                         f"{rep}: n_ok {n_ok} > completed "
                                         f"{completed}")
                                if timed_out:
                                    n_late = sum(1 for st in states
                                                 if st.late is not None)
                                    fail(f"{deploy}/{key}/{scheme}/c{c}/rep"
                                         f"{rep}: {timed_out} request(s) "
                                         f"TIMED OUT (>{THREAD_DEADLINE_S}s; "
                                         f"alive_at_join={len(alive)}, "
                                         f"late_completions={n_late})")
                                    conns_poisoned = True
                                batches.append({
                                    "deploy": deploy, "n": n, "modes": key,
                                    "scheme": scheme, "conc": c, "rep": rep,
                                    "cold": cold, "phase": phase,
                                    "batch_wall_s": batch_wall,
                                    "completed": completed, "n_ok": n_ok,
                                    "timed_out": timed_out,
                                    "conns_rebuilt_after": conns_rebuilt})
                                # r1 MAJOR-3 + r2/r3: EVERY honest request
                                # must be accepted — rejects/exceptions/timeouts
                                # are suite failures whose records are archived
                                # UNCONDITIONALLY (warmup included; only the
                                # phase decides what enters statistics); a
                                # late completion is archived as a diagnostic
                                # on the timeout record, never as a success
                                sample_ok = 0
                                for k, f_ in enumerate(finals):
                                    st = states[k]
                                    if f_[0] == "timeout":
                                        fail(f"{deploy}/{key}/{scheme}/c{c}/"
                                             f"rep{rep}/slot{k}: no official "
                                             f"result by the deadline "
                                             f"(timed out; alive_at_join="
                                             f"{k in alive})")
                                        samples.append({
                                            "deploy": deploy, "n": n,
                                            "modes": key, "scheme": scheme,
                                            "conc": c,
                                            "input": int(idxs[k]), "rep": rep,
                                            "cold": cold, "phase": phase,
                                            "ok": False, "e2e_s": None,
                                            "reason": "no official result by "
                                                      "the deadline (timed "
                                                      "out)",
                                            "timed_out": True,
                                            "late_result_diag": _late_diag(
                                                st.late)})
                                        continue
                                    idx, ok, e2e, ph, b, reason = f_[1]
                                    if not ok:
                                        fail(f"{deploy}/{key}/{scheme}/c{c}/"
                                             f"rep{rep}/input{idx}: honest "
                                             f"request NOT accepted: {reason}")
                                    samples.append({
                                        "deploy": deploy, "n": n,
                                        "modes": key, "scheme": scheme,
                                        "conc": c, "input": int(idx),
                                        "rep": rep, "cold": cold,
                                        "phase": phase, "ok": ok,
                                        "e2e_s": e2e,
                                        "reason": None if ok else reason,
                                        **ph})
                                    sample_ok += int(bool(ok))
                                if sample_ok != n_ok:
                                    fail(f"{deploy}/{key}/{scheme}/c{c}/rep"
                                         f"{rep}: sample success count "
                                         f"{sample_ok} != n_ok {n_ok} "
                                         f"(terminal-state consistency)")
                                r0 = finals[0]
                                if rep == WARMUP and c == CONC[0] \
                                        and r0[0] == "done" and r0[1][4]:
                                    size_rows.append({
                                        "deploy": deploy, "n": n,
                                        "modes": key, "scheme": scheme,
                                        **bundle_sizes(r0[1][4], modes,
                                                       shapes),
                                        "measured_chain_wire_sent": (
                                            r0[1][3].get("chain_wire_sent")),
                                        "measured_chain_wire_recv": (
                                            r0[1][3].get("chain_wire_recv"))})
                    for cset in conn_sets:
                        for conn in cset:
                            conn.sock.close()
    finally:
        # r3: ONE global grace window (not per-thread 5s joins, which could
        # total 5s × threads). Records are already frozen by the per-request
        # terminal cells, so this is purely for clean teardown: a daemon
        # still inside native code at interpreter exit aborts the process.
        # This does NOT cancel native calls — no process-level hard deadline
        # is claimed; a thread still alive after the window is honestly
        # recorded as non-drained (its writes can no longer touch any
        # official record).
        grace_end = time.monotonic() + 5.0
        undrained = 0
        for t in all_threads:
            t.join(timeout=max(0.0, grace_end - time.monotonic()))
            if t.is_alive():
                undrained += 1
        if undrained:
            NOTES.append(f"{undrained} request thread(s) still alive after "
                         f"the 5s global drain window — abandoned (records "
                         f"already frozen by terminal cells; no process-level "
                         f"hard deadline is claimed)")
        env["request_threads_drained"] = undrained == 0
        for p in procs:
            p.terminate()

    # -------- gate + throughput + latency (r1 MAJOR-6 / r2 MAJOR-2) ---------
    gate_rows, thr_rows, lat_rows = evaluate_gates(samples, batches, deploys,
                                                   ns, codec_arms, M_INPUTS,
                                                   official=not args.smoke,
                                                   skipped=skipped_ns)
    counts = {"batches": len(batches),
              "requests_attempted": int(sum(b["conc"] for b in batches)),
              "requests_completed": int(sum(b["completed"] for b in batches)),
              "requests_ok": int(sum(b["n_ok"] for b in batches)),
              "requests_timed_out": int(sum(b["timed_out"] for b in batches))}

    ts = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = ROOT / "refine-logs" / "b4_cost"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"run_id": f"b4-cost-{ts}", "generated_utc": ts,
               "smoke": bool(args.smoke), "env": env, "gates": gate_rows,
               "throughput": thr_rows, "raw_latency": lat_rows, "counts":
               counts, "sizes": size_rows, "notes": NOTES, "fails": FAILS,
               "params": {"M_INPUTS": M_INPUTS, "HOT_REPS": HOT_REPS,
                          "WARMUP": WARMUP, "CONC": list(CONC),
                          "deployments": deploys,
                          "pool_stride": POOL_STRIDE}}
    (out_dir / f"results-{ts}.json").write_text(json.dumps(payload, indent=2,
                                                           default=str))
    (ROOT / "refine-logs" / "b4_cost_results.json").write_text(
        json.dumps(payload, indent=2, default=str))
    (out_dir / f"samples-{ts}.jsonl").write_text(
        "\n".join(json.dumps(s) for s in samples))
    (out_dir / f"batches-{ts}.jsonl").write_text(
        "\n".join(json.dumps(b) for b in batches))

    lines = [
        "# B4 — 成本与部署矩阵（冻结计划 §5）", "",
        f"**Run**: b4-cost-{ts}"
        + ("（SMOKE 缩样——冻结门槛不宣称）" if args.smoke else "")
        + f" | 部署 {deploys}（multihost 未给 --hosts 时如实记 NOT EXECUTED）"
        f" | 输入池 {M_INPUTS}（类分布 {env['input_pool_classes']}）"
        f" | 热 {HOT_REPS} | 并发 {list(CONC)} | 设备 cpu（唯一支持路径）"
        f" | 批次 {counts['batches']}、尝试请求 {counts['requests_attempted']}"
        f"、完成 {counts['requests_completed']}、成功"
        f" {counts['requests_ok']}、超时 {counts['requests_timed_out']}"
        "（批次≠请求数——并发批次的请求数为并发度）", "",
        "## 配对中位验收延迟（热、并发 1、仅 W0 臂；e2e 含会话创建；"
        "门槛 CI95 上界 ≤ 1.10）", "",
        "| 部署 | N | 方案 | 配对数 | 每输入热观测(最小) | 中位比率 | CI95 上界"
        " | Plain p95 (ms) | 方案 p95 (ms) |", "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in gate_rows:
        if r.get("status") == "NOT EXECUTED":
            lines.append(f"| {r['deploy']} | {r['n']} | — | — | — | — |"
                         f" NOT EXECUTED（无该 N 端点组，如实记录） | — | — |")
        elif "median_ratio" in r:
            lines.append(f"| {r['deploy']} | {r['n']} | {r['scheme']} |"
                         f" {r['n_pairs']} | {r['hot_obs_per_input_min']} |"
                         f" {r['median_ratio']:.3f} | {r['ci95_upper']:.3f} |"
                         f" {(r['plain_p95_ms'] or 0):.1f} |"
                         f" {(r['sch_p95_ms'] or 0):.1f} |")
        else:
            lines.append(f"| {r['deploy']} | {r['n']} | {r['scheme']} |"
                         f" {r['n_pairs']} | — | — | 配对不足 — | — | — |")
    lines += ["", "## 并发吞吐（仅热批次；三列吞吐=按批次中位：尝试=并发/wall、"
              "完成=completed/wall、成功=n_ok/wall——失败/超时批次不可能按满额"
              "并发报成功吞吐；worker 进程内计算串行——单 shard/主机真实排队，"
              "如实建模）", "",
              "| 部署 | N | codec | 方案 | 并发 | 热批次数 | 批次 wall 中位 (s)"
              " | 尝试 (req/s) | 完成 (req/s) | 成功 (req/s) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in thr_rows:
        lines.append(f"| {r['deploy']} | {r['n']} | {r['modes']} |"
                     f" {r['scheme']} | {r['conc']} | {r['n_hot_batches']} |"
                     f" {r['median_batch_wall_s']:.3f} |"
                     f" {r['thr_attempted']:.2f} | {r['thr_completed']:.2f} |"
                     f" {r['throughput_req_per_s']:.2f} |")
    lines += ["", "## 原始请求延迟（每配置×并发；热/冷分列；p50/p95 取自原始"
              "单请求时长，非配对中位；e2e 含会话创建）", "",
              "| 部署 | N | codec | 方案 | 并发 | 热 n | 热 p50 (ms) | 热 p95 (ms)"
              " | 冷 n | 冷 p50 (ms) | 冷 p95 (ms) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in lat_rows:
        def _c(x):
            return f"{x:.1f}" if x is not None else "—"
        lines.append(f"| {r['deploy']} | {r['n']} | {r['modes']} |"
                     f" {r['scheme']} | {r['conc']} | {r['hot_n']} |"
                     f" {_c(r['hot_p50_ms'])} | {_c(r['hot_p95_ms'])} |"
                     f" {r['cold_n']} | {_c(r['cold_p50_ms'])} |"
                     f" {_c(r['cold_p95_ms'])} |")
    lines += ["", "## 证明大小 O(N) 实测 vs 前缀转发 O(N²) 解析估计"
              "（本部署=中心汇集，前缀列非实测）", "",
              "| 部署 | N | codec | 方案 | 证明字节合计 | 前缀转发解析估计 (B)"
              " | 实测线载 sent/recv (B) |", "|---|---|---|---|---|---|---|"]
    for r in size_rows:
        ms = (f"{r['measured_chain_wire_sent']}/"
              f"{r['measured_chain_wire_recv']}"
              if r["measured_chain_wire_sent"] is not None else "—(inproc)")
        lines.append(f"| {r['deploy']} | {r['n']} | {r['modes']} |"
                     f" {r['scheme']} | {r['proof_bytes_total']} |"
                     f" {r['prefix_forward_bytes_analytic']} | {ms} |")
    lines += ["", "**注**: 计时分相报告（session/resession/chain/verify 各列），"
              "e2e=会话创建→验证完成（冻结门槛口径，含会话创建公共工作量）；"
              "嵌套时间不冒充 wall；冷/热分开；并发下每 worker 进程内计算串行"
              "（单 shard/主机的真实排队，如实建模）。密钥仅各自 hop 线上传送、"
              "永不归档。**Plain 公共工作量口径**: Plain 同样计算 u/v/μ 并生成"
              "未签名证明——成本对比含此公共基座。实测线载字节含帧与控制消息。"
              ] + [f"> {n}" for n in NOTES] + [""]
    (ROOT / "refine-logs" / "B4_COST.md").write_text("\n".join(lines))

    print(f"B4 cost: {len(samples)} timed samples, {len(batches)} batches,"
          f" {len(gate_rows)} gate rows, {len(thr_rows)} throughput rows,"
          f" {len(size_rows)} size rows; fails={len(FAILS)}")
    for f in FAILS[:10]:
        print(f"  FAIL {f}")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    raise SystemExit(main())
