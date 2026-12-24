"""Orchestrate the M5 real-chain multiseed run through SSH-forwarded workers."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.m5_multiseed import DEFAULT_RUN_SPECS
from experiments.m5_real_chain import build_m5_route_id
from src.protocol.transport import RemoteNodeClient, RemoteWorkerSpec


DEFAULT_SEEDS = [42, 52, 62, 72, 82]


@dataclass(frozen=True)
class RunSpec:
    run_id: str
    model_type: str
    encoding: str
    num_samples: int


@dataclass(frozen=True)
class WorkerPorts:
    local_worker: int
    remote_4090: int
    remote_davinci: int
    local_4090_tunnel: int
    local_davinci_tunnel: int


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--artifact-prefix", type=str, default="m5_4070")
    parser.add_argument("--summary-prefix", type=str, default="m5_4070_multiseed")
    parser.add_argument("--data-root", type=str, default="data/cifar10")
    parser.add_argument("--warmup-runs", type=int, default=2)
    parser.add_argument("--channel-axis", type=int, default=1)
    parser.add_argument("--run-id", action="append", default=[])
    parser.add_argument("--python", type=str, default=sys.executable)
    parser.add_argument("--ssh", type=str, default=shutil.which("ssh") or "ssh")
    parser.add_argument("--status-file", type=str, default=str(ROOT / "results" / "m5_remote_batch_status.json"))
    parser.add_argument(
        "--remote-4090-repo",
        type=str,
        default="<REMOTE_REPO_DIR>",
    )
    parser.add_argument(
        "--remote-4090-python",
        type=str,
        default="<REMOTE_PYTHON_BIN>",
    )
    parser.add_argument("--remote-4090-host", type=str, default="<user@gpu-worker-host>")
    parser.add_argument("--remote-davinci-repo", type=str, default="/root/workspace/groupId")
    parser.add_argument("--remote-davinci-python", type=str, default="/usr/bin/python3")
    parser.add_argument("--remote-davinci-host", type=str, default="<user@edge-worker-host>")
    return parser.parse_args()


def _run_specs(run_ids: list[str]) -> list[RunSpec]:
    specs = [RunSpec(*item) for item in DEFAULT_RUN_SPECS]
    if not run_ids:
        return specs
    wanted = {run_id.upper() for run_id in run_ids}
    filtered = [spec for spec in specs if spec.run_id.upper() in wanted]
    if not filtered:
        raise ValueError(f"No M5 run specs matched {sorted(wanted)}")
    return filtered


def _wait_for_port(host: str, port: int, timeout_s: float) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=1.0):
                return
        except OSError:
            time.sleep(0.5)
    raise TimeoutError(f"Timed out waiting for {host}:{port}")


def _wait_for_worker_ping(
    *,
    host: str,
    port: int,
    worker_label: str,
    worker_device: str,
    route_id: str,
    timeout_s: float,
) -> None:
    client = RemoteNodeClient(
        RemoteWorkerSpec(
            host=host,
            port=port,
            worker_label=worker_label,
            worker_device=worker_device,
        ),
        timeout_s=5.0,
    )
    deadline = time.time() + timeout_s
    last_error: Exception | None = None
    while time.time() < deadline:
        try:
            ping = client.ping()
            if str(ping["worker_label"]) == worker_label and str(ping["route_id"]) == route_id:
                return
        except Exception as exc:  # pragma: no cover - remote readiness is timing-sensitive
            last_error = exc
        time.sleep(0.5)
    if last_error is not None:
        raise TimeoutError(f"Timed out waiting for ping from {worker_label}@{host}:{port}: {last_error}") from last_error
    raise TimeoutError(f"Timed out waiting for ping from {worker_label}@{host}:{port}")


def _spawn_process(command: list[str], *, stdout_path: Path, stderr_path: Path) -> subprocess.Popen:
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    stderr_path.parent.mkdir(parents=True, exist_ok=True)
    stdout_handle = stdout_path.open("w", encoding="utf-8")
    stderr_handle = stderr_path.open("w", encoding="utf-8")
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return subprocess.Popen(
        command,
        cwd=str(ROOT),
        stdout=stdout_handle,
        stderr=stderr_handle,
        creationflags=creationflags,
    )


def _terminate_process(process: subprocess.Popen | None) -> None:
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def _write_status(status_file: Path, payload: dict[str, object]) -> None:
    status_file.parent.mkdir(parents=True, exist_ok=True)
    status_file.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")


def _worker_log_prefix(seed: int, run_id: str) -> str:
    return f"seed{seed}_{run_id.lower()}"


def _ports_for(seed: int, run_id: str) -> WorkerPorts:
    run_index = next(index for index, item in enumerate(DEFAULT_RUN_SPECS) if item[0] == run_id)
    offset = seed * 10 + run_index
    return WorkerPorts(
        local_worker=20000 + offset,
        remote_4090=21000 + offset,
        remote_davinci=22000 + offset,
        local_4090_tunnel=23000 + offset,
        local_davinci_tunnel=24000 + offset,
    )


def _start_worker_stack(
    args: argparse.Namespace,
    spec: RunSpec,
    seed: int,
) -> tuple[WorkerPorts, subprocess.Popen, subprocess.Popen, subprocess.Popen]:
    route_id = build_m5_route_id(spec.run_id, spec.model_type, spec.encoding, args.channel_axis)
    prefix = _worker_log_prefix(seed, spec.run_id)
    ports = _ports_for(seed, spec.run_id)

    local_proc = _spawn_process(
        [
            args.python,
            "-u",
            str(ROOT / "experiments" / "m5_real_chain.py"),
            "worker",
            "--host", "127.0.0.1",
            "--port", str(ports.local_worker),
            "--worker-label", "4070TiS",
            "--device", "cuda",
            "--model-type", spec.model_type,
            "--encoding", spec.encoding,
            "--route-id", route_id,
            "--seed", str(seed),
            "--num-shards", "3",
            "--shard-index", "1",
            "--channel-axis", str(args.channel_axis),
        ],
        stdout_path=ROOT / "results" / f"m5_worker_4070_{prefix}.log",
        stderr_path=ROOT / "results" / f"m5_worker_4070_{prefix}.err",
    )

    remote_4090_cmd = (
        f"cd {args.remote_4090_repo} && "
        f"env CUDA_VISIBLE_DEVICES=0 {args.remote_4090_python} -u experiments/m5_real_chain.py worker "
        f"--host 127.0.0.1 --port {ports.remote_4090} --worker-label 4090D --device cuda "
        f"--model-type {spec.model_type} --encoding {spec.encoding} --route-id {route_id} "
        f"--seed {seed} --num-shards 3 --shard-index 2 --channel-axis {args.channel_axis}"
    )
    remote_4090_proc = _spawn_process(
        [
            args.ssh,
            "-o", "ExitOnForwardFailure=yes",
            "-L", f"{ports.local_4090_tunnel}:127.0.0.1:{ports.remote_4090}",
            args.remote_4090_host,
            remote_4090_cmd,
        ],
        stdout_path=ROOT / "results" / f"m5_tunnel_4090_{prefix}.log",
        stderr_path=ROOT / "results" / f"m5_tunnel_4090_{prefix}.err",
    )

    remote_davinci_cmd = (
        f"cd {args.remote_davinci_repo} && "
        f"{args.remote_davinci_python} -u experiments/m5_real_chain.py worker "
        f"--host 127.0.0.1 --port {ports.remote_davinci} --worker-label davinci-mini-cpu --device cpu "
        f"--model-type {spec.model_type} --encoding {spec.encoding} --route-id {route_id} "
        f"--seed {seed} --num-shards 3 --shard-index 3 --channel-axis {args.channel_axis}"
    )
    remote_davinci_proc = _spawn_process(
        [
            args.ssh,
            "-o", "ExitOnForwardFailure=yes",
            "-L", f"{ports.local_davinci_tunnel}:127.0.0.1:{ports.remote_davinci}",
            args.remote_davinci_host,
            remote_davinci_cmd,
        ],
        stdout_path=ROOT / "results" / f"m5_tunnel_davinci_{prefix}.log",
        stderr_path=ROOT / "results" / f"m5_tunnel_davinci_{prefix}.err",
    )

    _wait_for_port("127.0.0.1", ports.local_worker, timeout_s=20.0)
    _wait_for_port("127.0.0.1", ports.local_4090_tunnel, timeout_s=20.0)
    _wait_for_port("127.0.0.1", ports.local_davinci_tunnel, timeout_s=20.0)
    _wait_for_worker_ping(
        host="127.0.0.1",
        port=ports.local_worker,
        worker_label="4070TiS",
        worker_device="cuda",
        route_id=route_id,
        timeout_s=20.0,
    )
    _wait_for_worker_ping(
        host="127.0.0.1",
        port=ports.local_4090_tunnel,
        worker_label="4090D",
        worker_device="cuda",
        route_id=route_id,
        timeout_s=20.0,
    )
    _wait_for_worker_ping(
        host="127.0.0.1",
        port=ports.local_davinci_tunnel,
        worker_label="davinci-mini-cpu",
        worker_device="cpu",
        route_id=route_id,
        timeout_s=20.0,
    )
    return ports, local_proc, remote_4090_proc, remote_davinci_proc


def _run_one_spec(args: argparse.Namespace, spec: RunSpec, seed: int, ports: WorkerPorts) -> None:
    output_prefix = f"{args.artifact_prefix}_seed{seed}_{spec.run_id.lower()}_real"
    command = [
        args.python,
        str(ROOT / "experiments" / "m5_real_chain.py"),
        "run",
        "--run-id", spec.run_id,
        "--model-type", spec.model_type,
        "--encoding", spec.encoding,
        "--seed", str(seed),
        "--num-samples", str(spec.num_samples),
        "--warmup-runs", str(args.warmup_runs),
        "--channel-axis", str(args.channel_axis),
        "--data-root", args.data_root,
        "--output-prefix", output_prefix,
        "--worker", f"127.0.0.1:{ports.local_worker}:4070TiS:cuda",
        "--worker", f"127.0.0.1:{ports.local_4090_tunnel}:4090D:cuda",
        "--worker", f"127.0.0.1:{ports.local_davinci_tunnel}:davinci-mini-cpu:cpu",
    ]
    subprocess.run(command, cwd=str(ROOT), check=True)


def _report_seed(args: argparse.Namespace, seed: int) -> None:
    subprocess.run(
        [
            args.python,
            str(ROOT / "experiments" / "m5_real_chain.py"),
            "report",
            "--summary-glob", str(Path("results") / f"{args.artifact_prefix}_seed{seed}_r0*_real_summary.csv"),
            "--output-prefix", f"{args.artifact_prefix}_seed{seed}_real_chain_rollup",
            "--expected-run-id", "R023",
            "--expected-run-id", "R024",
            "--expected-run-id", "R025",
            "--expected-run-id", "R026",
        ],
        cwd=str(ROOT),
        check=True,
    )


def _aggregate(args: argparse.Namespace) -> None:
    subprocess.run(
        [
            args.python,
            str(ROOT / "experiments" / "m5_multiseed.py"),
            "aggregate",
            "--artifact-prefix", args.artifact_prefix,
            "--summary-prefix", args.summary_prefix,
            "--seeds",
            *[str(seed) for seed in args.seeds],
        ],
        cwd=str(ROOT),
        check=True,
    )


def main() -> None:
    args = _parse_args()
    specs = _run_specs(args.run_id)
    status_file = Path(args.status_file)
    status_payload: dict[str, object] = {
        "state": "starting",
        "artifact_prefix": args.artifact_prefix,
        "summary_prefix": args.summary_prefix,
        "seeds": args.seeds,
        "run_ids": [spec.run_id for spec in specs],
        "completed": [],
    }
    _write_status(status_file, status_payload)

    for seed in args.seeds:
        for spec in specs:
            status_payload["state"] = "running"
            status_payload["current_seed"] = seed
            status_payload["current_run_id"] = spec.run_id
            _write_status(status_file, status_payload)
            local_proc = remote_4090_proc = remote_davinci_proc = None
            try:
                ports, local_proc, remote_4090_proc, remote_davinci_proc = _start_worker_stack(args, spec, seed)
                _run_one_spec(args, spec, seed, ports)
            finally:
                _terminate_process(remote_davinci_proc)
                _terminate_process(remote_4090_proc)
                _terminate_process(local_proc)
            completed = list(status_payload["completed"])
            completed.append({"seed": seed, "run_id": spec.run_id})
            status_payload["completed"] = completed
            _write_status(status_file, status_payload)
        _report_seed(args, seed)

    _aggregate(args)
    status_payload["state"] = "completed"
    status_payload.pop("current_seed", None)
    status_payload.pop("current_run_id", None)
    _write_status(status_file, status_payload)


if __name__ == "__main__":
    main()
