#!/usr/bin/env python3
"""Foreground latency CDF benchmark for XSched experiments.

This follows the paper-style comparison:
1. foreground alone;
2. foreground colocated with a background workload on the native scheduler;
3. foreground colocated with a background workload under XSched LV1;
4. foreground colocated with a background workload under XSched LV2.

The foreground task records per-batch model latency, so p50/p95/p99 and
slowdown versus the alone case can be reported directly.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TextIO


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_LIB = ROOT / "output/lib"
XSERVER = ROOT / "output/bin/xserver"
XCLI = ROOT / "output/bin/xcli"
RESULTS = ROOT / "benchmark_results"
DEFAULT_REAL_LIBCUDA = "/usr/lib/wsl/lib/libcuda.so.1"
LAT_RE = re.compile(r"latency_ms:\s*([0-9]+(?:\.[0-9]+)?)")


@dataclass
class ProcSpec:
    role: str
    workload: str
    scenario: str
    priority: int
    proc: subprocess.Popen[str]
    log_file: TextIO
    start_elapsed_s: float
    records: list[dict[str, object]] = field(default_factory=list)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Measure foreground inference latency CDF with native vs XSched scheduling."
    )
    p.add_argument("--worker", choices=["foreground", "background"], help=argparse.SUPPRESS)
    p.add_argument("--foreground-barrier-dir", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--foreground-barrier-id", help=argparse.SUPPRESS)
    p.add_argument("--foreground-barrier-count", type=int, default=0,
                   help=argparse.SUPPRESS)
    p.add_argument("--scenario", choices=["alone", "native", "xsched", "xsched_managed", "xsched_schedum", "xsched_lv2", "all"],
                   default="all")
    p.add_argument("--requests", type=int, default=200,
                   help="Number of foreground measured batches.")
    p.add_argument("--warmup", type=int, default=10,
                   help="Foreground warmup batches before recording latency.")
    p.add_argument("--batch-size", type=int, default=32,
                   help="Legacy/default foreground batch size.")
    p.add_argument("--foreground-model", choices=["resnet50", "transformer"],
                   default="resnet50",
                   help="Legacy single-model foreground selection.")
    p.add_argument("--resnet-workers", type=int,
                   help="Number of concurrent ResNet50 foreground processes.")
    p.add_argument("--transformer-workers", type=int,
                   help="Number of concurrent Transformer foreground processes.")
    p.add_argument("--mobilenet-workers", type=int,
                   help="Number of concurrent MobileNetV2 background processes.")
    p.add_argument("--resnet-batch-size", type=int,
                   help="ResNet50 batch size; defaults to --batch-size.")
    p.add_argument("--transformer-batch-size", type=int,
                   help="Transformer batch size; defaults to --batch-size.")
    p.add_argument("--resnet-exclusive-latency-ms", type=float,
                   help="Exclusive ResNet50 latency used to derive its SLO deadline.")
    p.add_argument("--transformer-exclusive-latency-ms", type=float,
                   help="Exclusive Transformer latency used to derive its SLO deadline.")
    p.add_argument("--slo-latency-factor", type=float, default=1.25,
                   help="SLO deadline multiplier applied to exclusive latency.")
    p.add_argument("--sequence-length", type=int, default=128,
                   help="Transformer input sequence length.")
    p.add_argument("--train-batch-size", type=int, default=16)
    p.add_argument("--background-workers", type=int, default=1,
                   help="Number of concurrent background training processes (non-alone scenarios).")
    p.add_argument("--foreground-workers", type=int, default=1,
                   help="Number of concurrent foreground inference processes.")
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--hp-delay", type=float, default=10.0,
                   help="Seconds to let background training run before starting foreground.")
    p.add_argument("--xqueue-level", type=int, default=1)
    p.add_argument("--threshold", type=int, default=16)
    p.add_argument("--batch-commands", type=int, default=8)
    p.add_argument("--foreground-idle-ms", type=int, default=10,
                   help="Continuous foreground-idle time before SchedUM permits "
                        "background resume.")
    p.add_argument(
        "--policy",
        default="HPF",
        help="XSched policy passed to xserver, e.g. HPF, HHPF, UP, PUP, KEDF, "
             "LAX, AWF, CHPF, CFS, MLFQ, or SLO.",
    )
    p.add_argument("--port", type=int, default=50000)
    p.add_argument("--real-libcuda", default=DEFAULT_REAL_LIBCUDA)
    p.add_argument("--result-dir", type=Path)
    p.add_argument("--no-start-xserver", action="store_true")
    p.add_argument("--restart-xserver", action="store_true")
    p.add_argument("--python", default=sys.executable)
    return p.parse_args()


def resolved_workloads(args: argparse.Namespace) -> dict[str, dict[str, int]]:
    explicit_foregrounds = (
        args.resnet_workers is not None or args.transformer_workers is not None
    )
    if explicit_foregrounds:
        resnet_workers = args.resnet_workers or 0
        transformer_workers = args.transformer_workers or 0
    else:
        resnet_workers = args.foreground_workers if args.foreground_model == "resnet50" else 0
        transformer_workers = (
            args.foreground_workers if args.foreground_model == "transformer" else 0
        )

    mobilenet_workers = (
        args.background_workers
        if args.mobilenet_workers is None
        else args.mobilenet_workers
    )
    resnet_deadline_us = (
        round(args.resnet_exclusive_latency_ms * args.slo_latency_factor * 1000)
        if args.resnet_exclusive_latency_ms is not None else 0
    )
    transformer_deadline_us = (
        round(args.transformer_exclusive_latency_ms * args.slo_latency_factor * 1000)
        if args.transformer_exclusive_latency_ms is not None else 0
    )
    return {
        "resnet50": {
            "workers": resnet_workers,
            "batch_size": (
                args.batch_size
                if args.resnet_batch_size is None
                else args.resnet_batch_size
            ),
            "deadline_us": resnet_deadline_us,
        },
        "transformer": {
            "workers": transformer_workers,
            "batch_size": (
                args.batch_size
                if args.transformer_batch_size is None
                else args.transformer_batch_size
            ),
            "deadline_us": transformer_deadline_us,
        },
        "mobilenet_v2": {
            "workers": mobilenet_workers,
            "batch_size": args.train_batch_size,
            "deadline_us": 0,
        },
    }


def make_result_dir(user_dir: Path | None) -> Path:
    if user_dir is not None:
        out = user_dir
    else:
        out = RESULTS / f"rtx4060_latency_cdf_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    return out


def prepend_path(value: str, prefix: Path) -> str:
    return f"{prefix}:{value}" if value else str(prefix)


def child_env(args: argparse.Namespace, scenario: str, priority: int,
              workload: str) -> dict[str, str]:
    env = os.environ.copy()
    if not scenario.startswith("xsched"):
        for key in list(env):
            if key.startswith("XSCHED_") or key == "CUXTRA_CUDA_LIB":
                env.pop(key, None)
        env.pop("LD_PRELOAD", None)
        if "LD_LIBRARY_PATH" in env:
            paths = [p for p in env["LD_LIBRARY_PATH"].split(":") if p != str(OUTPUT_LIB)]
            env["LD_LIBRARY_PATH"] = ":".join(paths)
        return env

    env["XSCHED_CUDA_LIB"] = args.real_libcuda
    env["CUXTRA_CUDA_LIB"] = args.real_libcuda
    env["LD_LIBRARY_PATH"] = prepend_path(env.get("LD_LIBRARY_PATH", ""), OUTPUT_LIB)
    env.pop("LD_PRELOAD", None)
    env.setdefault("XLOG_LEVEL", "INFO")
    env["XSCHED_SCHEDULER"] = "GLB"
    env["XSCHED_AUTO_XQUEUE"] = "ON"
    env["XSCHED_AUTO_XQUEUE_PRIORITY"] = str(priority)
    level = 2 if scenario == "xsched_lv2" else args.xqueue_level
    env["XSCHED_AUTO_XQUEUE_LEVEL"] = str(level)
    env["XSCHED_AUTO_XQUEUE_THRESHOLD"] = str(args.threshold)
    env["XSCHED_AUTO_XQUEUE_BATCH_SIZE"] = str(args.batch_commands)
    deadline_us = resolved_workloads(args)[workload]["deadline_us"]
    if args.policy.upper() == "SLO" and priority > 0 and deadline_us > 0:
        env["XSCHED_AUTO_XQUEUE_DEADLINE"] = str(deadline_us)
    else:
        env.pop("XSCHED_AUTO_XQUEUE_DEADLINE", None)
    # Keep the latency-critical foreground on PyTorch's ordinary device
    # allocation path.  Convert only preemptible, low-priority PyTorch
    # allocations so SchedUM can reclaim their residency under pressure.
    if scenario in ("xsched_managed", "xsched_schedum") and priority <= 0:
        env["XSCHED_CUDA_DEVICE_ALLOC_MANAGED"] = "1"
        env["XSCHED_CUDA_DEVICE_ALLOC_MANAGED_MIN_MB"] = "256"
    else:
        env.pop("XSCHED_CUDA_DEVICE_ALLOC_MANAGED", None)
        env.pop("XSCHED_CUDA_DEVICE_ALLOC_MANAGED_MIN_MB", None)
    if scenario == "xsched_schedum":
        env["XSCHED_CUDA_MEM_OVERSUB"] = "1"
    else:
        env.pop("XSCHED_CUDA_MEM_OVERSUB", None)
        env.pop("XSCHED_XPU_MEM_OVERSUB", None)
    return env


def check_xserver(args: argparse.Namespace) -> bool:
    try:
        res = subprocess.run(
            [str(XCLI), "--port", str(args.port), "policy", "-q"],
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
            check=False,
        )
        return res.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def stop_existing_xserver() -> None:
    try:
        res = subprocess.run(
            ["pgrep", "-f", str(XSERVER)],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=False,
        )
    except OSError:
        return
    pids = [int(line) for line in res.stdout.splitlines() if line.strip().isdigit()]
    for pid in pids:
        if pid == os.getpid():
            continue
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            continue
    deadline = time.time() + 3.0
    while time.time() < deadline:
        alive = []
        for pid in pids:
            try:
                os.kill(pid, 0)
                alive.append(pid)
            except ProcessLookupError:
                pass
        if not alive:
            return
        time.sleep(0.1)
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def start_xserver(args: argparse.Namespace, scenario: str,
                  result_dir: Path) -> subprocess.Popen[str] | None:
    if args.restart_xserver:
        stop_existing_xserver()
    if check_xserver(args):
        return None
    if args.no_start_xserver:
        raise RuntimeError("xserver is not responding; start output/bin/xserver first")

    log = (result_dir / "xserver.log").open("w", buffering=1)
    env = os.environ.copy()
    env.setdefault("XLOG_LEVEL", "INFO")
    if scenario == "xsched_schedum" and args.foreground_idle_ms > 0:
        env["XSCHED_SCHEDUM_FOREGROUND_IDLE_MS"] = str(args.foreground_idle_ms)
    else:
        env.pop("XSCHED_SCHEDUM_FOREGROUND_IDLE_MS", None)
    proc = subprocess.Popen(
        [str(XSERVER), args.policy, str(args.port)],
        cwd=ROOT,
        env=env,
        stdin=subprocess.PIPE,
        stdout=log,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        proc.stdin.write("y\n")
        proc.stdin.flush()
    except (BrokenPipeError, OSError, AttributeError):
        pass

    deadline = time.time() + 15.0
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"xserver exited early with code {proc.returncode}")
        if check_xserver(args):
            return proc
        time.sleep(0.1)
    raise RuntimeError("xserver did not become ready within 15 seconds")


def terminate_proc(proc: subprocess.Popen[str], timeout: float = 5.0) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGINT)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=timeout)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=timeout)


def worker_cmd(args: argparse.Namespace, role: str, scenario: str,
               workload: str, batch_size: int, barrier_dir: Path | None = None,
               barrier_id: str | None = None,
               barrier_count: int = 0) -> list[str]:
    foreground_model = workload if role == "foreground" else args.foreground_model
    cmd = [
        args.python,
        str(Path(__file__).resolve()),
        "--worker",
        role,
        "--scenario",
        scenario,
        "--requests",
        str(args.requests),
        "--warmup",
        str(args.warmup),
        "--batch-size",
        str(batch_size),
        "--foreground-model",
        foreground_model,
        "--sequence-length",
        str(args.sequence_length),
        "--train-batch-size",
        str(args.train_batch_size),
        "--image-size",
        str(args.image_size),
        "--gpu",
        str(args.gpu),
    ]
    if role == "foreground" and barrier_dir is not None and barrier_id is not None:
        cmd.extend([
            "--foreground-barrier-dir",
            str(barrier_dir),
            "--foreground-barrier-id",
            barrier_id,
            "--foreground-barrier-count",
            str(barrier_count),
        ])
    return cmd


def launch_worker(args: argparse.Namespace, scenario: str, role: str, priority: int,
                  result_dir: Path, t0: float, rows: list[dict[str, object]], log_name: str,
                  lock: threading.Lock, workload: str,
                  batch_size: int, barrier_dir: Path | None = None,
                  barrier_id: str | None = None,
                  barrier_count: int = 0) -> tuple[ProcSpec, threading.Thread]:
    log_file = (result_dir / f"{scenario}_{log_name}.log").open("w", buffering=1)
    proc = subprocess.Popen(
        worker_cmd(args, role, scenario, workload, batch_size,
                   barrier_dir, barrier_id, barrier_count),
        cwd=ROOT,
        env=child_env(args, scenario, priority, workload),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
    )
    spec = ProcSpec(role=role, workload=workload, scenario=scenario,
                    priority=priority, proc=proc,
                    log_file=log_file, start_elapsed_s=round(time.time() - t0, 3))
    thread = threading.Thread(target=stream_worker, args=(spec, t0, rows, lock), daemon=True)
    thread.start()
    print(
        f"started {scenario} {role} workload={workload} batch={batch_size} "
        f"priority={priority} pid={proc.pid}",
        flush=True,
    )
    return spec, thread


def stream_worker(spec: ProcSpec, t0: float, rows: list[dict[str, object]],
                  lock: threading.Lock) -> None:
    assert spec.proc.stdout is not None
    seq = 0
    for line in spec.proc.stdout:
        spec.log_file.write(line)
        match = LAT_RE.search(line)
        if not match:
            continue
        seq += 1
        row = {
            "elapsed_s": round(time.time() - t0, 3),
            "scenario": spec.scenario,
            "role": spec.role,
            "workload": spec.workload,
            "priority": spec.priority,
            "pid": spec.proc.pid,
            "seq": seq,
            "latency_ms": float(match.group(1)),
        }
        spec.records.append(row)
        with lock:
            rows.append(row)
        print(
            f"{row['elapsed_s']:>7.3f}s {spec.scenario} {spec.role} "
            f"{spec.workload} latency={row['latency_ms']:.3f} ms",
            flush=True,
        )


def percentile(vals: list[float], pct: float) -> float:
    if not vals:
        return 0.0
    vals = sorted(vals)
    pos = (len(vals) - 1) * pct / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(vals) - 1)
    frac = pos - lo
    return vals[lo] * (1.0 - frac) + vals[hi] * frac


def summarize_latencies(vals: list[float]) -> dict[str, float | int]:
    return {
        "samples": len(vals),
        "latency_avg_ms": round(sum(vals) / len(vals), 3) if vals else 0.0,
        "latency_p50_ms": round(percentile(vals, 50), 3),
        "latency_p95_ms": round(percentile(vals, 95), 3),
        "latency_p99_ms": round(percentile(vals, 99), 3),
        "latency_min_ms": round(min(vals), 3) if vals else 0.0,
        "latency_max_ms": round(max(vals), 3) if vals else 0.0,
    }


def summarize_scenario(scenario: str, foregrounds: list[ProcSpec],
                       backgrounds: list[ProcSpec],
                       workloads: dict[str, dict[str, int]]) -> dict[str, object]:
    vals = [float(r["latency_ms"]) for foreground in foregrounds for r in foreground.records]
    latency = summarize_latencies(vals)
    summary: dict[str, object] = {
        "scenario": scenario,
        "foreground_samples": latency.pop("samples"),
        "foreground_batch_size": None,
        **latency,
        "foreground_workers": len(foregrounds),
        "foreground_workloads": {
            model: workloads[model]["workers"]
            for model in ("resnet50", "transformer")
        },
        "foreground_batch_sizes": {
            model: workloads[model]["batch_size"]
            for model in ("resnet50", "transformer")
            if workloads[model]["workers"] > 0
        },
        "foreground_pids": [foreground.proc.pid for foreground in foregrounds],
        "foreground_returncodes": [foreground.proc.returncode for foreground in foregrounds],
        "background_workers": len(backgrounds),
        "background_pids": [background.proc.pid for background in backgrounds],
        "background_returncodes": [background.proc.returncode for background in backgrounds],
    }
    per_model: dict[str, object] = {}
    for model in ("resnet50", "transformer"):
        model_foregrounds = [spec for spec in foregrounds if spec.workload == model]
        if not model_foregrounds:
            continue
        model_vals = [
            float(record["latency_ms"])
            for spec in model_foregrounds
            for record in spec.records
        ]
        per_model[model] = {
            **summarize_latencies(model_vals),
            "workers": len(model_foregrounds),
            "batch_size": workloads[model]["batch_size"],
            "deadline_us": workloads[model]["deadline_us"],
            "pids": [spec.proc.pid for spec in model_foregrounds],
            "returncodes": [spec.proc.returncode for spec in model_foregrounds],
        }
        avg_ms = float(per_model[model]["latency_avg_ms"])
        request_throughput = (
            len(model_foregrounds) * 1000.0 / avg_ms if avg_ms > 0 else 0.0
        )
        per_model[model]["request_throughput_per_s"] = round(request_throughput, 3)
        per_model[model]["sample_throughput_per_s"] = round(
            request_throughput * workloads[model]["batch_size"], 3
        )
    summary["foreground_metrics"] = per_model
    summary["foreground_request_throughput_per_s"] = round(sum(
        float(metrics["request_throughput_per_s"])
        for metrics in per_model.values()
    ), 3)
    records = [record for spec in foregrounds for record in spec.records]
    if records:
        window_start = min(
            float(record["elapsed_s"]) - float(record["latency_ms"]) / 1000.0
            for record in records
        )
        window_end = max(float(record["elapsed_s"]) for record in records)
        window_s = max(window_end - window_start, 0.0)
        total_samples = sum(
            workloads[str(record["workload"])]["batch_size"]
            for record in records
        )
        summary["foreground_measurement_window_s"] = round(window_s, 6)
        summary["foreground_wall_request_throughput_per_s"] = round(
            len(records) / window_s if window_s > 0 else 0.0, 3
        )
        summary["foreground_wall_sample_throughput_per_s"] = round(
            total_samples / window_s if window_s > 0 else 0.0, 3
        )
    return summary


def write_latency_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "elapsed_s", "scenario", "role", "workload", "priority",
                "pid", "seq", "latency_ms",
            ],
        )
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: float(r["elapsed_s"])))


def wait_foreground_barrier(barrier_dir: Path, foregrounds: list[ProcSpec],
                            timeout_s: float = 300.0) -> None:
    deadline = time.time() + timeout_s
    expected = len(foregrounds)
    while time.time() < deadline:
        ready = len(list(barrier_dir.glob("*.ready")))
        if ready >= expected:
            (barrier_dir / "release").touch()
            return
        failed = [
            spec for spec in foregrounds
            if spec.proc.poll() is not None and spec.proc.returncode != 0
        ]
        if failed:
            raise RuntimeError(
                "foreground exited before measurement barrier: "
                + ", ".join(str(spec.proc.pid) for spec in failed)
            )
        time.sleep(0.01)
    raise TimeoutError(
        f"foreground measurement barrier timed out: "
        f"{len(list(barrier_dir.glob('*.ready')))}/{expected} ready"
    )


def run_one(args: argparse.Namespace, scenario: str, result_dir: Path) -> dict[str, object]:
    scenario_dir = result_dir / scenario
    scenario_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    lock = threading.Lock()
    threads: list[threading.Thread] = []
    specs: list[ProcSpec] = []
    xserver_proc: subprocess.Popen[str] | None = None
    t0 = time.time()
    workloads = resolved_workloads(args)

    try:
        if scenario.startswith("xsched"):
            xserver_proc = start_xserver(args, scenario, scenario_dir)

        backgrounds: list[ProcSpec] = []
        if scenario != "alone":
            background_workers = workloads["mobilenet_v2"]["workers"]
            if background_workers <= 0:
                raise ValueError(
                    "--mobilenet-workers/--background-workers must be positive "
                    "for colocated scenarios"
                )
            for worker_id in range(background_workers):
                background, thread = launch_worker(args, scenario, "background", 0,
                                                   scenario_dir, t0, rows,
                                                   f"mobilenet_v2_{worker_id}", lock,
                                                   "mobilenet_v2",
                                                   workloads["mobilenet_v2"]["batch_size"])
                specs.append(background)
                threads.append(thread)
                print(
                    f"started MobileNetV2 worker {worker_id + 1}/{background_workers}",
                    flush=True,
                )
            print(f"waiting {args.hp_delay:.1f}s before foreground", flush=True)
            time.sleep(args.hp_delay)

        foreground_workers = (
            workloads["resnet50"]["workers"] + workloads["transformer"]["workers"]
        )
        if foreground_workers <= 0:
            raise ValueError(
                "at least one of --resnet-workers/--transformer-workers must be positive"
            )
        foregrounds: list[ProcSpec] = []
        barrier_dir = scenario_dir / "foreground_barrier"
        barrier_dir.mkdir(exist_ok=True)
        for marker in barrier_dir.glob("*.ready"):
            marker.unlink()
        release = barrier_dir / "release"
        if release.exists():
            release.unlink()
        for model in ("resnet50", "transformer"):
            model_workers = workloads[model]["workers"]
            for worker_id in range(model_workers):
                foreground, thread = launch_worker(
                    args, scenario, "foreground", 1, scenario_dir, t0, rows,
                    f"{model}_{worker_id}", lock, model,
                    workloads[model]["batch_size"],
                    barrier_dir,
                    f"{model}_{worker_id}",
                    foreground_workers,
                )
                specs.append(foreground)
                foregrounds.append(foreground)
                threads.append(thread)
                print(
                    f"started {model} worker {worker_id + 1}/{model_workers}",
                    flush=True,
                )
        wait_foreground_barrier(barrier_dir, foregrounds)
        for foreground in foregrounds:
            foreground.proc.wait()
    finally:
        for spec in specs:
            terminate_proc(spec.proc)
        for thread in threads:
            thread.join(timeout=2.0)
        for spec in specs:
            spec.log_file.close()
        if xserver_proc is not None:
            terminate_proc(xserver_proc)

    with lock:
        final_rows = list(rows)
    write_latency_csv(scenario_dir / "latency.csv", final_rows)
    foregrounds = [spec for spec in specs if spec.role == "foreground"]
    backgrounds = [spec for spec in specs if spec.role == "background"]
    summary = summarize_scenario(scenario, foregrounds, backgrounds, workloads)
    active_models = [
        model for model in ("resnet50", "transformer")
        if workloads[model]["workers"] > 0
    ]
    summary["foreground_model"] = (
        active_models[0] if len(active_models) == 1 else "mixed"
    )
    if len(active_models) == 1:
        summary["foreground_batch_size"] = workloads[active_models[0]]["batch_size"]
    (scenario_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def add_slowdowns(summaries: list[dict[str, object]]) -> list[dict[str, object]]:
    alone = next((s for s in summaries if s["scenario"] == "alone"), None)
    if alone is None or alone["latency_p99_ms"] == 0:
        return summaries
    base_p50 = float(alone["latency_p50_ms"])
    base_p95 = float(alone["latency_p95_ms"])
    base_p99 = float(alone["latency_p99_ms"])
    for item in summaries:
        item["p50_slowdown_vs_alone"] = round(float(item["latency_p50_ms"]) / base_p50, 3)
        item["p95_slowdown_vs_alone"] = round(float(item["latency_p95_ms"]) / base_p95, 3)
        item["p99_slowdown_vs_alone"] = round(float(item["latency_p99_ms"]) / base_p99, 3)
    return summaries


def check_cuda(gpu: int):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    if gpu < 0 or gpu >= torch.cuda.device_count():
        raise RuntimeError(f"invalid GPU {gpu}; visible device count is {torch.cuda.device_count()}")
    return torch.device(f"cuda:{gpu}")


def foreground_worker(args: argparse.Namespace) -> int:
    import torch

    device = check_cuda(args.gpu)
    stream = torch.cuda.Stream(device=device)
    torch.cuda.set_stream(stream)

    if args.foreground_model == "resnet50":
        import torchvision

        torch.backends.cudnn.benchmark = True
        model = torchvision.models.resnet50(weights=None).eval().to(device)
        data = torch.ones(args.batch_size, 3, args.image_size, args.image_size, device=device)
    else:
        layer = torch.nn.TransformerEncoderLayer(
            d_model=768,
            nhead=12,
            dim_feedforward=3072,
            batch_first=True,
            dropout=0.0,
            activation="gelu",
        )
        model = torch.nn.TransformerEncoder(layer, num_layers=6).eval().to(device)
        data = torch.randn(args.batch_size, args.sequence_length, 768, device=device)

    def step() -> None:
        with torch.no_grad(), torch.cuda.stream(stream):
            model(data)

    for _ in range(args.warmup):
        step()
        stream.synchronize()

    if args.foreground_barrier_dir is not None:
        if not args.foreground_barrier_id or args.foreground_barrier_count <= 0:
            raise RuntimeError("invalid foreground measurement barrier configuration")
        args.foreground_barrier_dir.mkdir(parents=True, exist_ok=True)
        (args.foreground_barrier_dir / f"{args.foreground_barrier_id}.ready").touch()
        release = args.foreground_barrier_dir / "release"
        deadline = time.time() + 300.0
        while not release.exists():
            if time.time() >= deadline:
                raise TimeoutError("foreground measurement barrier timed out")
            time.sleep(0.01)

    for _ in range(args.requests):
        start = time.perf_counter()
        step()
        stream.synchronize()
        latency_ms = (time.perf_counter() - start) * 1000.0
        print(f"latency_ms: {latency_ms:.3f}", flush=True)
    return 0


def background_worker(args: argparse.Namespace) -> int:
    import torch
    import torchvision

    device = check_cuda(args.gpu)
    torch.backends.cudnn.benchmark = True
    stream = torch.cuda.Stream(device=device)
    torch.cuda.set_stream(stream)
    model = torchvision.models.mobilenet_v2(weights=None, num_classes=1000).train().to(device)
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    loss_fn = torch.nn.CrossEntropyLoss()
    data = torch.randn(args.train_batch_size, 3, args.image_size, args.image_size, device=device)
    target = torch.randint(0, 1000, (args.train_batch_size,), device=device)

    def step() -> None:
        with torch.cuda.stream(stream):
            opt.zero_grad(set_to_none=True)
            out = model(data)
            loss = loss_fn(out, target)
            loss.backward()
            opt.step()

    for _ in range(args.warmup):
        step()
        stream.synchronize()
    while True:
        step()
        stream.synchronize()


def main() -> int:
    args = parse_args()
    if args.worker == "foreground":
        return foreground_worker(args)
    if args.worker == "background":
        return background_worker(args)
    if args.requests <= 0:
        raise SystemExit("--requests must be positive")
    if args.slo_latency_factor <= 0:
        raise SystemExit("--slo-latency-factor must be positive")
    for name in ("resnet_exclusive_latency_ms", "transformer_exclusive_latency_ms"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            raise SystemExit(f"--{name.replace('_', '-')} must be positive")
    workloads = resolved_workloads(args)
    for workload, config in workloads.items():
        if config["workers"] < 0:
            raise SystemExit(f"{workload} worker count must be non-negative")
        if config["workers"] > 0 and config["batch_size"] <= 0:
            raise SystemExit(f"{workload} batch size must be positive")
    if workloads["resnet50"]["workers"] + workloads["transformer"]["workers"] <= 0:
        raise SystemExit("at least one foreground worker must be configured")
    if args.scenario in ("xsched", "all") and not OUTPUT_LIB.exists():
        raise SystemExit(f"missing output lib directory: {OUTPUT_LIB}")

    result_dir = make_result_dir(args.result_dir)
    config = vars(args).copy()
    config["result_dir"] = str(result_dir)
    config["resolved_workloads"] = workloads
    config["foreground"] = "ResNet50/Transformer inference per-batch latency"
    config["background"] = "MobileNetV2 continuous batch training"
    (result_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    scenarios = ["alone", "native", "xsched", "xsched_lv2"] if args.scenario == "all" else [args.scenario]
    summaries = []
    for scenario in scenarios:
        print(f"\n=== scenario: {scenario} ===", flush=True)
        summaries.append(run_one(args, scenario, result_dir))
        time.sleep(2.0)

    comparison = add_slowdowns(summaries)
    (result_dir / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")

    print(f"\nresults: {result_dir}")
    print(f"comparison: {result_dir / 'comparison.json'}")
    for item in comparison:
        print(
            f"{item['scenario']}: samples={item['foreground_samples']} "
            f"avg={item['latency_avg_ms']}ms p50={item['latency_p50_ms']}ms "
            f"p95={item['latency_p95_ms']}ms p99={item['latency_p99_ms']}ms "
            f"p99_slowdown={item.get('p99_slowdown_vs_alone')}"
        )
        for model, metrics in item.get("foreground_metrics", {}).items():
            print(
                f"  {model}: samples={metrics['samples']} "
                f"avg={metrics['latency_avg_ms']}ms p50={metrics['latency_p50_ms']}ms "
                f"p95={metrics['latency_p95_ms']}ms p99={metrics['latency_p99_ms']}ms "
                f"throughput={metrics['request_throughput_per_s']} requests/s "
                f"({metrics['sample_throughput_per_s']} samples/s)"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
