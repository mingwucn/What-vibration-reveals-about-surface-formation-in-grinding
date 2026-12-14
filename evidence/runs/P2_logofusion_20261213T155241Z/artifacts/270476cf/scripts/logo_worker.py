#!/usr/bin/env python3
"""
Queue worker for the deep-learning LOGO hyperparameter campaign.

Each worker pops one (model, config) task at a time from a shared JSON queue
(protected by a file lock) and runs scripts/tune_dl_logo.py for it.  Workers
exit cleanly once the queue is empty.

Usage:
    python scripts/logo_worker.py --worker-id 1
    python scripts/logo_worker.py --init-only
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

QUEUE_PATH = ROOT / "logs" / "tmux" / "tune_dl_queue.json"
LOCK_PATH = ROOT / "logs" / "tmux" / "tune_dl_queue.lock"
FAILURES_PATH = ROOT / "logs" / "tmux" / "tune_dl_failures.json"

# Five representative DL models that run on the fast feature + process-parameter
# modalities without loading heavy spectrograms.
CAMPAIGN_TASKS: List[Dict[str, Any]] = [
    # Phase 1: spectrogram DL benchmark (uses cached mean spectrograms)
    {"model": "ResNetVibCNN", "config": "vib_spec", "trials": 100, "num_threads": 8},
    {"model": "MultiscaleSpectrogramCNN", "config": "vib_spec", "trials": 100, "num_threads": 8},
    {"model": "ResNetAECNN", "config": "ae_spec", "trials": 100, "num_threads": 8},
    {"model": "ResNetFusion", "config": "ae_spec+vib_spec+physics", "trials": 100, "num_threads": 8},
    {"model": "BilinearFusionNetwork", "config": "ae_spec+vib_spec+physics+pp", "trials": 100, "num_threads": 8},
]


def _ensure_dirs() -> None:
    QUEUE_PATH.parent.mkdir(parents=True, exist_ok=True)


def init_queue(force: bool = False) -> None:
    """Write the campaign task queue, preserving existing items unless forced."""
    _ensure_dirs()
    if QUEUE_PATH.exists() and not force:
        with open(QUEUE_PATH, "r") as f:
            existing = json.load(f)
        print(f"Queue already exists with {len(existing)} task(s); use --force to overwrite.")
        return
    with open(QUEUE_PATH, "w") as f:
        json.dump(CAMPAIGN_TASKS, f, indent=2)
    print(f"Initialized queue with {len(CAMPAIGN_TASKS)} tasks -> {QUEUE_PATH}")


def _with_lock(func):
    def wrapper(*args, **kwargs):
        _ensure_dirs()
        with open(LOCK_PATH, "w") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            try:
                return func(*args, **kwargs)
            finally:
                fcntl.flock(lf, fcntl.LOCK_UN)
    return wrapper


@_with_lock
def pop_task() -> Optional[Dict[str, Any]]:
    with open(QUEUE_PATH, "r") as f:
        queue = json.load(f)
    if not queue:
        return None
    task = queue.pop(0)
    with open(QUEUE_PATH, "w") as f:
        json.dump(queue, f, indent=2)
    return task


@_with_lock
def log_failure(worker_id: int, task: Dict[str, Any], returncode: int) -> None:
    entry = {
        "worker_id": worker_id,
        "model": task["model"],
        "config": task["config"],
        "returncode": returncode,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    failures: List[Dict[str, Any]] = []
    if FAILURES_PATH.exists():
        with open(FAILURES_PATH, "r") as f:
            failures = json.load(f)
    failures.append(entry)
    with open(FAILURES_PATH, "w") as f:
        json.dump(failures, f, indent=2)


def run_task(task: Dict[str, Any]) -> int:
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "tune_dl_logo.py"),
        "--model", task["model"],
        "--configs", task["config"],
        "--trials", str(task["trials"]),
        "--num_threads", str(task["num_threads"]),
    ]
    print(f"[worker] running: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(ROOT))
    return proc.returncode


def work_loop(worker_id: int) -> int:
    while True:
        task = pop_task()
        if task is None:
            print(f"[worker-{worker_id}] no tasks left; exiting cleanly.")
            return 0
        print(f"[worker-{worker_id}] popped task: {task['model']} / {task['config']}")
        rc = run_task(task)
        if rc != 0:
            print(f"[worker-{worker_id}] task failed with rc={rc}: {task['model']} / {task['config']}")
            log_failure(worker_id, task, rc)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DL LOGO campaign queue worker")
    parser.add_argument("--worker-id", type=int, default=0, help="Worker identifier for logging")
    parser.add_argument("--init-only", action="store_true", help="Initialize the queue and exit")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing queue")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.init_only:
        init_queue(force=args.force)
        return 0
    if not QUEUE_PATH.exists():
        print(f"Queue not found at {QUEUE_PATH}; run with --init-only first.")
        return 1
    return work_loop(args.worker_id)


if __name__ == "__main__":
    sys.exit(main())
