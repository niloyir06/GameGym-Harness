"""Parallel local multi-GPU launcher draining a directory of SeedSpec YAMLs."""

from __future__ import annotations

import queue
import subprocess
import sys
import threading
import time
from pathlib import Path


def launch_local_fleet(
    seeds_dir: Path,
    out_dir: Path,
    gpus: list[str],
    extra_args: list[str],
) -> dict[str, int]:
    """Drain all `*.yaml` seeds in `seeds_dir` across `gpus` in parallel (1 worker per GPU)."""
    seed_files = sorted(seeds_dir.glob("*.yaml"))
    if not seed_files:
        raise FileNotFoundError(f"No *.yaml seed specs found in {seeds_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    q: queue.Queue[Path] = queue.Queue()
    for sf in seed_files:
        q.put(sf)

    results: dict[str, int] = {}
    lock = threading.Lock()

    def worker(gpu_id: str) -> None:
        while True:
            try:
                sf = q.get_nowait()
            except queue.Empty:
                return
            run_id = sf.stem
            log_file = out_dir / f"{run_id}.fleet.log"
            cmd = [
                sys.executable,
                "-m",
                "gamegym.cli",
                "run",
                "--seed",
                str(sf),
                "--out",
                str(out_dir / run_id),
                "--gpu",
                gpu_id,
                *extra_args,
            ]
            t0 = time.time()
            with open(log_file, "w", encoding="utf-8") as fh:
                proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT)
            with lock:
                results[run_id] = proc.returncode
                print(
                    f"[fleet gpu={gpu_id}] {run_id} rc={proc.returncode} wall={time.time() - t0:.1f}s",
                    flush=True,
                )
            q.task_done()

    threads = [threading.Thread(target=worker, args=(g,), daemon=False) for g in gpus]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results
