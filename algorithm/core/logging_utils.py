"""Logging shared by all methods. Each run writes two outputs:

  1. results/raw/{method}__{benchmark}__seed{seed}.jsonl
     One record per round (fidelity, cost, regret, diagnostics, wall-clock
     time).

  2. results/status/{method}__{benchmark}__seed{seed}.{ok|fail}
     A completion marker written once at the end of the run. The job
     manager and the monitors use only this marker to decide whether a run
     has finished.
"""
from __future__ import annotations
import json
import os
import time
import traceback
from pathlib import Path
from typing import Optional


def run_id(method: str, benchmark: str, seed: int) -> str:
    return f"{method}__{benchmark}__seed{seed}"


class RunLogger:
    """Logger for a single optimisation run, used as a context manager."""

    def __init__(self, results_dir: str, method: str, benchmark: str, seed: int,
                 meta: Optional[dict] = None):
        self.results_dir = Path(results_dir)
        self.rid = run_id(method, benchmark, seed)
        self.raw_path = self.results_dir / "raw" / f"{self.rid}.jsonl"
        self.status_ok_path = self.results_dir / "status" / f"{self.rid}.ok"
        self.status_fail_path = self.results_dir / "status" / f"{self.rid}.fail"
        self.data_path = self.results_dir / "data" / f"{self.rid}.pt"
        for p in (self.raw_path.parent, self.status_ok_path.parent, self.data_path.parent):
            p.mkdir(parents=True, exist_ok=True)
        # clear any stale status from a previous failed attempt
        self.status_ok_path.unlink(missing_ok=True)
        self.status_fail_path.unlink(missing_ok=True)
        self._f = open(self.raw_path, "w")
        self._t0 = time.time()
        header = {"event": "start", "method": method, "benchmark": benchmark,
                  "seed": seed, "meta": meta or {}}
        self._write(header)

    def _write(self, rec: dict):
        self._f.write(json.dumps(rec) + "\n")
        self._f.flush()

    def log_round(self, **kwargs):
        rec = {"event": "round", "elapsed_s": round(time.time() - self._t0, 3)}
        rec.update(kwargs)
        self._write(rec)

    def finish_ok(self, final_result: dict, torch_payload=None):
        rec = {"event": "end", "status": "ok", "elapsed_s": round(time.time() - self._t0, 3)}
        rec.update(final_result)
        self._write(rec)
        self._f.close()
        if torch_payload is not None:
            import torch
            torch.save(torch_payload, self.data_path)
        self.status_ok_path.write_text(json.dumps(rec))

    def finish_fail(self, exc: Exception):
        rec = {"event": "end", "status": "fail", "elapsed_s": round(time.time() - self._t0, 3),
               "error": str(exc), "traceback": traceback.format_exc()}
        self._write(rec)
        self._f.close()
        self.status_fail_path.write_text(json.dumps(rec))

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is not None:
            self.finish_fail(exc_val)
            return True  # the failure is recorded in the status marker
        return False


def status_of(results_dir: str, method: str, benchmark: str, seed: int) -> str:
    """Return 'ok', 'fail', or 'pending' for a run, from its status marker."""
    rid = run_id(method, benchmark, seed)
    base = Path(results_dir) / "status"
    if (base / f"{rid}.ok").exists():
        return "ok"
    if (base / f"{rid}.fail").exists():
        return "fail"
    return "pending"
