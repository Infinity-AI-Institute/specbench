"""Drafter share of each decode step, for any speculative method on the V2 model runner.

vLLM's own StepTimingCollector only instruments the profiling path, so this wraps the speculator's propose() with
CUDA events. Per real (non-dummy) step: drafter_ms = propose start -> end, step_ms = previous propose end -> this one
(the whole GPU step: target forward, sampling, verification, drafting). Gaps over GAP_MS are idle time between
requests or cells and are not counted. Cumulative totals per batch size go to $SAR_STEP_TIMING (JSON, rewritten every
FLUSH steps after one event sync); specbench/bench.py reads it before and after each cell and keeps the difference.
Activated by register() below when SPECBENCH_STEP_TIMING is set (or by the older sar_vllm plugin with
SAR_STEP_TIMING); install() wraps the runner once whichever plugin calls it first.
"""
import json
import os
from collections import defaultdict

import torch

FLUSH = 64
GAP_MS = 50.0


def register() -> None:
    """vLLM general plugin entry point (pyproject: vllm.general_plugins). Active only when the runner sets
    SPECBENCH_STEP_TIMING, so installing specbench into the engine venv changes nothing for other servers."""
    if os.environ.get("SPECBENCH_STEP_TIMING"):
        install(os.environ["SPECBENCH_STEP_TIMING"])


def install(path: str) -> None:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    orig_init = GPUModelRunner.__init__
    if getattr(orig_init, "_sar_steptime", False):
        return

    def init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        if self.speculator is not None:
            _wrap(self.speculator, path)

    init._sar_steptime = True
    GPUModelRunner.__init__ = init


def _wrap(spec, path):
    orig = spec.propose
    pending = []                     # (start, end, num_reqs) not yet resolved
    tot = defaultdict(lambda: [0, 0.0, 0.0])   # num_reqs -> [steps, step_ms, drafter_ms]
    state = {"prev_end": None}

    def flush():
        pending[-1][1].synchronize()
        for s, e, n in pending:
            prev = state["prev_end"]
            if prev is not None:
                step = prev.elapsed_time(e)
                if step <= GAP_MS:
                    t = tot[n]
                    t[0] += 1
                    t[1] += step
                    t[2] += s.elapsed_time(e)
            state["prev_end"] = e
        pending.clear()
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({str(k): v for k, v in sorted(tot.items())}, f)
        os.replace(tmp, path)

    def propose(input_batch, *args, **kwargs):
        if kwargs.get("dummy_run") or torch.cuda.is_current_stream_capturing():
            return orig(input_batch, *args, **kwargs)
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        out = orig(input_batch, *args, **kwargs)
        e.record()
        pending.append((s, e, int(input_batch.num_reqs)))
        if len(pending) >= FLUSH:
            flush()
        return out

    spec.propose = propose
