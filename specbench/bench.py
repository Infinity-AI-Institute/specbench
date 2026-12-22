"""Fixed-concurrency benchmark against a running vLLM OpenAI server (127.0.0.1), one row per (workload, concurrency).

  python -m specbench.bench --label mtp3 --wl data/wl --kinds chat,math,code,agentic --conc 1,4,16,64 --out rows.jsonl

(Standalone mode, as used for results/ladder/. `specbench run` calls cell() directly and adds the audit trail.)

Per cell: max(MIN_REQ[kind], 2C) requests from the workload file in order, cycling past its end (same prompts and
seeds for every method), at most C in flight, streamed, sampling temperature 0.6 / top_p 0.95 / top_k 20 (Qwen3.5
thinking-mode settings), max_tokens 1024, seed = request index. Reports output tokens/s over the cell's wall time,
median TPOT (inter-token time after the first token, per request), median TTFT, the mean acceptance length
1 + accepted/drafts and the acceptance rate per draft position (accepted at position i / drafts) from the server's
spec-decode counters (delta over the cell). With --steptime (the server started with SAR_STEP_TIMING, engine/sar_vllm
steptime.py) it also records the cell's mean GPU step time and the drafter's share of it. One untimed warmup request
precedes each cell.
"""
import argparse
import asyncio
import json
import re
import statistics
import time
from pathlib import Path

import aiohttp

SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_tokens": 1024}
COUNTERS = ("vllm:spec_decode_num_drafts", "vllm:spec_decode_num_draft_tokens", "vllm:spec_decode_num_accepted_tokens")
PER_POS = "vllm:spec_decode_num_accepted_tokens_per_pos"
# agentic replies are short (tool calls), so its cells need more requests to last long enough to measure
MIN_REQ = {"agentic": 384}       # 128 at c64 lasted 1.8 s (2026-11-04); 3 passes over the 128 prompts, new seeds


async def metrics(s, url):
    async with s.get(url + "/metrics") as r:
        txt = await r.text()
    out = {}
    for c in COUNTERS:
        vals = [float(m.group(1)) for m in re.finditer(rf"^{re.escape(c)}_total(?:{{[^}}]*}})? ([0-9.e+]+)$", txt, re.M)]
        out[c] = sum(vals)
    pos = {}
    for m in re.finditer(rf"^{re.escape(PER_POS)}_total{{([^}}]*)}} ([0-9.e+]+)$", txt, re.M):
        p = re.search(r'position="(\d+)"', m.group(1))
        if p:
            pos[int(p.group(1))] = pos.get(int(p.group(1)), 0.0) + float(m.group(2))
    out[PER_POS] = pos
    return out


def steptime(path):
    """Cumulative {num_reqs: [steps, step_ms, drafter_ms]} from the server's SAR_STEP_TIMING file."""
    try:
        return {int(k): v for k, v in json.loads(Path(path).read_text()).items()}
    except (OSError, ValueError):
        return {}


async def one(s, url, model, msgs, seed):
    body = {"model": model, "messages": msgs, "stream": True, "seed": seed,
            "stream_options": {"include_usage": True}, **SAMPLING}
    t0 = time.perf_counter()
    first, last, n_chunks, usage, text, finish = None, None, 0, None, [], None
    async with s.post(url + "/v1/chat/completions", json=body) as r:
        r.raise_for_status()
        async for line in r.content:
            line = line.strip()
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            d = json.loads(line[6:])
            if d.get("usage"):
                usage = d["usage"]
            ch = d.get("choices") or []
            if ch and ch[0].get("finish_reason"):
                finish = ch[0]["finish_reason"]
            dl = (ch[0].get("delta") or {}) if ch else {}
            piece = dl.get("content") or dl.get("reasoning_content") or dl.get("reasoning")
            if piece:
                now = time.perf_counter()
                first = first or now
                last = now
                n_chunks += 1
                text.append(piece)
    toks = (usage or {}).get("completion_tokens", 0)
    ttft = (first - t0) if first else None
    tpot = ((last - first) / (toks - 1)) if first and toks > 1 else None
    return {"tokens": toks, "ttft": ttft, "tpot": tpot, "lat": time.perf_counter() - t0,
            "prompt_tokens": (usage or {}).get("prompt_tokens"), "finish": finish, "text": "".join(text)}


async def cell(url, model, prompts, C, st_path=None, trace=None):
    """trace: optional list; one record per timed request (seed, tokens, timings, finish reason, text) is appended."""
    # aiohttp's default TCPConnector caps a session at 100 open connections, so before this fix every cell above
    # c100 (the c128 rows) ran at c100 with the rest queued in the client (server: Running 100, Waiting 0).
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600), connector=conn) as s:
        await one(s, url, model, prompts[0], 10_000)                       # warmup, untimed
        m0 = await metrics(s, url)
        st0 = steptime(st_path) if st_path else {}
        sem = asyncio.Semaphore(C)

        async def run(i, p):
            async with sem:
                return await one(s, url, model, p, i)

        t0 = time.perf_counter()
        res = await asyncio.gather(*[run(i, p) for i, p in enumerate(prompts)])
        wall = time.perf_counter() - t0
        m1 = await metrics(s, url)
    if trace is not None:
        trace.extend({"seed": i, **r} for i, r in enumerate(res))
    d = {k: m1[k] - m0[k] for k in COUNTERS}
    drafts = d["vllm:spec_decode_num_drafts"]
    toks = sum(r["tokens"] for r in res)
    tp = [r["tpot"] for r in res if r["tpot"]]
    tf = [r["ttft"] for r in res if r["ttft"] is not None]
    pos = m1[PER_POS]
    rate = [(pos[i] - m0[PER_POS].get(i, 0.0)) / drafts for i in sorted(pos)] if drafts else None
    out = {"requests": len(res), "out_tokens": toks, "wall_s": wall, "out_tok_s": toks / wall,
           "tpot_ms_med": 1000 * statistics.median(tp) if tp else None,
           "ttft_ms_med": 1000 * statistics.median(tf) if tf else None,
           "accept_len": (1 + d["vllm:spec_decode_num_accepted_tokens"] / drafts) if drafts else None,
           "accept_rate_by_pos": rate,
           "draft_tokens": d["vllm:spec_decode_num_draft_tokens"], "drafts": drafts}
    if st_path:
        await asyncio.sleep(1.0)
        st1 = steptime(st_path)
        steps = sum(v[0] - st0.get(k, [0, 0, 0])[0] for k, v in st1.items())
        step_ms = sum(v[1] - st0.get(k, [0, 0, 0])[1] for k, v in st1.items())
        draft_ms = sum(v[2] - st0.get(k, [0, 0, 0])[2] for k, v in st1.items())
        out.update({"timed_steps": steps, "step_ms_mean": step_ms / steps if steps else None,
                    "drafter_ms_mean": draft_ms / steps if steps else None,
                    "drafter_share": draft_ms / step_ms if step_ms else None})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8123")
    ap.add_argument("--model", default="qwen")
    ap.add_argument("--wl", required=True)
    ap.add_argument("--kinds", default="chat,math,code,agentic")
    ap.add_argument("--conc", default="1,4,16,64")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steptime", default=None, help="the server's SAR_STEP_TIMING file")
    ap.add_argument("--target", default=None, help="model id, recorded in each row")
    ap.add_argument("--min-req", default="", help="per-kind request floor, e.g. chat=8,agentic=64 (large targets, "
                                                    "where a 32-request c1 cell runs ~6 min)")
    a = ap.parse_args()
    for kv in filter(None, a.min_req.split(",")):
        k, v = kv.split("=")
        MIN_REQ[k] = int(v)
    for kind in a.kinds.split(","):
        rows = [json.loads(x) for x in (Path(a.wl) / f"{kind}.jsonl").read_text().splitlines()]
        for C in [int(c) for c in a.conc.split(",")]:
            n = max(MIN_REQ.get(kind, 32), 2 * C)
            msgs = [rows[i % len(rows)]["messages"] for i in range(n)]
            r = asyncio.run(cell(a.url, a.model, msgs, C, a.steptime))
            r.update({"label": a.label, "kind": kind, "conc": C, "target": a.target, "min_req": MIN_REQ.get(kind, 32),
                      "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
            with open(a.out, "a") as f:
                f.write(json.dumps(r) + "\n")
            print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
