"""Multi-turn replay client (protocol multiturn-v2): closed-loop and open-loop cells, and greedy decodes for parity.

Closed loop: C users. Each user takes the next session from one fixed queue, sends its turns in order (each after the
previous reply has finished), then takes the next session. The queue is the first N sessions of the workload file,
longest first, so users run out of work at nearly the same time. Every request always runs: a fixed amount of work,
never a time cap. The prefix cache is reset before the cell.

Open loop: request i is sent at a Poisson arrival time drawn from a fixed seed, whether or not earlier replies have
finished, so a faster server cannot create its own queue. Requests rotate over a fixed number of live sessions, which
keeps a session's turns in order and several seconds apart. TTFT is counted from the scheduled arrival time.

Acceptance by context bucket: vLLM's /metrics counters are server-wide, so they cannot say which prompt an accepted
token belongs to. The server is started with --enable-per-request-metrics and --per-request-spec-decode-metrics
summary, which return each request's own verify-step and accepted-token counts with its reply. A bucket's acceptance
length is 1 + accepted / steps summed over the requests whose prompt (server's count) falls in that bucket, and the sum
over all requests is checked against the server-wide counters over the same cell (`accept_counter_ratio`).
"""
import asyncio
import json
import random
import re
import time

import aiohttp

from .sessions import BUCKETS, bucket

try:
    from orjson import loads
except ImportError:
    from json import loads

M = "vllm:"
SUMMED = ("spec_decode_num_drafts_total", "spec_decode_num_accepted_tokens_total", "spec_decode_num_draft_tokens_total",
          "num_preemptions_total", "prefix_cache_queries_total", "prefix_cache_hits_total", "prompt_tokens_total",
          "generation_tokens_total")
GAUGES = ("num_requests_running", "num_requests_waiting", "kv_cache_usage_perc")
LINE = re.compile(r"^vllm:([a-z_]+)(?:\{([^}]*)\})? ([0-9.eE+-]+)$", re.M)


class CellError(RuntimeError):
    pass


def parse_metrics(txt):
    out = {k: 0.0 for k in SUMMED + GAUGES}
    pos = {}
    for name, labels, v in LINE.findall(txt):
        if name in out:
            out[name] += float(v)
        elif name == "spec_decode_num_accepted_tokens_per_pos_total":
            p = re.search(r'position="(\d+)"', labels)
            if p:
                pos[int(p.group(1))] = pos.get(int(p.group(1)), 0.0) + float(v)
    out["pos"] = pos
    return out


async def metrics(http, url):
    async with http.get(url + "/metrics") as r:
        return parse_metrics(await r.text())


async def reset_cache(http, url, tries=60):
    """Empty the prefix cache. The server refuses while blocks are still held, so retry until it reports success."""
    for _ in range(tries):
        async with http.post(url + "/reset_prefix_cache") as r:
            if r.status == 200 and (await r.json()).get("success"):
                return
        await asyncio.sleep(0.5)
    raise CellError("prefix cache reset never succeeded")


def pct(xs, q):
    """Nearest-rank percentile (q in 0..100)."""
    xs = sorted(xs)
    if not xs:
        return None
    k = max(0, -(-len(xs) * q // 100) - 1)
    return xs[int(k)]


async def one(http, url, msgs, seed, sampling, t_sched=None):
    """One streamed request. Times are time.perf_counter() values."""
    body = {"model": "target", "messages": msgs, "stream": True, "seed": seed,
            "stream_options": {"include_usage": True}, **sampling}
    t0 = time.perf_counter()
    first = last = None
    usage, spec, finish, text = {}, None, None, []
    async with http.post(url + "/v1/chat/completions", json=body) as r:
        if r.status != 200:
            raise CellError(f"HTTP {r.status}: {(await r.text())[:300]}")
        async for line in r.content:
            if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                continue
            d = loads(line[6:])
            if d.get("error"):
                raise CellError(f"stream error: {d['error']}")
            if d.get("usage"):
                usage = d["usage"]
            if d.get("metrics"):
                spec = d["metrics"].get("speculative_decoding") or spec
            for ch in d.get("choices") or ():
                finish = ch.get("finish_reason") or finish
                dl = ch.get("delta") or {}
                piece = dl.get("content") or dl.get("reasoning_content") or dl.get("reasoning")
                if piece:
                    last = time.perf_counter()
                    first = first or last
                    text.append(piece)
    end = time.perf_counter()
    if finish is None or not usage.get("completion_tokens"):
        raise CellError("reply ended without a finish reason or token usage")
    if first is None:                         # only special tokens were produced
        first = last = end
    return {"sent": t0, "sched": t_sched if t_sched is not None else t0, "first": first, "last": last, "end": end,
            "tokens": usage["completion_tokens"], "prompt_tokens": usage["prompt_tokens"],
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"), "finish": finish,
            "spec": {k: spec[k] for k in ("num_spec_steps", "num_accepted_draft_tokens")} if spec else None,
            "text": "".join(text)}


class Watch:
    """Samples the server gauges every 2 s and the client's own event-loop delay every 20 ms during a cell."""

    def __init__(self, http, url):
        self.http, self.url = http, url
        self.kv = self.run = self.wait = 0.0
        self.lag = []

    async def _gauges(self):
        while True:
            m = await metrics(self.http, self.url)
            self.kv = max(self.kv, m["kv_cache_usage_perc"])
            self.run = max(self.run, m["num_requests_running"])
            self.wait = max(self.wait, m["num_requests_waiting"])
            await asyncio.sleep(2)

    async def _lag(self):
        while True:
            t = time.perf_counter()
            await asyncio.sleep(0.02)
            self.lag.append(time.perf_counter() - t - 0.02)

    async def __aenter__(self):
        self.tasks = [asyncio.create_task(self._gauges()), asyncio.create_task(self._lag())]
        return self

    async def __aexit__(self, *_):
        for t in self.tasks:
            t.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)

    def row(self):
        return {"kv_usage_max": self.kv, "running_max": self.run, "waiting_max": self.wait,
                "client_lag_ms_p99": 1000 * (pct(self.lag, 99) or 0)}


def queue_order(sessions, n):
    """The first n sessions, most turns first (ties keep file order): the last sessions handed out are the shortest,
    which keeps the tail with fewer than C requests in flight short."""
    return sorted(sessions[:n], key=lambda s: -len(s["turns"]))


def tokens_between(recs, a, b):
    """Output tokens produced in [a, b]: the first token at `first`, the rest spread evenly up to `last`."""
    tot = 0.0
    for r in recs:
        tot += a <= r["first"] <= b
        span = r["last"] - r["first"]
        if span > 0:
            tot += (r["tokens"] - 1) * max(0.0, min(b, r["last"]) - max(a, r["first"])) / span
        elif a <= r["last"] <= b:
            tot += r["tokens"] - 1
    return tot


def summarize(recs, m0, m1, wall):
    toks = sum(r["tokens"] for r in recs)
    ttft = [r["first"] - r["sched"] for r in recs]
    tpot = [(r["last"] - r["first"]) / (r["tokens"] - 1) for r in recs if r["tokens"] > 1]
    d = {k: m1[k] - m0[k] for k in SUMMED}
    drafts, acc = d["spec_decode_num_drafts_total"], d["spec_decode_num_accepted_tokens_total"]
    out = {"requests": len(recs), "out_tokens": toks, "prompt_tokens": sum(r["prompt_tokens"] for r in recs),
           "wall_s": wall, "out_tok_s": toks / wall, "req_s": len(recs) / wall,
           "tpot_ms_p50": 1000 * pct(tpot, 50) if tpot else None,
           **{f"ttft_ms_p{q}": 1000 * pct(ttft, q) for q in (50, 90, 99)},
           "finish_length_frac": sum(r["finish"] == "length" for r in recs) / len(recs),
           "preemptions": d["num_preemptions_total"],
           "prefix_hit_rate": d["prefix_cache_hits_total"] / max(d["prefix_cache_queries_total"], 1),
           "server_generation_tokens": d["generation_tokens_total"],
           "accept_len": 1 + acc / drafts if drafts else None,
           "accept_rate_by_pos": [(m1["pos"][i] - m0["pos"].get(i, 0.0)) / drafts for i in sorted(m1["pos"])]
           if drafts else None}
    by = {}
    for _, _, name in BUCKETS:
        rs = [r for r in recs if bucket(r["prompt_tokens"]) == name]
        sp = [r["spec"] for r in rs if r["spec"]]
        steps = sum(s["num_spec_steps"] for s in sp)
        t = [r["first"] - r["sched"] for r in rs]
        by[name] = {"requests": len(rs), "out_tokens": sum(r["tokens"] for r in rs), "spec_steps": steps,
                    "accept_len": 1 + sum(s["num_accepted_draft_tokens"] for s in sp) / steps if steps else None,
                    "ttft_ms_p50": 1000 * pct(t, 50) if t else None}
    out["by_context"] = by
    sp = [r["spec"] for r in recs if r["spec"]]
    # 1.0 means the per-request counts add up to the server-wide counter: nothing missing from the bucket values
    out["accept_counter_ratio"] = sum(s["num_accepted_draft_tokens"] for s in sp) / acc if acc else None
    return out


def client(total=7200):
    # limit=0: aiohttp's default of 100 connections would silently cap every cell above concurrency 100
    return aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=total), connector=aiohttp.TCPConnector(limit=0),
                                 read_bufsize=1 << 20)


async def closed_cell(url, sessions, C, n_sessions, sampling, trace=None):
    q = queue_order(sessions, n_sessions)
    if len(q) < C:
        raise CellError(f"concurrency {C} needs at least {C} distinct sessions, got {len(q)}")
    index = {s["id"]: i for i, s in enumerate(sessions)}
    recs, state = [], {"next": 0, "dry": None}
    async with client() as http:
        await reset_cache(http, url)
        m0 = await metrics(http, url)

        async def user():
            while True:
                k = state["next"]
                if k >= len(q):
                    state["dry"] = state["dry"] or time.perf_counter()
                    return
                state["next"] += 1
                s = q[k]
                for j, t in enumerate(s["turns"]):
                    r = await one(http, url, s["messages"][:t["cut"]], index[s["id"]] * 100 + j, sampling)
                    recs.append({"session": s["id"], "turn": j, "seed": index[s["id"]] * 100 + j, "slot": k, **r})

        async with Watch(http, url) as w:
            t0 = time.perf_counter()
            async with asyncio.TaskGroup() as tg:          # the first failed request fails the cell
                for _ in range(C):
                    tg.create_task(user())
            wall = time.perf_counter() - t0
        m1 = await metrics(http, url)
    out = summarize(recs, m0, m1, wall)
    # steady state: from the moment every user's opening request has its first token, to the first user with no work
    a = max(r["first"] for r in recs if r["slot"] < C and r["turn"] == 0)
    b = state["dry"]
    out.update({"sessions": len(q), "steady_s": max(0.0, b - a), "ramp_s": a - t0, "tail_s": t0 + wall - b,
                "steady_tok_s": tokens_between(recs, a, b) / (b - a) if b - a > 5 else None, **w.row()})
    finish_trace(trace, recs, t0)
    return out


def open_schedule(sessions, n, rate, live, seed):
    """[(arrival s, session, turn)]: exponential gaps at `rate` per second; requests rotate over `live` sessions, and a
    finished session's place is taken by the next one in file order."""
    rng, t, out = random.Random(seed), 0.0, []
    slots = [[i, 0] for i in range(live)]
    nxt = live
    k = 0
    while len(out) < n:
        s = slots[k % len(slots)]
        k += 1
        if s[0] is None:
            if all(x[0] is None for x in slots):
                raise CellError(f"workload has too few turns for {n} open-loop requests")
            continue
        t += rng.expovariate(rate)
        out.append((t, s[0], s[1]))
        s[1] += 1
        if s[1] == len(sessions[s[0]]["turns"]):
            s[0], s[1] = (nxt, 0) if nxt < len(sessions) else (None, 0)
            nxt += 1
    return out


async def open_cell(url, sessions, n, rate, live, seed, sampling, trace=None):
    plan = open_schedule(sessions, n, rate, live, seed)
    recs, done = [], {}
    overlap = 0
    async with client() as http:
        await reset_cache(http, url)
        m0 = await metrics(http, url)
        async with Watch(http, url) as w:
            t0 = time.perf_counter()

            async def fire(at, i, j):
                nonlocal overlap
                await asyncio.sleep(max(0.0, t0 + at - time.perf_counter()))
                overlap += j > 0 and (i, j - 1) not in done
                s = sessions[i]
                r = await one(http, url, s["messages"][:s["turns"][j]["cut"]], i * 100 + j, sampling, t_sched=t0 + at)
                done[(i, j)] = True
                recs.append({"session": s["id"], "turn": j, "seed": i * 100 + j, **r})

            async with asyncio.TaskGroup() as tg:
                for p in plan:
                    tg.create_task(fire(*p))
            wall = time.perf_counter() - t0
        m1 = await metrics(http, url)
    out = summarize(recs, m0, m1, wall)
    third = len(plan) // 3
    order = sorted(recs, key=lambda r: r["sched"])
    # if the queue were growing (rate above capacity) the last third's median TTFT would run away from the first's
    out.update({"rate": rate, "arrivals_s": plan[-1][0], "live_sessions": live, "overlapping_turns": overlap,
                "ttft_ms_p50_first_third": 1000 * pct([r["first"] - r["sched"] for r in order[:third]], 50),
                "ttft_ms_p50_last_third": 1000 * pct([r["first"] - r["sched"] for r in order[-third:]], 50), **w.row()})
    finish_trace(trace, recs, t0)
    return out


def finish_trace(trace, recs, t0):
    """Copy the records into `trace` with times relative to the start of the cell."""
    if trace is None:
        return
    for r in sorted(recs, key=lambda r: r["sent"]):
        x = dict(r)
        for k in ("sent", "sched", "first", "last", "end"):
            x[k] = round(x[k] - t0, 5)
        trace.append(x)


async def warmup(url, sessions, C):
    """Untimed: one short reply from C different sessions at once, so kernels compiled on first use are ready before
    the first timed cell. The next cell resets the prefix cache."""
    async with client() as http:
        await asyncio.gather(*[one(http, url, s["messages"][:s["turns"][0]["cut"]], i, {"temperature": 0.0, "max_tokens": 64})
                               for i, s in enumerate(sessions[-C:])])


def parity_prompts(sessions, per_bucket):
    """`per_bucket` prompts in each context bucket: at most one turn per session, in file order."""
    have = {b[2]: [] for b in BUCKETS}
    for i, s in enumerate(sessions):
        opts = {}
        for j, t in enumerate(s["turns"]):
            opts.setdefault(bucket(t["prompt_tokens"]), (i, j))
        for b, ij in sorted(opts.items(), key=lambda kv: len(have[kv[0]])):
            if len(have[b]) < per_bucket:
                have[b].append(ij)
                break
        if all(len(v) == per_bucket for v in have.values()):
            break
    return [(b, i, j) for b, v in have.items() for i, j in v]


async def greedy(url, sessions, picks, conc, max_tokens, top_logprobs=0):
    """Greedy (temperature 0) token ids, `conc` at a time, from an empty prefix cache."""
    sem = asyncio.Semaphore(conc)
    async with client() as http:
        await reset_cache(http, url)

        async def run(b, i, j):
            s = sessions[i]
            body = {"model": "target", "messages": s["messages"][:s["turns"][j]["cut"]], "temperature": 0.0,
                    "max_tokens": max_tokens, "return_token_ids": True}
            if top_logprobs:
                body.update({"logprobs": True, "top_logprobs": top_logprobs, "return_tokens_as_token_ids": True})
            async with sem, http.post(url + "/v1/chat/completions", json=body) as r:
                if r.status != 200:
                    raise CellError(f"greedy HTTP {r.status}: {(await r.text())[:300]}")
                d = await r.json()
            c = d["choices"][0]
            if not c.get("token_ids"):
                raise CellError("server returned no token ids; parity needs them")
            m = c.get("message") or {}
            out = {"bucket": b, "session": s["id"], "turn": j, "prompt_tokens": d["usage"]["prompt_tokens"],
                   "token_ids": c["token_ids"], "finish": c.get("finish_reason"),
                   "text": (m.get("reasoning_content") or m.get("reasoning") or "") + (m.get("content") or "")}
            if top_logprobs:
                lp = (c.get("logprobs") or {}).get("content") or []
                # the best tokens at each position as [token id, log probability], used by parity.py
                out["top"] = [[[int(t["token"].split(":")[1]), round(t["logprob"], 4)] for t in x["top_logprobs"]]
                              for x in lp]
            return out
        return await asyncio.gather(*[run(*p) for p in picks])


async def score(url, sessions, recs, positions, conc=8):
    """How a no-speculation server rates another server's greedy replies. For up to `positions` evenly spaced tokens of
    each reply, send the prompt plus the reply up to that token and ask for the next token's five best log
    probabilities. `gap` is the best one's log probability minus that of the token the reply contains (0 when they are
    the same token, None when it is not among the five)."""
    sem = asyncio.Semaphore(conc)
    index = {s["id"]: s for s in sessions}
    async with client() as http:
        async def post(path, body):
            async with sem, http.post(url + path, json={"model": "target", "temperature": 0.0, "max_tokens": 1, **body}) as r:
                if r.status != 200:
                    raise CellError(f"scoring HTTP {r.status}: {(await r.text())[:300]}")
                return await r.json()

        async def run(g):
            s = index[g["session"]]
            d = await post("/v1/chat/completions", {"messages": s["messages"][:s["turns"][g["turn"]]["cut"]],
                                                    "return_token_ids": True})
            prompt, ids = d["prompt_token_ids"], g["token_ids"]
            n = min(positions, len(ids))
            out = []
            for k in sorted({i * len(ids) // n for i in range(n)}):
                d = await post("/v1/completions", {"prompt": prompt + ids[:k], "logprobs": 5,
                                                   "return_tokens_as_token_ids": True})
                top = {int(t.split(":")[1]): v for t, v in d["choices"][0]["logprobs"]["top_logprobs"][0].items()}
                gap = max(top.values()) - top[ids[k]] if ids[k] in top else None
                out.append({"bucket": g["bucket"], "session": g["session"], "turn": g["turn"], "pos": k,
                            "gap": None if gap is None else round(gap, 4)})
            return out
        return [x for xs in await asyncio.gather(*[run(g) for g in recs]) for x in xs]


def dump(path, recs):
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))
