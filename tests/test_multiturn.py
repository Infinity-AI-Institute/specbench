"""Tests for the multi-turn protocol that need no GPU: uv run --with pytest --with aiohttp pytest"""
import asyncio
import copy
import hashlib
import json
from pathlib import Path

import pytest
from aiohttp import web

from specbench import campaign, parity, replay, rules, sessions, weights

ROOT = Path(__file__).resolve().parent.parent
V2 = "qwen4-35b-a3b-fp8-b300-mt-v2"


def definition():
    return rules.load(ROOT / "configs" / "targets" / f"{V2}.json")


def method(name):
    return rules.load(ROOT / "configs" / "methods" / V2 / f"{name}.json")


# rules

def test_every_committed_definition_and_method_still_loads():
    for t in (ROOT / "configs" / "targets").glob("*.json"):
        d = rules.load(t)
        assert rules.check_definition(d) == [], t.name
        for m in (ROOT / "configs" / "methods" / d["id"]).glob("*.json"):
            if "allowed_methods" not in d:
                assert rules.check_submission(rules.load(m), d) == [], m


def test_prefix_caching_only_under_the_multiturn_protocol():
    old = rules.load(ROOT / "results/single-turn/runs/qwen38-27b-b300-v1/none-20261105T214904Z/definition.json")
    old["server"]["prefix_caching"] = True
    assert any("prefix caching must be off" in e for e in rules.check_definition(old))
    new = definition()
    new["server"]["prefix_caching"] = False
    assert any("prefix caching on" in e for e in rules.check_definition(new))


def test_unknown_protocol_is_refused():
    assert rules.check_definition({**definition(), "protocol": "multiturn-v9"})


def test_a_cell_may_not_have_more_users_than_sessions():
    d = definition()
    d["cells"]["256"]["sessions"] = 200
    assert any("concurrency 256" in e for e in rules.check_definition(d))


@pytest.mark.parametrize("key,value", [("attention_backend", "FLASH_ATTN"), ("draft_sample_method", "probabilistic"),
                                       ("rejection_sample_method", "block")])
def test_a_submission_may_not_set_shared_settings(key, value):
    s = method("dflash2_incoai")
    s["speculative_config"][key] = value
    assert any(key in e for e in rules.check_submission(s, definition()))


def test_every_arm_gets_the_same_server_flags():
    pytest.importorskip("specbench.run_mt")
    from specbench import run_mt
    d, got = definition(), {}
    for arm in d["arms"]:
        s = method(arm)
        got[arm], sc = run_mt.server_args(d, s, "/t", "/d" if s.get("drafter") else None)
        if sc:
            assert {k: sc[k] for k in d["verification"]} == d["verification"]
    shared = got["none"]
    assert "--enable-prefix-caching" in shared and shared[shared.index("--host") + 1] == "127.0.0.1"
    assert all(a[:len(shared)] == shared for a in got.values())
    dfl = [got[a][:-1] for a in d["arms"] if a.startswith("dflash2")]
    assert all(x == dfl[0] for x in dfl) and "--hf-overrides" in dfl[0]


# workload

def session(i, turns, start=1500, step=500):
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": f"task {i}"}]
    for t in range(turns):
        msgs += [{"role": "assistant", "content": f"a{i}.{t}"}, {"role": "user", "content": f"u{i}.{t}"}]
    return {"id": f"session-{i}", "instance_id": f"r-{i}", "messages": msgs[:2 * turns],
            "turns": [{"cut": 2 + 2 * t, "prompt_tokens": start + step * t} for t in range(turns)]}


def test_buckets_have_no_gap_or_overlap():
    assert [sessions.bucket(n) for n in (999, 1000, 3999, 4000, 8000, 16000, 32767, 32768)] == \
        [None, "1-4k", "1-4k", "4-8k", "8-16k", "16-32k", "16-32k", None]


def test_pick_window_stays_inside_the_limit():
    import random
    lens = [(i, 1000 * i) for i in range(1, 40)]
    for _ in range(50):
        i = sessions.pick_window(lens, 3, 5, 32000, random.Random())
        assert 16000 <= lens[i][1] and lens[i + 4][1] <= 32000
    assert sessions.pick_window(lens[:10], 3, 2, 32000, random.Random()) is None


def test_queue_hands_out_long_sessions_first():
    q = replay.queue_order([session(0, 2), session(1, 5), session(2, 3), session(3, 9)], 3)
    assert [len(s["turns"]) for s in q] == [5, 3, 2]


def test_open_schedule_is_fixed_ordered_and_at_rate():
    wl = [session(i, 2 + i % 4) for i in range(400)]
    a = replay.open_schedule(wl, 1000, 8.0, 64, 0)
    assert a == replay.open_schedule(wl, 1000, 8.0, 64, 0)
    assert a[-1][0] == pytest.approx(1000 / 8, rel=0.1)
    seen = {}
    for _, s, t in a:
        assert t == seen.get(s, -1) + 1
        seen[s] = t
    with pytest.raises(replay.CellError):
        replay.open_schedule(wl[:4], 1000, 8.0, 4, 0)


def test_tokens_between_counts_partial_requests():
    r = {"first": 10.0, "last": 20.0, "tokens": 101}
    assert replay.tokens_between([r], 0, 30) == 101
    assert replay.tokens_between([r], 15, 30) == pytest.approx(50)
    assert replay.tokens_between([r], 21, 30) == 0


def test_percentile_is_nearest_rank():
    xs = list(range(1, 101))
    assert [replay.pct(xs, q) for q in (50, 90, 99, 100)] == [50, 90, 99, 100]
    assert replay.pct([7], 99) == 7 and replay.pct([], 50) is None


# the client against a stand-in server

class Fake:
    """Answers like vLLM: 5 output tokens, 2 verify steps that accept 3 drafts. Records what it saw."""

    def __init__(self):
        self.now = self.peak = self.drafts = self.acc = self.resets = 0
        self.seen, self.fail = [], False

    async def chat(self, req):
        b = await req.json()
        self.now += 1
        self.peak = max(self.peak, self.now)
        self.seen.append(b)
        if not b.get("stream"):
            self.now -= 1
            return web.json_response({"prompt_token_ids": [1, 2, 3], "choices": [{}]})
        await asyncio.sleep(0.02)
        self.now -= 1
        if self.fail:
            return web.Response(status=500, text="broken")
        self.drafts += 2
        self.acc += 3
        n = 1500 + 500 * (len(b["messages"]) // 2 - 1)
        ev = [{"choices": [{"index": 0, "delta": {"content": c}, "finish_reason": None}]} for c in "hello"]
        ev += [{"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
               {"choices": [], "usage": {"prompt_tokens": n, "completion_tokens": 5},
                "metrics": {"speculative_decoding": {"num_spec_steps": 2, "num_accepted_draft_tokens": 3}}}]
        return web.Response(text="".join(f"data: {json.dumps(e)}\n\n" for e in ev) + "data: [DONE]\n\n",
                            content_type="text/event-stream")

    async def completions(self, req):
        b = await req.json()
        self.seen.append(b)
        best = b["prompt"][-1] + 1                    # this target always counts up
        return web.json_response({"choices": [{"logprobs": {"top_logprobs": [{f"token_id:{best}": -0.1, "token_id:99": -2.1}]}}]})

    async def metrics(self, _):
        return web.Response(text=f'vllm:spec_decode_num_drafts_total{{engine="0"}} {self.drafts}\n'
                                 f'vllm:spec_decode_num_accepted_tokens_total{{engine="0"}} {self.acc}\n'
                                 f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{engine="0",position="0"}} {self.acc}\n')

    async def reset(self, _):
        self.resets += 1
        return web.json_response({"success": self.now == 0})


def with_server(fn):
    async def go():
        fake = Fake()
        app = web.Application()
        app.add_routes([web.post("/v1/chat/completions", fake.chat), web.get("/metrics", fake.metrics),
                        web.post("/v1/completions", fake.completions),
                        web.post("/reset_prefix_cache", fake.reset)])
        run = web.AppRunner(app)
        await run.setup()
        site = web.TCPSite(run, "127.0.0.1", 0, backlog=1024)
        await site.start()
        try:
            return await fn(fake, f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}")
        finally:
            await run.cleanup()
    return asyncio.run(go())


SAMP = {"temperature": 1.0, "max_tokens": 8}


def test_closed_cell_runs_every_turn_in_order_above_100_connections():
    wl = [session(i, 2 + i % 3) for i in range(300)]

    async def go(fake, url):
        tr = []
        return fake, tr, await replay.closed_cell(url, wl, 120, 300, SAMP, tr)
    fake, tr, r = with_server(go)
    assert r["requests"] == len(tr) == sum(len(s["turns"]) for s in wl)
    assert fake.peak == 120 and fake.resets == 1
    assert r["accept_len"] == 2.5 and r["accept_counter_ratio"] == 1.0
    assert r["by_context"]["1-4k"]["accept_len"] == 2.5 and r["by_context"]["16-32k"]["requests"] == 0
    ends = {}
    for x in sorted(tr, key=lambda x: (x["session"], x["turn"])):
        if x["turn"]:
            assert x["sent"] >= ends[x["session"]]
        ends[x["session"]] = x["end"]
    assert len({x["seed"] for x in tr}) == len(tr)


def test_closed_cell_sends_identical_work_every_time():
    wl = [session(i, 3) for i in range(20)]

    async def go(fake, url):
        await replay.closed_cell(url, wl, 4, 20, SAMP)
        return sorted(json.dumps(b, sort_keys=True) for b in fake.seen)
    assert with_server(go) == with_server(go)


def test_a_failed_request_fails_the_cell():
    async def go(fake, url):
        fake.fail = True
        await replay.closed_cell(url, [session(i, 2) for i in range(4)], 2, 4, SAMP)
    with pytest.raises(ExceptionGroup):
        with_server(go)


def test_closed_cell_refuses_cloned_sessions():
    with pytest.raises(replay.CellError):
        asyncio.run(replay.closed_cell("http://127.0.0.1:1", [session(0, 2)] * 3, 8, 8, SAMP))


def test_open_cell_reports_ttft_percentiles():
    wl = [session(i, 3) for i in range(60)]

    async def go(_, url):
        return await replay.open_cell(url, wl, 90, 200.0, 20, 0, SAMP)
    r = with_server(go)
    assert r["requests"] == 90 and r["ttft_ms_p50"] <= r["ttft_ms_p90"] <= r["ttft_ms_p99"]


# parity

def g(ids, i=0, **kw):
    return {"bucket": "1-4k", "session": f"session-{i}", "turn": 0, "token_ids": ids, **kw}


def test_parity_finds_the_first_difference_and_its_gap():
    ref = [g([1, 2, 3, 4]), g([5, 6], 1), g([7, 8], 2)]
    lp = [g([1, 2, 3, 4], top=[[[1, -.1]], [[2, -.7], [9, -.8]], [[3, 0]], [[4, 0]]]),
          g([5, 6], 1, top=[[[5, 0]], [[6, -.01], [4, -5]]]), g([7, 8], 2, top=[[[7, 0]], [[8, 0], [1, -9]]])]
    r = parity.compare(ref, [g([1, 9, 9]), g([5, 6], 1), g([7, 3], 2)], lp)
    assert [x["exact"] for x in r] == [False, True, False] and r[0]["matched"] == 1
    assert r[0]["gap"] == pytest.approx(0.1) and r[2]["gap"] is None
    s = parity.summary(r)
    assert s["near_ties"] == 1 and s["outside_top5"] == 1 and s["differ"] == 2


def test_parity_verdict_has_no_tolerance():
    assert parity.verdict({"differ": 0}, {"differ": 0}) == "EXACT"
    assert parity.verdict({"differ": 1}, {"differ": 0}) == "BELOW FLOOR"
    assert parity.verdict({"differ": 3}, {"differ": 3}) == "AT FLOOR"


def test_scoring_rates_each_token_given_the_same_text():
    async def go(_, url):
        return await replay.score(url, [session(0, 2)], [g([4, 5, 99, 100, 7])], 16)
    assert [x["gap"] for x in with_server(go)] == [0, 0, 2.0, 0, None]


def test_rate_scores_compares_with_no_speculation(tmp_path):
    def rows(arm, rep, bad):
        return [{"arm": arm, "repeat": rep, "gap": 3.0 if i < bad else 0} for i in range(1000)]
    replay.dump(tmp_path / "scores.jsonl", rows("none", 0, 20) + rows("none", 1, 20) + rows("good", 0, 22) + rows("bad", 0, 60))
    r = parity.rate_scores([("none", 1, tmp_path), ("good", 0, "x")])
    assert r[("good", 0)]["p"] > 0.2 and r[("bad", 0)]["p"] < 1e-6 and r[("none", 0)]["p"] is None


def test_fisher_against_a_known_value():
    assert parity.excess_p(3, 4, 1, 4) == pytest.approx(17 / 70)


def test_parity_prompts_are_balanced_and_from_distinct_sessions():
    wl = [session(i, 6, start=(1500, 5000, 9000, 17000)[i % 4], step=900) for i in range(200)]
    p = replay.parity_prompts(wl, 16)
    assert len(p) == 64 and len({i for _, i, _ in p}) == 64
    assert all(sessions.bucket(wl[i]["turns"][j]["prompt_tokens"]) == b for b, i, j in p)


# campaign and weights

def test_plan_is_mirrored():
    assert [x for _, x in campaign.plan("ABCDE")] == list("ABCDEEDCBA")


def test_resume_skips_only_complete_runs_and_refuses_changed_inputs(tmp_path):
    base = {"campaign": "t", "partial": False, "repeat": 0, "definition": {"sha256": "d"}, "runner": {"a.py": "1"}}
    for name, status in (("none", "ok"), ("mtp3", "stopped")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "manifest.json").write_text(json.dumps(
            {**base, "status": status, "submission": {"name": name, "sha256": "s"}}))
    done = campaign.completed(tmp_path, "t")
    assert set(done) == {(0, "none")} and campaign.completed(tmp_path, "other") == {}
    assert campaign.mismatches(done, "d", {"none": "s"}, {"a.py": "1"}) == []
    assert campaign.mismatches(done, "d", {"none": "s"}, {"a.py": "2"})


def test_weights_must_match_the_revision(tmp_path):
    m = tmp_path / "m"
    m.mkdir()
    (m / "config.json").write_bytes(b"{}")
    (m / "model.safetensors").write_bytes(b"weights")
    tree = {"config.json": {"git": hashlib.sha1(b"blob 2\0{}").hexdigest()},
            "model.safetensors": {"sha256": hashlib.sha256(b"weights").hexdigest()}}
    assert len(weights.verify(m, "a/b", "r", tmp_path / "rc", tree)) == 2
    (m / "model.safetensors").write_bytes(b"changed")
    with pytest.raises(SystemExit):
        weights.verify(m, "a/b", "r", tmp_path / "rc", tree)
    (m / "model.safetensors").write_bytes(b"weights")
    (m / "extra.py").write_text("")
    with pytest.raises(SystemExit):
        weights.verify(m, "a/b", "r2", tmp_path / "rc", copy.deepcopy(tree))
