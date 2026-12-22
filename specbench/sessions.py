"""Build the multi-turn coding-session workload (protocol multiturn-v2; run on the GPU box).

  specbench sessions OUT_DIR --tokenizer DIR_OR_REPO [--revision SHA] [--source DIR] [--n 1024] [--max-prompt 32000]

Source and held-out split are the ones in workload.py: nebius/SWE-agent-trajectories at its pinned commit, repositories
with crc32(repo) % 10 == 0. Every session comes from its own recorded trajectory, at most two per SWE instance, so no
session is a clone of another; two sessions on the same instance share only the opening task description.

A session is a run of 2 to 6 consecutive agent turns from one trajectory. Turn k is the recorded history up to an
assistant message; the served model writes that message, its reply is measured and thrown away, and turn k+1 sends the
recorded history again, one exchange longer (replay). Consecutive turns share almost their whole prefix, as they do in
a live agent. Each session starts at a chosen depth of its trajectory, so the requests cover 1k to 32k tokens instead
of only the opening turns: session i starts in context bucket i mod 4 and has 2 + (i // 4) mod 5 turns, which keeps
every prefix of the file balanced (a cell at a lower concurrency uses the first sessions of the same file).

Trajectories in which more than 20% of the agent's messages are exact repeats are skipped: a stuck agent repeating one
command is easy to draft and would flatter every drafter.

Writes OUT_DIR/sessions.jsonl ({"id", "instance_id", "messages", "turns": [{"cut", "prompt_tokens"}]}) and
OUT_DIR/manifest.json (source, split, request count per context bucket, sha256). The definition pins that sha256.
"""
import argparse
import hashlib
import json
import random
import sys
import zlib
from pathlib import Path

from .workload import ROLE, SRC, SRC_REV

BUCKETS = ((1000, 4000, "1-4k"), (4000, 8000, "4-8k"), (8000, 16000, "8-16k"), (16000, 32768, "16-32k"))
# 2 to 6 turns, mean 4. Short enough that one user stuck with long replies does not leave a cell running half empty.
MIN_TURNS, TURN_SPAN = 2, 5
PER_INSTANCE = 2
MAX_REPEAT = 0.2


def bucket(n):
    """Context bucket of a prompt of n tokens (lower edge inclusive); None outside 1k to 32k."""
    for lo, hi, name in BUCKETS:
        if lo <= n < hi:
            return name
    return None


def bucket_counts(sessions):
    out = {b[2]: 0 for b in BUCKETS}
    for s in sessions:
        for t in s["turns"]:
            b = bucket(t["prompt_tokens"])
            out[b] = out.get(b, 0) + 1
    return out


def load(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


def to_messages(traj):
    msgs = [{"role": ROLE.get(m["role"], "user"), "content": m["text"]} for m in traj if m["text"]]
    if msgs and msgs[0]["role"] != "system" and len(traj) and traj[0].get("system_prompt"):
        msgs = [{"role": "system", "content": traj[0]["system_prompt"]}] + msgs
    return msgs


def repeat_frac(msgs):
    a = [m["content"] for m in msgs if m["role"] == "assistant"]
    return 1 - len(set(a)) / len(a) if a else 1.0


def pick_window(lens, want, turns, max_prompt, rng):
    """lens: [(cut, approximate prompt tokens)] in order. The index of a random first turn inside bucket `want` with
    `turns` consecutive turns that all stay under max_prompt, or None."""
    lo, hi, _ = BUCKETS[want]
    ok = [i for i in range(len(lens) - turns + 1) if lo <= lens[i][1] < hi and lens[i + turns - 1][1] <= max_prompt]
    return rng.choice(ok) if ok else None


def main(argv=None):
    ap = argparse.ArgumentParser(prog="specbench sessions")
    ap.add_argument("out")
    ap.add_argument("--tokenizer", required=True, help="folder or repo with tokenizer.json and the chat template")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--source", default=None, help="local copy of the dataset snapshot (default: download)")
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--max-prompt", type=int, default=32000)
    a = ap.parse_args(argv)
    import pandas as pd
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer, revision=a.revision)

    by_inst = {}
    for i in range(12):
        f = f"data/train-{i:05d}-of-00012.parquet"
        if a.source:
            p = Path(a.source) / f
        else:
            from huggingface_hub import hf_hub_download
            p = hf_hub_download(SRC, f, repo_type="dataset", revision=SRC_REV)
        df = pd.read_parquet(p, columns=["instance_id", "trajectory"])
        for iid, traj in zip(df["instance_id"], df["trajectory"]):
            if zlib.crc32(iid.rsplit("-", 1)[0].encode()) % 10 == 0:
                msgs = to_messages(traj)
                if repeat_frac(msgs) <= MAX_REPEAT:
                    by_inst.setdefault(iid, []).append(msgs)
    rng = random.Random(0)
    insts = sorted(by_inst)
    rng.shuffle(insts)
    for v in by_inst.values():
        rng.shuffle(v)
    print(f"{len(insts)} held-out instances, {sum(map(len, by_inst.values()))} trajectories", flush=True)

    def rendered(msgs):
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def count(texts):
        return [len(x) for x in tok(texts, add_special_tokens=False)["input_ids"]]

    memo = {}

    def cuts(iid, k):
        """[(cut, approximate tokens)] for trajectory k of an instance, from per-message token counts."""
        if (iid, k) not in memo:
            msgs = by_inst[iid][k]
            n = count([m["content"] for m in msgs])
            acc, out = 40, []
            for j, m in enumerate(msgs):
                if j >= 2 and m["role"] == "assistant" and msgs[j - 1]["role"] == "user":
                    out.append((j, acc))
                acc += n[j] + 7        # role header and turn markers
            memo[(iid, k)] = out
        return memo[(iid, k)]

    out, free, used = [], insts * PER_INSTANCE, set()
    for i in range(a.n):
        want, turns = i % 4, MIN_TURNS + (i // 4) % TURN_SPAN
        found = None
        for iid in free:
            for k in range(min(6, len(by_inst[iid]))):
                if (iid, k) in used:
                    continue
                ls = cuts(iid, k)
                w = pick_window(ls, want, turns, a.max_prompt - 200, rng)
                if w is None:
                    continue
                msgs = by_inst[iid][k]
                cs = [c for c, _ in ls[w:w + turns]]
                ns = count([rendered(msgs[:c]) for c in cs])
                if ns[-1] <= a.max_prompt and ns[0] >= BUCKETS[0][0]:
                    found = {"id": f"session-{i}", "instance_id": iid, "messages": msgs[:cs[-1]],
                             "turns": [{"cut": c, "prompt_tokens": n} for c, n in zip(cs, ns)]}
                    used.add((iid, k))
                    break
            if found:
                break
        if not found:
            sys.exit(f"session {i}: no instance left with {turns} turns starting in {BUCKETS[want][2]}")
        out.append(found)
        free.remove(found["instance_id"])
    dst = Path(a.out)
    dst.mkdir(parents=True, exist_ok=True)
    p = dst / "sessions.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in out))
    lens = sorted(t["prompt_tokens"] for r in out for t in r["turns"])
    q = lambda f: lens[min(len(lens) - 1, int(f * len(lens)))]  # noqa: E731
    man = {"source": f"{SRC}@{SRC_REV}", "split": "crc32(repo) % 10 == 0, one session per trajectory, at most 2 per instance_id",
           "seed": 0, "max_prompt_tokens": a.max_prompt, "max_repeated_message_frac": MAX_REPEAT,
           "files": {p.name: {"sessions": len(out), "requests": len(lens),
                              "instances": len({r["instance_id"] for r in out}),
                              "repos": len({r["instance_id"].rsplit("-", 1)[0] for r in out}),
                              "requests_by_context_bucket": bucket_counts(out),
                              "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                              "prompt_tokens_min_p10_p50_p90_max": [lens[0], q(.1), q(.5), q(.9), lens[-1]]}}}
    (dst / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man["files"], indent=1))


if __name__ == "__main__":
    sys.exit(main())
