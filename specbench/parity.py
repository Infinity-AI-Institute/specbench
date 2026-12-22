"""Output parity for a multiturn-v2 campaign: greedy token ids of every boot against the no-speculation arm.

The reference is the first no-speculation boot. The floor is the second no-speculation boot against that reference:
same server flags, same prompts, one request at a time, no drafter. Whatever differs there is the engine's own variation.
An arm is compared with the reference in exactly the same way, prompt by prompt.

Greedy decoding picks the highest-scoring token, so a tiny numeric difference changes the output only where the two best
tokens are nearly tied. The reference boot therefore also records the log probability of its five best tokens at
every position. At the first token where an arm departs, `gap` is how much less likely the reference scored the arm's token
than its own: near 0 is a coin flip between two equally good tokens; a large gap means the arm produced a token the
target would not have picked, which rounding cannot explain. Tokens outside the five best count as large.

Verdicts (no tolerance anywhere):
  EXACT        every prompt matches the reference token for token
  AT FLOOR     not exact, but no more prompts differ than between the two no-speculation boots
  BELOW FLOOR  more prompts differ than between the two no-speculation boots

Qwen4 on this vLLM build is such an engine. Its sparse attention keeps 2,048 tokens per query. Below that length greedy
replies repeat exactly; above it they do not, even one request at a time with no drafter. The top-k kernels that choose
the tokens were compared with torch.topk: the choice was right every time, but its order, and which of several exactly
tied blocks is kept, change between calls, so later sums round differently.

On an engine whose greedy output changes from run to run, whole-reply matching says little: once two replies part they
stay apart, whatever the cause. So the last no-speculation boot also rates every boot's replies token by token
(replay.score): given the same text so far, how far is the token in the reply from the one the target ranks first?
A token more than NEAR_TIE below the best one is a miss. The no-speculation boots' own replies give the miss rate that
the engine produces by itself; an arm with a real verification fault would have more misses. `p` is the one-sided
probability of an excess at least this large if the arm were no different from no speculation.
"""
import json
import math
from pathlib import Path

NEAR_TIE = 0.5      # nats: the reference scored the other token at least 0.6 times as likely as its own


def load(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


def compare(ref, got, ref_lp=None):
    """Per-prompt records. ref_lp: the reference's log-probability pass, used only where its tokens agree with ref."""
    out = []
    for k, (r, g) in enumerate(zip(ref, got, strict=True)):
        if (r["session"], r["turn"]) != (g["session"], g["turn"]):
            raise ValueError("parity files are for different prompts")
        u, v = r["token_ids"], g["token_ids"]
        n = 0
        while n < min(len(u), len(v)) and u[n] == v[n]:
            n += 1
        rec = {"bucket": r["bucket"], "session": r["session"], "turn": r["turn"], "exact": u == v, "matched": n,
               "ref_len": len(u), "gap": None, "gap_known": False}
        if u != v and n < min(len(u), len(v)) and ref_lp and ref_lp[k]["token_ids"][:n + 1] == u[:n + 1] \
                and n < len(ref_lp[k].get("top") or []):
            top = dict(map(tuple, ref_lp[k]["top"][n]))
            rec["gap_known"] = True
            if u[n] in top and v[n] in top:
                rec["gap"] = round(top[u[n]] - top[v[n]], 4)
        out.append(rec)
    return out


def summary(recs):
    dif = [r for r in recs if not r["exact"]]
    known = [r for r in dif if r["gap_known"]]
    gaps = sorted(r["gap"] for r in known if r["gap"] is not None)
    return {"prompts": len(recs), "exact": len(recs) - len(dif), "differ": len(dif),
            "matched_prefix_frac": sum(r["matched"] / max(r["ref_len"], 1) for r in recs) / len(recs),
            "first_differs_at": sorted(r["matched"] for r in dif),
            "gap_known": len(known), "near_ties": sum(r["gap"] is not None and r["gap"] <= NEAR_TIE for r in known),
            "gap_median": gaps[len(gaps) // 2] if gaps else None, "gap_max": gaps[-1] if gaps else None,
            "outside_top5": sum(r["gap"] is None for r in known)}


def verdict(arm, floor):
    if arm["differ"] == 0:
        return "EXACT"
    if floor is None:
        return "NO FLOOR"
    return "AT FLOOR" if arm["differ"] <= floor["differ"] else "BELOW FLOOR"


def misses(scores):
    return sum(x["gap"] is None or x["gap"] > NEAR_TIE for x in scores)


def excess_p(k1, n1, k0, n0):
    """Fisher's exact test, one-sided: chance of k1 or more misses among n1 given k0 among n0 at a common rate."""
    def lc(n, k):
        return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    m = k1 + k0
    tot = lc(n1 + n0, m)
    return min(1.0, sum(math.exp(lc(n1, k) + lc(n0, m - k) - tot) for k in range(max(k1, m - n0), min(n1, m) + 1)))


def rate_scores(runs):
    """{(arm, repeat): {tokens, misses, rate, p}} from the scores.jsonl of the last no-speculation boot, or None."""
    have = [rd for arm, _, rd in sorted(runs, key=lambda r: r[1]) if arm == "none" and (Path(rd) / "scores.jsonl").exists()]
    if not have:
        return None
    by = {}
    for x in load(Path(have[-1]) / "scores.jsonl"):
        by.setdefault((x["arm"], x["repeat"]), []).append(x)
    base = [x for (arm, _), xs in by.items() if arm == "none" for x in xs]
    out = {}
    for k, xs in sorted(by.items()):
        out[k] = {"tokens": len(xs), "misses": misses(xs), "rate": misses(xs) / len(xs), "outside_top5": sum(x["gap"] is None for x in xs),
                  "top1": sum(x["gap"] == 0 for x in xs) / len(xs),
                  "p": None if k[0] == "none" else excess_p(misses(xs), len(xs), misses(base), len(base))}
    return out


def analyse(runs):
    """runs: [(arm, repeat, run_dir)]. {"floor", "batch", "arms": {(arm, repeat): summary with verdict}}."""
    none = sorted((rep, rd) for arm, rep, rd in runs if arm == "none")
    if not none:
        return None
    ref_dir = Path(none[0][1])
    ref, lp = load(ref_dir / "greedy-c1.jsonl"), load(ref_dir / "greedy-logprobs.jsonl")
    out = {"reference": ref_dir.name, "scores": rate_scores(runs), "floor": None, "arms": {}, "records": {},
           "logprob_pass_vs_reference": summary(compare(ref, lp))}
    for f in ref_dir.glob("greedy-c*.jsonl"):
        if f.name != "greedy-c1.jsonl":
            out["batch"] = {"file": f.name, **summary(compare(ref, load(f), lp))}
    if len(none) > 1:
        out["floor"] = summary(compare(ref, load(Path(none[1][1]) / "greedy-c1.jsonl"), lp))
        out["floor"]["run"] = Path(none[1][1]).name
    for arm, rep, rd in runs:
        if arm == "none":
            continue
        recs = compare(ref, load(Path(rd) / "greedy-c1.jsonl"), lp)
        s = summary(recs)
        out["arms"][(arm, rep)] = {**s, "verdict": verdict(s, out["floor"]), "run": Path(rd).name}
        out["records"][(arm, rep)] = recs
    return out
