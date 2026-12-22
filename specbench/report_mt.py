"""Tables and charts for a multiturn-v2 campaign.

  specbench report-mt RUNS_DIR --out DIR [--campaign TAG] [--include-partial]

Reads the run directories (manifest.json, rows.jsonl, traces, greedy files) and writes DIR/summary.json, DIR/tables.md,
DIR/samples.md (five decoded replies) and dark-theme PNGs: throughput against both baselines, output tokens per second, KV pool, open-loop TTFT and acceptance
by context. Speedups are ratios within a mirrored repeat (an arm's boot r over the baseline's boot r), then averaged; charts
show each repeat as a dot. --include-partial also reads short development boots and stamps every output PILOT.
"""
import argparse
import json
import sys
from pathlib import Path

from . import parity
from .sessions import BUCKETS

LABEL = {"none": "No speculation", "mtp3": "Native MTP (3 draft tokens)", "dflash2_radixark": "DFlash2, RadixArk",
         "dflash2_incoai": "DFlash2, incoai", "dflash2_redhatai": "DFlash2, RedHatAI"}


def label(arm):
    return LABEL.get(arm, arm)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def load(root, campaign=None, partial=False):
    """The newest usable run for each (arm, repeat)."""
    out = {}
    for mf in sorted(Path(root).glob("*/manifest.json"), key=lambda p: json.loads(p.read_text())["started"]):
        m = json.loads(mf.read_text())
        if m.get("specbench") != "multiturn-v2" or m["status"] != "ok" or (m["partial"] and not partial):
            continue
        if campaign and m["campaign"] != campaign:
            continue
        rows = {(r["kind"], r["conc"]): r for r in map(json.loads, (mf.parent / "rows.jsonl").read_text().splitlines())}
        out[(m["submission"]["name"], m["repeat"])] = {"dir": mf.parent, "man": m, "rows": rows}
    return out


def ratios(runs, arm, base, cell, key="out_tok_s"):
    """[arm / base] for every repeat in which both ran the cell."""
    out = []
    for (a, rep), r in sorted(runs.items()):
        b = runs.get((base, rep))
        if a == arm and b and cell in r["rows"] and cell in b["rows"]:
            out.append(r["rows"][cell][key] / b["rows"][cell][key])
    return out


def build(runs, arms, concs):
    s = {"arms": {}}
    for arm in arms:
        rs = [r for (a, _), r in sorted(runs.items()) if a == arm]
        x = {"boots": len(rs), "kv_pool_tokens": mean([r["man"]["kv_pool_tokens"] for r in rs]),
             "boot_wall_min": [round(r["man"]["wall_s"] / 60, 1) for r in rs], "closed": {}, "open": None}
        for c in concs:
            cell = ("closed", c)
            cs = [r["rows"][cell] for r in rs if cell in r["rows"]]
            if not cs:
                continue
            x["closed"][c] = {
                "tok_s": mean([r["out_tok_s"] for r in cs]), "tok_s_boots": [r["out_tok_s"] for r in cs],
                "steady_tok_s": mean([r["steady_tok_s"] for r in cs]),
                "vs_none": ratios(runs, arm, "none", cell), "vs_mtp": ratios(runs, arm, "mtp3", cell),
                "accept_len": mean([r["accept_len"] for r in cs]), "hit_rate": mean([r["prefix_hit_rate"] for r in cs]),
                "preemptions": sum(r["preemptions"] for r in cs), "drafter_share": mean([r.get("drafter_share") for r in cs]),
                "out_tokens": mean([r["out_tokens"] for r in cs]), "tail_s": mean([r["tail_s"] for r in cs]),
                "wall_s": mean([r["wall_s"] for r in cs]), "kv_usage_max": max(r["kv_usage_max"] for r in cs)}
        os_ = [r["rows"][("open", 0)] for r in rs if ("open", 0) in r["rows"]]
        if os_:
            x["open"] = {**{f"p{q}": mean([r[f"ttft_ms_p{q}"] for r in os_]) for q in (50, 90, 99)}, "rate": os_[0]["rate"],
                         "boots": [[r[f"ttft_ms_p{q}"] for q in (50, 90, 99)] for r in os_]}
        acc = {b[2]: [0, 0.0] for b in BUCKETS}
        for r in rs:
            for row in r["rows"].values():
                for b, v in row["by_context"].items():
                    if v["accept_len"]:
                        acc[b][0] += v["spec_steps"]
                        acc[b][1] += (v["accept_len"] - 1) * v["spec_steps"]
        x["accept_by_context"] = {b: (1 + a / n if n else None) for b, (n, a) in acc.items()}
        s["arms"][arm] = x
    return s


def f(x, nd=2, suf=""):
    return "-" if x is None else f"{x:,.{nd}f}{suf}"


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(map(str, r)) + " |" for r in rows]) + "\n"


def tables(s, concs, par, stamp):
    A = s["arms"]
    out = [f"# {stamp}Multi-turn results\n"]
    out.append("Output tokens per second over the whole cell, mean of boots.\n\n" + table(
        ["arm"] + [f"{c} users" for c in concs],
        [[label(a)] + [f(x["closed"].get(c, {}).get("tok_s"), 0) for c in concs] for a, x in A.items()]))
    for k, name in (("vs_none", "no speculation"), ("vs_mtp", "native MTP")):
        out.append(f"Throughput against {name}, paired by repeat.\n\n" + table(
            ["arm"] + [f"{c} users" for c in concs],
            [[label(a)] + [f(mean(x["closed"].get(c, {}).get(k, [])), 2, "x") for c in concs] for a, x in A.items()]))
    kv0 = A.get("none", {}).get("kv_pool_tokens")
    out.append("KV pool and open-loop time to first token.\n\n" + table(
        ["arm", "KV pool (tokens)", "change", "TTFT p50 ms", "p90", "p99"],
        [[label(a), f(x["kv_pool_tokens"], 0), f(100 * (x["kv_pool_tokens"] / kv0 - 1), 0, "%") if kv0 else "-"]
         + [f((x["open"] or {}).get(q), 0) for q in ("p50", "p90", "p99")] for a, x in A.items()]))
    out.append("Acceptance length (tokens per verify step) by prompt length.\n\n" + table(
        ["arm"] + [b[2] for b in BUCKETS],
        [[label(a)] + [f(v) for v in x["accept_by_context"].values()] for a, x in A.items() if a != "none"]))
    out.append("Cell health, mean of boots.\n\n" + table(
        ["arm", "users", "steady tok/s", "wall s", "tail s", "hit rate", "preemptions", "drafter share"],
        [[label(a), c, f(v["steady_tok_s"], 0), f(v["wall_s"], 0), f(v["tail_s"], 1), f(v["hit_rate"]),
          f(v["preemptions"], 0), f(v["drafter_share"])] for a, x in A.items() for c, v in x["closed"].items()]))
    if par:
        fl = par["floor"]
        rows = []
        if fl:
            rows.append(["second no-speculation boot (the floor)", f"{fl['exact']}/{fl['prompts']}", f"{fl['near_ties']}/{fl['gap_known']}",
                         f(fl["gap_max"]), "-"])
        if par.get("batch"):
            b = par["batch"]
            rows.append(["no speculation, 8 at a time", f"{b['exact']}/{b['prompts']}", f"{b['near_ties']}/{b['gap_known']}",
                         f(b["gap_max"]), "-"])
        rows += [[f"{label(a)}, boot {rep}", f"{v['exact']}/{v['prompts']}", f"{v['near_ties']}/{v['gap_known']}",
                  f(v["gap_max"]) + (f", {v['outside_top5']} outside top 5" if v["outside_top5"] else ""), v["verdict"]]
                 for (a, rep), v in sorted(par["arms"].items())]
        out.append("Greedy output parity against the first no-speculation boot. Near ties: differing prompts whose first "
                   f"different token the reference scored within {parity.NEAR_TIE} nats of its own choice.\n\n"
                   + table(["compared run", "identical", "near ties", "largest gap", "verdict"], rows))
        if par["scores"]:
            out.append("Every boot's greedy replies rated token by token by the closing no-speculation boot. A miss is a token it "
                       f"scored more than {parity.NEAR_TIE} nats below its own first choice; p is the chance of an excess this large "
                       "if the arm were no different from no speculation.\n\n" + table(
                           ["boot", "tokens rated", "first choice", "misses", "miss rate", "p"],
                           [[f"{label(a)}, boot {rep}", v["tokens"], f(100 * v["top1"], 1, "%"), v["misses"],
                             f(100 * v["rate"], 1, "%"), f(v["p"], 3)] for (a, rep), v in par["scores"].items()]))
    return "\n".join(out)


def charts(s, concs, out, stamp, note):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from . import theme as im
    im.apply()
    plt.rcParams["axes.axisbelow"] = True
    A = s["arms"]
    col = dict(zip(LABEL, (im.MUTED, im.CREAM, im.GOLD_DK, im.GOLD, im.GOLD_HI)))
    hatch = {"dflash2_radixark": "", "dflash2_incoai": "", "dflash2_redhatai": "//"}

    def bars(ax, arms, get, xs, fmt):
        w = 0.8 / max(len(arms), 1)
        for i, a in enumerate(arms):
            for j, x in enumerate(xs):
                vals = [v for v in get(a, x) if v is not None]
                if not vals:
                    continue
                px, m = j + (i - (len(arms) - 1) / 2) * w, sum(vals) / len(vals)
                ax.bar(px, m, w * 0.9, color=col.get(a, im.GOLD), hatch=hatch.get(a, ""), edgecolor=im.BG, lw=0.6,
                       label=label(a) if label(a) not in ax.get_legend_handles_labels()[1] else None, zorder=2)
                if len(vals) > 1:
                    ax.scatter([px] * len(vals), vals, s=9, color=im.BG, edgecolor=im.CREAM, lw=0.7, zorder=3)
                ax.annotate(fmt(m), (px, max(vals)), xytext=(0, 3), textcoords="offset points", ha="center",
                            fontsize=7.5, color=im.CREAM)
        ax.set_xticks(range(len(xs)) if any(map(str, xs)) else [], xs if any(map(str, xs)) else [])
        ax.margins(y=0.1)
        ax.grid(axis="x", visible=False)

    def finish(fig, ax, name, title, sub):
        fig.suptitle(stamp + title, x=0.01, y=1.06, ha="left", fontsize=13, fontweight="semibold", color=im.GOLD_HI)
        fig.text(0.01, 0.985, sub, ha="left", va="top", fontsize=9, color=im.MUTED)
        h, lab = ax.get_legend_handles_labels()
        fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3, frameon=False)
        im.save(fig, out / name)
        plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained", gridspec_kw={"width_ratios": [4, 3]})
    fig.get_layout_engine().set(rect=(0, 0.05, 1, 0.87))
    for ax, base, key in ((axs[0], "none", "vs_none"), (axs[1], "mtp3", "vs_mtp")):
        arms = [a for a in A if a not in ("none", base)]
        bars(ax, arms, lambda a, c, key=key: A[a]["closed"].get(c, {}).get(key, []), concs, lambda v: f"{v:.2f}x")
        ax.axhline(1, color=im.CREAM, lw=1, ls="--", zorder=4)
        ax.set_title(f"against {'no speculation' if base == 'none' else 'native MTP'}", loc="left", fontsize=11)
        ax.set_xlabel("concurrent users")
    axs[0].set_ylabel("output throughput ratio")
    finish(fig, axs[0], "throughput.png", "Throughput against both baselines", note + " Dashed line: equal to the baseline.")

    fig, ax = plt.subplots(figsize=(10, 4.4), layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0.05, 1, 0.87))
    bars(ax, list(A), lambda a, c: A[a]["closed"].get(c, {}).get("tok_s_boots", []), concs, lambda v: f"{v:,.0f}")
    ax.set_xlabel("concurrent users")
    ax.set_ylabel("output tokens per second")
    finish(fig, ax, "tokens-per-second.png", "Output tokens per second", note)

    kv = [a for a in A if A[a]["kv_pool_tokens"]]
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(kv) + 1.5), layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.86))
    k0 = A.get("none", {}).get("kv_pool_tokens")
    for i, a in enumerate(kv):
        v = A[a]["kv_pool_tokens"] / 1e6
        ax.barh(i, v, 0.62, color=col.get(a, im.GOLD))
        ax.annotate(f"{v:.2f}M" + (f"  ({100 * (v * 1e6 / k0 - 1):+.0f}%)" if k0 and a != "none" else ""), (v, i), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=9, color=im.CREAM)
    ax.set_yticks(range(len(kv)), [label(a) for a in kv])
    ax.invert_yaxis()
    ax.margins(x=0.16)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("KV cache pool, million tokens")
    fig.suptitle(stamp + "Room left for conversations", x=0.01, y=1.0, ha="left", fontsize=13, fontweight="semibold", color=im.GOLD_HI)
    im.save(fig, out / "kv-pool.png")
    plt.close(fig)

    if any(A[a]["open"] for a in A):
        rate = next(A[a]["open"]["rate"] for a in A if A[a]["open"])
        fig, axs = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
        fig.get_layout_engine().set(rect=(0, 0.06, 1, 0.86))
        for q, ax in enumerate(axs):
            bars(ax, [a for a in A if A[a]["open"]], lambda a, _, q=q: [b[q] for b in A[a]["open"]["boots"]], [""],
                 lambda v: f"{v:,.0f}")
            ax.set_title(("median", "90th percentile", "99th percentile")[q], loc="left", fontsize=11)
        axs[0].set_ylabel("time to first token, ms (lower is better)")
        finish(fig, axs[0], "ttft.png", "Time to first token with open-loop arrivals", note + f" {rate:g} requests per second, Poisson.")

    spec = [a for a in A if any(A[a]["accept_by_context"].values())]
    if spec:
        fig, ax = plt.subplots(figsize=(9, 4.2), layout="constrained")
        fig.get_layout_engine().set(rect=(0, 0.06, 1, 0.86))
        bars(ax, spec, lambda a, b: [A[a]["accept_by_context"][b]], [b[2] for b in BUCKETS], lambda v: f"{v:.2f}")
        ax.set_xlabel("prompt length, tokens")
        ax.set_ylabel("tokens per verify step")
        finish(fig, ax, "acceptance-by-context.png", "Acceptance length by context", note)


def samples(runs, stamp):
    """Five decoded replies from the first no-speculation boot's largest closed-loop cell, evenly spaced."""
    r = runs.get(("none", 0)) or next(iter(runs.values()))
    c = max(k[1] for k in r["rows"] if k[0] == "closed")
    tr = parity.load(r["dir"] / r["rows"][("closed", c)]["trace"])
    tr.sort(key=lambda x: x["prompt_tokens"])
    out = [f"# {stamp}Five decoded replies ({label(r['man']['submission']['name'])}, {c} users)\n"]
    for i in range(5):
        x = tr[int((i + 0.5) * len(tr) / 5)]
        out.append(f"## {x['session']}, turn {x['turn'] + 1}: {x['prompt_tokens']:,} prompt tokens, {x['tokens']} output tokens, "
                   f"finish: {x['finish']}\n\n~~~~text\n{x['text']}\n~~~~\n")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="specbench report-mt")
    ap.add_argument("runs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--campaign", default=None)
    ap.add_argument("--include-partial", action="store_true")
    a = ap.parse_args(argv)
    runs = load(a.runs, a.campaign, a.include_partial)
    if not runs:
        sys.exit("no complete runs found")
    stamp = "PILOT: " if a.include_partial else ""
    defs = {r["man"]["definition"]["sha256"] for r in runs.values()}
    if len(defs) > 1 and not a.include_partial:
        sys.exit(f"REFUSED: runs come from {len(defs)} different definitions")
    d = json.loads((next(iter(runs.values()))["dir"] / "definition.json").read_text())
    arms = [x for x in d["arms"] if any(k[0] == x for k in runs)]
    s = build(runs, arms, d["concurrency"])
    par = parity.analyse([(arm, rep, r["dir"]) for (arm, rep), r in runs.items()])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    js = {**s, "definition": d["id"], "pilot": a.include_partial,
          "runs": {f"{k[0]}/r{k[1]}": {"run": r["dir"].name, "campaign": r["man"]["campaign"]} for k, r in runs.items()},
          "parity": par and {**{k: v for k, v in par.items() if k != "records"},
                             "scores": par["scores"] and {f"{k[0]}/r{k[1]}": v for k, v in par["scores"].items()},
                             "arms": {f"{k[0]}/r{k[1]}": v for k, v in par["arms"].items()}}}
    (out / "summary.json").write_text(json.dumps(js, indent=1))
    t = tables(s, d["concurrency"], par, stamp)
    (out / "tables.md").write_text(t)
    (out / "samples.md").write_text(samples(runs, stamp))
    n = {x["boots"] for x in s["arms"].values()}
    boots = " or ".join(map(str, sorted(n))) + (" boot" if n == {1} else " boots")
    note = (f"{d['target']['repo'].split('/')[1]}, one {d['hardware']['gpu_name_prefix'].split()[-1]}, multi-turn coding sessions, "
            f"prefix caching on, {boots} per arm.")
    charts(s, d["concurrency"], out, stamp, note)
    print(t)


if __name__ == "__main__":
    sys.exit(main())
