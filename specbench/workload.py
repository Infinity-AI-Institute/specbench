"""Build the single-turn agentic-coding workload for one target (run on the GPU box, where the HF cache is).

  specbench workload OUT_DIR --target Qwen/Qwen3.5-0.8B --revision <full sha> [--n 1024] [--max-prompt 6000]

OUT_DIR is normally <data_dir>/wl-<target id> (configs/local.json), where `specbench run` looks for it.

Source: nebius/SWE-agent-trajectories at a pinned commit (CC-BY-4.0; SWE-agent tool-call trajectories on real GitHub
issues). Held-out repos only: crc32(repo) % 10 == 0.
One prompt per trajectory and at most one per SWE instance, so no prompt repeats inside a timed cell: each
trajectory is cut just before a random assistant turn (the target writes the agent's next tool call), with the
rendered prompt at most --max-prompt target tokens. Shards are read in order until --n prompts are collected.

Writes OUT_DIR/agentic.jsonl ({"kind", "id", "instance_id", "cut", "messages"}) and OUT_DIR/manifest.json (source
commit, split rule, sha256 of the file, prompt length quantiles). The definition pins that sha256.
"""
import argparse
import hashlib
import json
import random
import sys
import zlib
from pathlib import Path

SRC, SRC_REV = "nebius/SWE-agent-trajectories", "68195a1450865274106246d0d0296a1d6807b88e"
ROLE = {"ai": "assistant", "assistant": "assistant", "gpt": "assistant", "system": "system"}   # as mkworkloads.py


def main(argv=None):
    ap = argparse.ArgumentParser(prog="specbench workload")
    ap.add_argument("out")
    ap.add_argument("--target", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--max-prompt", type=int, default=6000)
    a = ap.parse_args(argv)
    import pandas as pd
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.target, revision=a.revision)

    def nt(msgs):
        return len(tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True),
                       add_special_tokens=False)["input_ids"])

    rng = random.Random(0)
    out, seen, shards = [], set(), []
    for i in range(12):
        if len(out) >= a.n:
            break
        f = f"data/train-{i:05d}-of-00012.parquet"
        shards.append(f)
        df = pd.read_parquet(hf_hub_download(SRC, f, repo_type="dataset", revision=SRC_REV),
                             columns=["instance_id", "trajectory"])
        for iid, traj in zip(df["instance_id"], df["trajectory"]):
            if zlib.crc32(iid.rsplit("-", 1)[0].encode()) % 10 != 0 or iid in seen:
                continue
            msgs = [{"role": ROLE.get(m["role"], "user"), "content": m["text"]} for m in traj if m["text"]]
            if msgs and msgs[0]["role"] != "system" and len(traj) and traj[0].get("system_prompt"):
                msgs = [{"role": "system", "content": traj[0]["system_prompt"]}] + msgs
            cuts = [j for j in range(2, len(msgs)) if msgs[j]["role"] == "assistant" and msgs[j - 1]["role"] == "user"]
            rng.shuffle(cuts)
            for j in cuts[:3]:
                n = nt(msgs[:j])
                if n <= a.max_prompt:
                    out.append({"instance_id": iid, "cut": j, "prompt_tokens": n, "messages": msgs[:j]})
                    seen.add(iid)
                    break
            if len(out) >= a.n:
                break
        print(f"{f}: {len(out)} prompts", flush=True)
    rng.shuffle(out)
    dst = Path(a.out)
    dst.mkdir(parents=True, exist_ok=True)
    p = dst / "agentic.jsonl"
    p.write_text("".join(json.dumps({"kind": "agentic", "id": f"agentic-{i}", "instance_id": r["instance_id"],
                                     "cut": r["cut"], "messages": r["messages"]}) + "\n" for i, r in enumerate(out)))
    lens = sorted(r["prompt_tokens"] for r in out)
    q = lambda f: lens[min(len(lens) - 1, int(f * len(lens)))]  # noqa: E731
    man = {"target": f"{a.target}@{a.revision}", "source": f"{SRC}@{SRC_REV}", "shards": shards,
           "split": "crc32(repo) % 10 == 0, one prompt per instance_id, cut before a random assistant turn",
           "max_prompt_tokens": a.max_prompt, "seed": 0,
           "files": {p.name: {"n": len(out), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                              "prompt_tokens_p10_p50_p90_max": [q(.1), q(.5), q(.9), lens[-1]]}}}
    (dst / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man["files"]))


if __name__ == "__main__":
    sys.exit(main())
