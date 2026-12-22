# SpecBench protocol

This is protocol `multiturn-v2`. The target model, the vLLM build, the server flags, the sampling, the sessions and the
loads are fixed in one definition file. A submission changes only the drafter.

The published definition is
[`configs/targets/qwen4-35b-a3b-fp8-b300-mt-v2.json`](configs/targets/qwen4-35b-a3b-fp8-b300-mt-v2.json). If this
document and that file disagree, the file is right.

## Target, engine and hardware

| Item | Value |
|---|---|
| Model | Qwen/Qwen4-35B-A3B-FP8, pinned to a commit |
| Engine | vLLM 0.36.0rc1.dev433+g6ca168977, torch 2.14.0 |
| GPU | One NVIDIA B300, nothing else running on it |
| Server | 65,536 max length, 256 max sequences, 0.9 GPU memory, prefix caching on |
| Sampling | Temperature 1.0, top-p 0.95, top-k 20, at most 512 output tokens |

The runner refuses to start if the GPU name, the vLLM version, the torch version or any model file differs. It also
records GPU processes around every cell, and reruns a cell if another process appeared.

## Workload

The sessions are recorded coding-agent runs from
[nebius/SWE-agent-trajectories](https://huggingface.co/datasets/nebius/SWE-agent-trajectories), pinned to a commit.

- **Held out by repository:** only repositories where `crc32(repo) % 10 == 0`. If you train on this dataset, leave those
  out.
- **Size:** 1,024 sessions, 4,088 requests, 554 task instances, 110 repositories.
- **Session:** 2 to 6 consecutive agent turns from one recording. Each turn sends the recorded history again, one
  exchange longer. The model's reply is measured and then discarded.
- **Prompt length:** 1,928 to 31,604 tokens, median 9,035.
- **Skipped:** recordings where more than 20% of the agent's messages are exact repeats, because a stuck agent is easy to
  draft for.

| Prompt tokens | Requests |
|---|---|
| 1k to 4k | 709 |
| 4k to 8k | 1,053 |
| 8k to 16k | 1,187 |
| 16k to 32k | 1,139 |

The file's sha256 is in the definition, and the runner refuses any other file.

## One run

A run is one server start for one method. The prefix cache is cleared before each step.

1. **Warmup**, not timed.
2. **Fixed users** (closed loop), at 1, 64, 128 and 256 users. Each user takes a session, sends its turns in order with no
   pause, then takes the next. The cells use 24, 256, 512 and 768 sessions. The work is fixed, so a faster server finishes
   sooner.
3. **Fixed arrivals** (open loop): 1,000 requests at 8 per second with Poisson arrival times from a fixed seed. Requests
   are sent on time whether or not earlier ones have finished, so a faster server cannot create its own queue. Waiting
   time counts from the scheduled arrival.
4. **Output check**, described below.

The rate of 8 per second was chosen because the slowest method in the pilots completed 8.3 per second at 256 users.

A campaign runs every method twice in mirrored order (A B C D E, then E D C B A), so slow drift in the machine does not
favour one method. A failed run is discarded whole and repeated, and its folder is kept.

## What is reported

- **Throughput:** output tokens divided by the time for the whole cell, including the start and the tail. The mean of two
  runs, with both runs shown. Differences under 4% count as ties.
- **Speedup:** against no speculation and against native MTP, paired by repeat.
- **KV pool:** the size vLLM prints at startup. vLLM works it out for full-length requests, so with shorter prompts far
  fewer tokens fit. Read it together with the share of the cache in use, which is also recorded.
- **Time to first token:** median, 90th and 99th percentile, from the fixed-arrival cell.
- **Acceptance length:** tokens produced per verify step, by prompt length, from the counts vLLM returns with each
  request. The totals are checked against the server's own counters.

## Output check

Verification must be lossless: vLLM's `standard` or `block` rejection sampling. The validator refuses vLLM's known lossy
settings. Two checks then look for faults.

**Exact match.** 64 prompts, 16 per length bucket, are decoded greedily one at a time, and each run is compared with the
first run without speculation. The second run without speculation gives the floor. `AT FLOOR` means a method differs on
no more prompts than the floor does. `BELOW FLOOR` means it differs on more.

For Qwen4 on this build the floor itself is very low: the two runs without speculation agree on 6 of 64 prompts. Replies
repeat exactly up to about 2,048 prompt tokens and stop repeating beyond that. The likely cause is the model's sparse
attention: its top-k step chose the right entries in our tests, but their order and the choice between exact ties
changed between calls.

**Token rating.** Because exact match says little here, the last run without speculation also rates every run's greedy
replies, on up to 16 tokens per reply. A miss is a token rated more than 0.5 nats below the server's own first choice.
`p` is the chance of seeing at least that many misses if the method were no different from no speculation (one-sided
Fisher's exact test).

| Method | Exact match, run 1 / 2 | Misses, run 1 / 2 | p, run 1 / 2 |
|---|---|---|---|
| No speculation | reference / 6 of 64 | 3.3% / 2.7% | - |
| Native MTP | 7 / 9, at floor | 2.2% / 2.0% | 0.92 / 0.97 |
| DFlash2, RadixArk | 4 / 3, below floor | 2.7% / 2.6% | 0.71 / 0.77 |
| DFlash2, incoai | 3 / 2, below floor | 2.3% / 2.3% | 0.89 / 0.89 |
| DFlash2, RedHatAI | 2 (below) / 8 (at floor) | 3.0% / 2.8% | 0.54 / 0.66 |

No method has more misses than no speculation. With about 1,024 tokens rated per run, this would catch a large fault and
could miss a small one. It also tests greedy decoding, not the sampled replies in the timed cells.

## Submission format

One JSON file in `configs/methods/<definition id>/`:

```json
{
 "name": "dflash2_example",
 "family": "dflash2",
 "description": "What it is and how it was trained.",
 "speculative_config": {"method": "dflash", "num_speculative_tokens": 7},
 "drafter": {
  "repo": "org/drafter",
  "revision": "<full 40-character commit>",
  "allow_patterns": ["*.json", "*.safetensors"]
 },
 "code": null,
 "training": null
}
```

Settings that a whole family needs in order to load, such as the hidden-state source for DFlash2, live in the
definition's `family_settings` and apply to every drafter of that family.

## Rules and how they are checked

| Rule | Check |
|---|---|
| Same server for every method | The runner builds the command from the definition |
| Only drafter settings change | Unknown settings are refused |
| Lossless verification | Known lossy settings are refused, then the output check |
| Same sampling and prompts | Set by the definition; the session file is hashed |
| Pinned weights | Full commit, and every file hashed |
| No pickle files | Only safetensors, JSON and text files load |
| Comparable runs | A campaign refuses to continue if the code or a definition changed |

Not checked: whether a drafter was trained on the held-out sessions, and whether a drafter learns from the requests it
serves. Say so in the pull request if either could apply.

Methods that change the target or relax verification are out of scope for now.

## Run folder

`results/<name>/runs/<method>-r<repeat>-<UTC time>/` holds the definition, the submission, `rows.jsonl` (one row per
cell), `traces/` (every timed request with its text), the greedy replies, and a manifest with versions, hashes and server
flags. `SHA256SUMS` covers every file. Server logs are listed there but not published, because they contain local paths.
