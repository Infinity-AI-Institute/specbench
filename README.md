# SpecBench

**Will your speculative decoder still be faster in production?**

Most headline speedups are measured with one user and short prompts. SpecBench measures a drafter the way it will be
served: multi-turn coding-agent sessions, about 2k to 32k tokens of context, up to 256 users at once, prefix caching
on. It compares each drafter with no speculation and with the drafter the model already ships with.

Background: [Why every 6x speculative decoding demo breaks in production](https://infinity.inc/research/specbench).

## Which drafter should I use?

For Qwen4-35B-A3B-FP8 on one NVIDIA B300: **the model's own MTP head up to 128 users, and no speculation at 256.**

![Speedup over no speculation at 1, 64, 128 and 256 users, for native MTP and the average of three DFlash2 drafters](results/qwen4-35b-a3b-b300/speedup.png)

Output tokens per second, and speedup over no speculation:

| Method | 1 user | 64 | 128 | 256 |
|---|---|---|---|---|
| No speculation | 350 | 3,519 | 4,344 | **4,103** |
| Native MTP, 3 draft tokens | **532** (1.52x) | **4,267** (1.21x) | **4,924** (1.13x) | 2,618 (0.64x) |
| [RedHatAI DFlash2](https://huggingface.co/RedHatAI/Qwen4-35B-A3B-speculator.dflash2) | 512 (1.46x) | 3,796 (1.08x) | 2,955 (0.68x) | 2,130 (0.52x) |
| [incoai DFlash2](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) | 506 (1.44x) | 3,821 (1.09x) | 2,991 (0.69x) | 2,187 (0.53x) |
| [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | 505 (1.44x) | 3,753 (1.07x) | 2,921 (0.67x) | 2,117 (0.52x) |

Each number is the mean of two server starts. Treat differences under 4% as ties, which includes every difference
between the three DFlash2 drafters.

**Why it flips.** DFlash2 accepts more tokens per step than MTP, but it also uses more of the memory that holds
conversations. Once that memory runs short, the server throws away cached prompts and has to read them again.

| Method | Cache used, 64 users | Prompt cache hits, 128 users | Prompt cache hits, 256 users | Median wait for first token, 256 users |
|---|---|---|---|---|
| No speculation | 15% | 71% | 61% | 0.2 s |
| Native MTP | 27% | 71% | 23% | 9.7 s |
| DFlash2 (all three) | 40 to 41% | 44 to 46% | 10% | 15 to 16 s |

Under a steady 8 requests per second, which every method can keep up with, median time to first token is 48 ms without
speculation and 57 to 61 ms with it. All tables are in [results/qwen4-35b-a3b-b300](results/qwen4-35b-a3b-b300/).

## Known limits

- **One setup.** One GPU type, one model and one vLLM nightly build. A different memory size or context length moves the
  point where speculation starts to lose.
- **Shared settings.** Every method uses the same verification and drafting settings, not the ones each author
  recommends. RadixArk and incoai recommend block verification in SGLang, and RedHatAI recommends probabilistic
  drafting. Those could score higher.
- **Untuned draft lengths.** MTP uses 3 draft tokens and DFlash2 uses 7. Other lengths have not been tried here.
- **Replayed sessions.** Each turn sends recorded history from another model's agent runs, not the served model's own
  earlier replies. There is no thinking time between turns.
- **Output check.** This model on this vLLM build does not repeat its own greedy replies, even without speculation, so an
  exact match cannot be used as proof. Five of the six DFlash2 runs matched the reference on fewer prompts than a second
  run without speculation did. A second check, which scores the replies token by token, found no excess of unlikely
  tokens for any method. That is evidence against a verification fault, not proof. See
  [SPEC.md](SPEC.md#output-check).
- **Who made this.** Infinity trains drafters too. None of ours are in this table.

## Test your own drafter

The fastest way is to hand this repo to a coding agent on the GPU machine:

> Read AGENTS.md in this repo. Benchmark my drafter `<Hugging Face repo>` for `<target model>` against no speculation
> and the model's own MTP head on this machine. Show me the plan and the time it will take before you start the full
> run, then tell me whether I should deploy it and at what load.

[AGENTS.md](AGENTS.md) has the commands and explains how to pick settings, what to check first, and how to report the
answer. To run it by hand, follow the same steps.

You can use any NVIDIA GPU that fits the model and any vLLM build that supports your drafter, as long as you name both in
your own target file. Your results are then valid against your own baselines on that machine, and not comparable with
the table above.

## Rules

A submission changes only the drafter: its method, its number of draft tokens and its weights. Verification must be
lossless. To submit a result, open a pull request with one method file and its run folders.
[SPEC.md](SPEC.md) has the full protocol and how each rule is checked.

## Other results

Earlier single-turn results for Qwen3.8-27B and the Qwen3.5 family (0.8B to 27B) are in
[results/single-turn](results/single-turn/README.md). They use shorter prompts, no prefix caching and an older vLLM
build, so do not compare them with the table above.

## Cite

```bibtex
@misc{specbench2026,
  title  = {SpecBench: speculative decoding measured on multi-turn agent traffic},
  author = {{Infinity}},
  year   = {2026},
  url    = {https://infinity.inc/research/specbench}
}
```

## License

Code and results are under [Apache 2.0](LICENSE). The sessions in `workloads/`, and the prompts and history quoted from
them in the results, come from
[nebius/SWE-agent-trajectories](https://huggingface.co/datasets/nebius/SWE-agent-trajectories) and stay under
[CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). We selected sessions from it and cut them into turns.
