# Guide for coding agents

Someone has asked you whether a speculative decoder is worth deploying. Your job is to answer that with a fair
measurement on their machine, using this repo. Read this file first, then [SPEC.md](SPEC.md) when you need a detail.

## 1. Find out what you have

Check these yourself before asking the person anything:

- GPU model, free memory, and whether anything else is running on it. Do not stop other people's processes. If the GPU
  is busy, say so and wait.
- The vLLM and torch versions, and whether that vLLM build supports both the target model and the drafter's method. If it
  does not, a newer release or nightly in a new virtual environment is usually the answer. Do not upgrade the
  environment they serve from.
- The drafter's `config.json` and model card: method, number of draft tokens, and any setting vLLM needs that the config
  leaves out.
- That the target and the drafter are public Hugging Face repos. The runner checks every file against a pinned public
  commit, so it cannot run a private or local-only drafter.

Ask only for what you cannot find: which drafter, which target model, and roughly how many requests they serve at once.
If they do not know the last one, run every load.

## 2. Choose the comparison

Always run three things on the same machine and the same vLLM build:

1. No speculation.
2. The drafter that ships with the model (usually native MTP), if it has one. Beating "off" is not enough if the built-in
   option is better.
3. Their drafter.

Start from the number of draft tokens the drafter's authors recommend. Tune it only after the first full comparison, and
tune the built-in drafter with the same effort.

## 3. Write the files

Run everything from the repo root with the Python of the vLLM environment, called `PY` below.

1. Copy `configs/local.example.json` to `configs/local.json` and set the environment folder, the Hugging Face cache, a
   data folder with room for the models, and a neutral host label.
2. If their setup matches `configs/targets/qwen4-35b-a3b-fp8-b300-mt-v2.json` exactly, use that file. Otherwise copy it
   and change:
   - `id`, the target `repo` and full 40-character `revision`;
   - the `vllm` and `torch` versions, exactly as installed;
   - `gpu_name_prefix` as `nvidia-smi` prints it, and a `tier` name of your own;
   - `max_model_len`, `max_num_seqs` and the user counts, if the GPU is smaller;
   - `server.extra_args`, `server.env` and `family_settings`, which hold Qwen4 settings that other models may not accept;
   - the open-loop `rate`, so that the slowest method can keep up, and `rate_basis`, which says how you chose it.
3. Put one method file per arm in `configs/methods/<id>/`. Name the baselines `none` and `mtp3`, because the report looks
   for those names. The definition's `arms` list must match and must start with `none`.
4. Install the sessions into `<data folder>/wl-<id>/`:

   ```bash
   mkdir -p <data folder>/wl-<id>
   gunzip -c workloads/qwen4-sessions.jsonl.gz > <data folder>/wl-<id>/sessions.jsonl
   ```

   For a model with a different tokenizer, build them again with
   `PY -m specbench.cli sessions <data folder>/wl-<id> --tokenizer <repo> --revision <commit>` and copy the new sha256 and
   counts into the definition.

## 4. Check it works before measuring

```bash
PY -m specbench.cli validate configs/targets/<id>.json configs/methods/<id>/*.json
PY -m specbench.cli run configs/targets/<id>.json configs/methods/<id>/<drafter>.json --dry-run
PY -m specbench.cli run configs/targets/<id>.json configs/methods/<id>/<drafter>.json --concurrency 1 --skip-open-loop
```

The last command is a short run marked partial. Read a few replies in its `traces/` folder and the `accept` value in the
output. Stop and fix the setup if:

- replies are garbled, or unrelated to the prompt;
- acceptance is close to 1, which usually means a wrong setting and not a weak drafter. For example, DFlash2 drafters for
  Qwen4 need `aux_hidden_state` set, and their published configs omit it;
- `server.log` shows that speculation was switched off.

## 5. Run it

```bash
PY -m specbench.cli campaign configs/targets/<id>.json --tag first --plan
nohup setsid PY -m specbench.cli campaign configs/targets/<id>.json --tag first > campaign.log 2>&1 < /dev/null &
```

`--plan` lists the runs without starting them. On one B300, each run of the published setup took 12 to 15 minutes, and
all ten took about 2 hours 30 minutes. Tell the person the estimate before you start.

A campaign runs each arm twice in mirrored order. Nothing else should use the GPU meanwhile. If it stops, the same
command continues where it left off. To stop it, send SIGTERM to the process id in `<data folder>/campaigns/first/PID`.
When it ends, `EXIT` appears in that folder, with `0` if every run is complete.

Then build the tables and charts, on any machine with matplotlib:

```bash
PY -m specbench.cli report-mt <data folder>/runs/<id> --campaign first --out report
```

## 6. Decide

- **Speed:** compare with the built-in drafter at the load they really serve. If the difference is under 4%, or smaller
  than the gap between two runs of the same method, call it a tie.
- **Memory:** look at cache hits and cache use at each load. A speedup that disappears as users are added is usually the
  cache running out. A larger GPU or shorter contexts would move that point.
- **Waiting time:** check the slowest 1% of first tokens, not only the median.
- **Long context:** look at acceptance in the longest bucket, because many drafters were trained on short prompts.
- **Output:** read the exact match and the token rating together. `BELOW FLOOR` with no excess of misses is a caution to
  report. `BELOW FLOOR` with a small `p` (under 0.01) suggests a real fault, so do not recommend deploying it.

## 7. Report

Lead with the answer: deploy it, keep the built-in drafter, or turn speculation off, and at which load. Then give:

- one table with speedup over no speculation and over the built-in drafter at each load;
- the change in cache hits and in time to first token;
- the output check result, including any `BELOW FLOOR`;
- the GPU, vLLM version, drafter revision and number of runs;
- anything that failed or was skipped.

Do not compare their numbers with the results in this repo unless the GPU, vLLM build and target file are identical.

## Rules

- Keep servers on `127.0.0.1`.
- Do not change prompts, sampling, seeds or server flags for one method only.
- Do not use lossy acceptance settings. The validator refuses the ones it knows about.
- Do not delete failed runs. Report them.
