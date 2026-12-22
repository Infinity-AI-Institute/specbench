"""Runner for protocol multiturn-v2: one server boot and one audited run directory for one arm (called by run.py).

Every arm gets the same server flags, verification settings, sessions, turns, seeds and sampling, all from the
definition; the submission adds only its drafter and its number of draft tokens. Settings a drafter family cannot run without
(family_settings) are part of the definition too, and apply to every arm of that family.

Order inside a boot: warmup (untimed), closed-loop cells by rising concurrency, the open-loop cell, greedy parity
decodes. The prefix cache is reset before each. The step-timing plugin is found through a small package folder the
runner writes into the run directory and puts on PYTHONPATH, so the engine's environment is never modified.

Files per run, in <data>/runs/<target id>/<arm>-r<repeat>-<UTC stamp>/: definition.json, submission.json, rows.jsonl (one
row per cell), traces/ (every timed request with its text), greedy-*.jsonl (token ids), steptime.json, server.log,
manifest.json and SHA256SUMS.
"""
import asyncio
import fnmatch
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import bench, replay, rules, sessions, weights
from .run import HERE, PORT, ROOT, URL, get, gpu_facts, port_free, sha256, snapshot, sh, st_params

RUNNER_FILES = ("run.py", "run_mt.py", "replay.py", "sessions.py", "weights.py", "rules.py", "bench.py", "steptime.py")
MARK = "SPECBENCH_RUN_DIR"           # in the server's environment, so a later process can tell whose server it is


def runner_hashes():
    return {f: sha256(HERE / f) for f in RUNNER_FILES}


def server_args(d, s, target_dir, drafter_dir, port=PORT):
    """The `vllm` argument list for an arm, and its effective speculative_config."""
    sv = d["server"]
    args = ["serve", str(target_dir), "--served-model-name", "target", "--host", "127.0.0.1", "--port", str(port),
            "--max-model-len", str(sv["max_model_len"]), "--max-num-seqs", str(sv["max_num_seqs"]),
            "--gpu-memory-utilization", str(sv["gpu_memory_utilization"]), "--enable-prefix-caching",
            "--tensor-parallel-size", str(sv.get("tensor_parallel_size", 1))]
    if sv.get("language_model_only"):
        args.append("--language-model-only")
    args += [str(x) for x in sv.get("extra_args", [])]
    if s["family"] == "none":
        return args, None
    args += [str(x) for x in sv.get("speculative_extra_args", [])]     # flags vLLM only accepts with speculation on
    fam = d["family_settings"].get(s["family"], {})
    sc = {**s["speculative_config"], **d["verification"], **fam.get("speculative_config", {})}
    if drafter_dir:
        sc["model"] = str(drafter_dir)
    if fam.get("hf_overrides"):
        args += ["--hf-overrides", json.dumps(fam["hf_overrides"])]
    return args + ["--speculative-config", json.dumps(sc)], sc


def resolve(a, repo, rev, patterns):
    """(folder, files with sha256) for a pinned revision: a local folder named in local.json, or the Hub cache. Both
    are checked file by file against the revision."""
    p = a.loc.get("models", {}).get(f"{repo}@{rev}")
    p = Path(os.path.expanduser(p)) if p else snapshot(repo, rev, patterns)
    return p, weights.verify(p, repo, rev, Path(a.data) / "receipts")


def plugin_dir(run):
    """A package folder holding only the entry point of the step-timing plugin."""
    p = run / "plugin" / "specbench_steptime-2.dist-info"
    p.mkdir(parents=True)
    (p / "METADATA").write_text("Metadata-Version: 2.1\nName: specbench-steptime\nVersion: 2\n")
    (p / "entry_points.txt").write_text("[vllm.general_plugins]\nspecbench_steptime = specbench.steptime:register\n")
    return p.parent


def gpu_memory_mib():
    sel = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    out = sh(f"nvidia-smi {'-i ' + sel if sel else ''} --query-gpu=memory.used --format=csv,noheader,nounits")
    return max((int(x) for x in out.split()), default=0)


def stop(proc):
    """TERM, then KILL, the server's process group, and wait until its memory is off the GPU."""
    for sig, wait in ((signal.SIGTERM, 40), (signal.SIGKILL, 20)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        try:
            proc.wait(timeout=wait)
        except subprocess.TimeoutExpired:
            continue
    for _ in range(60):
        if not gpu_facts()["compute_pids"] and gpu_memory_mib() < 1024:
            return True
        time.sleep(1)
    return False


class GpuWatch:
    """Records the GPU's compute processes before, every 5 s during, and after a phase. A process is ours if it belongs to the
    server's session (the server is started as a session leader)."""

    def __init__(self, session):
        self.session, self.foreign, self.checks = session, {}, 0

    def is_ours(self, pid):
        try:
            return os.getsid(int(pid)) == self.session
        except ProcessLookupError:          # it exited between the two looks; not on the GPU any more
            return True

    def look(self):
        pids = gpu_facts()["compute_pids"]
        self.checks += 1
        for p in pids:
            if not self.is_ours(p):
                self.foreign[p] = sh(f"ps -o comm= -p {int(p)}")
        return pids

    def _loop(self):
        while not self.end.wait(5):
            self.look()

    def __enter__(self):
        self.end = threading.Event()
        self.before = self.look()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.end.set()
        self.thread.join()
        self.after = self.look()


def wait_alone(session=None, limit=900):
    """Return once no process outside `session` is on the GPU. Before a boot (no session yet) the GPU's memory must
    also be free: a process that is still exiting gives memory back after it leaves the process list, and vLLM fails or
    sizes its KV pool wrongly if that happens while it measures."""
    t = time.time()
    while True:
        w = GpuWatch(session)
        w.look()
        if not w.foreign and (session is not None or gpu_memory_mib() < 1024):
            return
        if time.time() - t > limit:
            raise RuntimeError("another process has held the GPU for 15 min")
        time.sleep(3)


def step_delta(st0, st1):
    tot = [sum(v[i] - st0.get(k, [0, 0, 0])[i] for k, v in st1.items()) for i in range(3)]
    if not tot[0]:
        return {}
    return {"timed_steps": tot[0], "step_ms_mean": tot[1] / tot[0], "drafter_ms_mean": tot[2] / tot[0],
            "drafter_share": tot[2] / tot[1]}


def rate_campaign(a, run, s, wl, p, timed):
    """scores.jsonl: this server's token-by-token rating of the greedy replies of this run and of every complete run
    of the same campaign (see replay.score and parity.py)."""
    todo = [(s["name"], a.repeat_index, run)]
    for mf in sorted(run.parent.glob("*/manifest.json")):
        m = json.loads(mf.read_text())
        if m.get("campaign") == a.campaign and m["status"] == "ok":
            todo.append((m["submission"]["name"], m["repeat"], mf.parent))
    out = []
    for arm, rep, rd in todo:
        recs = [json.loads(x) for x in (rd / "greedy-c1.jsonl").read_text().splitlines()]
        got = timed(f"score-{arm}-r{rep}", replay.score(URL, wl, recs, p["score_positions"]))
        out += [{"arm": arm, "repeat": rep, "run": rd.name, **x} for x in got]
    replay.dump(run / "scores.jsonl", out)


def run_one(a, def_path, sub_path):
    t_start = time.time()
    d, s = rules.load(def_path), rules.load(sub_path)
    errs = rules.check_definition(d) + rules.check_submission(s, d)
    if s.get("code"):
        errs.append("custom speculator code is not supported by this protocol yet")
    if errs:
        sys.exit("REFUSED:\n  " + "\n  ".join(errs))
    import torch
    import vllm
    eng = {"vllm": vllm.__version__, "torch": torch.__version__}
    for k, v in eng.items():
        if d["engine"][k] != v:
            sys.exit(f"REFUSED: {k} {v} != definition {d['engine'][k]}")
    hw = gpu_facts()
    if not hw["gpus"] or not hw["gpus"][0].startswith(d["hardware"]["gpu_name_prefix"]):
        sys.exit(f"REFUSED: GPU {hw['gpus']} is not {d['hardware']['gpu_name_prefix']}")
    if hw["compute_pids"] or gpu_memory_mib() >= 1024:
        print(f"  GPU busy (pids {hw['compute_pids']}), waiting up to 15 min", flush=True)
        try:
            wait_alone()
        except RuntimeError as e:
            sys.exit(f"REFUSED: {e}")
    if not port_free():
        sys.exit(f"REFUSED: 127.0.0.1:{PORT} in use")
    w = d["workload"]["sessions"]
    wp = Path(a.wl_dir) / w["file"]
    if (got := sha256(wp)) != w["sha256"]:
        sys.exit(f"REFUSED: workload sha256 {got} != definition {w['sha256']}")
    wl = sessions.load(wp)

    tgt = d["target"]
    pats = ["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model", "*.py"]
    tdir, tfiles = resolve(a, tgt["repo"], tgt["revision"], pats)
    public = {str(tdir): f"hf://{tgt['repo']}@{tgt['revision']}"}
    drafter, ddir = {"repo": None, "files": [], "params": None}, None
    if dr := s.get("drafter"):
        ddir, dfiles = resolve(a, dr["repo"], dr["revision"], dr.get("allow_patterns") or ["*.json", "*.safetensors"])
        public[str(ddir)] = f"hf://{dr['repo']}@{dr['revision']}"
        drafter = {**dr, "files": dfiles, "params": sum(st_params(p) for p in ddir.glob("*.safetensors"))}
    elif s["family"] == "mtp":
        drafter["params"] = sum(st_params(tdir / f["path"], lambda k: ".mtp." in k or k.startswith("mtp."))
                                for f in tfiles if fnmatch.fnmatch(f["path"], "*.safetensors"))
    args, sc = server_args(d, s, tdir, ddir)

    def hide(x):
        for k, v in public.items():
            x = x.replace(k, v)
        return x
    concs = [int(c) for c in a.concurrency.split(",") if c] if a.concurrency is not None else d["concurrency"]
    if not set(concs) <= set(d["concurrency"]):
        sys.exit(f"REFUSED: --concurrency {concs} not a subset of {d['concurrency']}")
    partial = concs != d["concurrency"] or a.skip_open_loop
    if a.dry_run:
        print("DRY_RUN ok:", s["name"], eng, hw["gpus"][0], f"{len(wl)} sessions\n  vllm", " ".join(map(hide, args)))
        return 0

    run = Path(a.out) / d["id"] / f"{s['name']}-r{a.repeat_index}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    (run / "traces").mkdir(parents=True)
    (run / "definition.json").write_text(Path(def_path).read_text())
    (run / "submission.json").write_text(Path(sub_path).read_text())
    st_path = str(run / "steptime.json")
    # server.env: vLLM switches that change what serves the requests are part of the definition. It would otherwise pick
    # its slower Python front end whenever a plugin is present.
    env = {**os.environ, **{k: os.path.expanduser(v) for k, v in a.loc.get("env", {}).items()}, **d["server"].get("env", {}),
           "SPECBENCH_STEP_TIMING": st_path, "VLLM_HOST_IP": "127.0.0.1", "HF_HUB_OFFLINE": "1", MARK: str(run),
           "VLLM_SERVER_DEV_MODE": "1",                       # enables /reset_prefix_cache; the server is loopback only
           "PYTHONPATH": f"{plugin_dir(run)}:{ROOT}", "PATH": f"{a.venv}/bin:/usr/local/cuda/bin:" + os.environ["PATH"]}
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):     # so `finally` stops the server if we are stopped
        signal.signal(sig, lambda *_: sys.exit(1))
    status, rows, kv, boot_s, phases = "ok", [], None, None, {}
    rating = None
    log = open(run / "server.log", "w")
    t_boot = time.time()
    proc = subprocess.Popen([f"{a.venv}/bin/vllm", *args], stdout=log, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, env=env, start_new_session=True)
    (run / "server.pid").write_text(str(proc.pid))

    def timed(name, coro):
        t = time.time()
        out = asyncio.run(coro)
        phases[name] = round(time.time() - t, 1)
        return out

    def cell(kind, conc, make):
        """Run a cell while watching the GPU for processes that are not our server. A cell that shared the GPU is kept
        in contaminated.jsonl, never in rows.jsonl, and run again once the GPU is ours alone."""
        for attempt in range(1, 4):
            wait_alone(proc.pid)
            tr, st0 = [], bench.steptime(st_path)
            with GpuWatch(proc.pid) as gw:
                r = timed(f"{kind}-c{conc}" if kind == "closed" else kind, make(tr))
            time.sleep(1)                                     # let the step-timing file's last flush land
            r.update(step_delta(st0, bench.steptime(st_path)))
            r.update({"gpu_pids_before": gw.before, "gpu_pids_after": gw.after, "gpu_checks": gw.checks,
                      "attempt": attempt})
            if not gw.foreign:
                break
            print(f"  {kind} c{conc} CONTAMINATED by GPU processes {gw.foreign}; running it again", flush=True)
            with open(run / "contaminated.jsonl", "a") as f:
                f.write(json.dumps({"kind": kind, "conc": conc, "foreign": gw.foreign, **r}) + "\n")
        else:
            raise RuntimeError(f"{kind} c{conc} shared the GPU with another process three times")
        tf = run / "traces" / (f"closed-c{conc}.jsonl" if kind == "closed" else "open.jsonl")
        replay.dump(tf, tr)
        r = {"arm": s["name"], "family": s["family"], "kind": kind, "conc": conc, "repeat": a.repeat_index,
             "def": d["id"], "run": run.name, **r, "trace": f"traces/{tf.name}", "trace_sha256": sha256(tf),
             "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        rows.append(r)
        with open(run / "rows.jsonl", "a") as f:
            f.write(json.dumps(r) + "\n")
        al = f"{r['accept_len']:.2f}" if r["accept_len"] else "-"
        print(f"  {kind} c{conc}: {r['requests']} req {r['wall_s']:.0f} s, {r['out_tok_s']:.0f} tok/s (steady "
              f"{r.get('steady_tok_s') or 0:.0f}), {r['req_s']:.1f} req/s, accept {al}, TTFT p50/p90/p99 "
              f"{r['ttft_ms_p50']:.0f}/{r['ttft_ms_p90']:.0f}/{r['ttft_ms_p99']:.0f} ms, hit {r['prefix_hit_rate']:.2f}, "
              f"preempt {r['preemptions']:.0f}", flush=True)

    try:
        with GpuWatch(proc.pid) as gw:
            while True:
                try:
                    if get("/health") is not None:
                        break
                except OSError:
                    pass
                if proc.poll() is not None:
                    raise RuntimeError(f"server exited {proc.returncode} during boot (server.log)")
                if time.time() - t_boot > 1200:
                    raise RuntimeError("server not healthy after 20 min")
                time.sleep(1)
        if gw.foreign:             # vLLM sizes the KV pool from the memory it finds free, so the pool would be wrong
            raise RuntimeError(f"other GPU processes during boot: {gw.foreign}")
        boot_s = time.time() - t_boot
        m = re.findall(r"GPU KV cache size: ([\d,]+) tokens", (run / "server.log").read_text(errors="replace"))
        kv = int(m[-1].replace(",", "")) if m else None
        print(f"  up in {boot_s:.0f} s, KV pool {kv} tokens", flush=True)
        samp = d["sampling"]
        timed("warmup", replay.warmup(URL, wl, d["server"]["max_num_seqs"]))
        for C in concs:
            cell("closed", C, lambda tr: replay.closed_cell(URL, wl, C, d["cells"][str(C)]["sessions"], samp, tr))
        ol = d["open_loop"]
        if not a.skip_open_loop:
            cell("open", 0, lambda tr: replay.open_cell(URL, wl, ol["requests"], ol["rate"], ol["live_sessions"],
                                                        ol["seed"], samp, tr))
        p = d["parity"]
        picks = replay.parity_prompts(wl, p["per_bucket"])
        replay.dump(run / "greedy-c1.jsonl", timed("greedy-c1", replay.greedy(URL, wl, picks, 1, p["max_tokens"])))
        if s["family"] == "none":
            replay.dump(run / "greedy-logprobs.jsonl",
                        timed("greedy-logprobs", replay.greedy(URL, wl, picks, 1, p["max_tokens"], top_logprobs=5)))
            replay.dump(run / f"greedy-c{p['batch_conc']}.jsonl",
                        timed("greedy-batch", replay.greedy(URL, wl, picks, p["batch_conc"], p["max_tokens"])))
            if a.repeat_index:                    # the closing no-speculation boot rates every boot of the campaign
                try:
                    rate_campaign(a, run, s, wl, p, timed)
                    rating = "ok"
                except Exception as e:  # noqa: BLE001  the timed cells are complete and stay valid without it
                    rating = f"error: {type(e).__name__}: {e}"
                    print("  rating of the greedy replies failed: " + rating, flush=True)
    except (Exception, SystemExit) as e:  # noqa: BLE001
        if isinstance(e, ExceptionGroup):
            e = e.exceptions[0]
        status = "stopped" if isinstance(e, SystemExit) else f"error: {type(e).__name__}: {e}"
        print("  " + status, flush=True)
    finally:
        freed = stop(proc)
        log.close()
        if not freed:
            print("  WARNING: GPU still has a compute process after the server was stopped", flush=True)
    man = {"specbench": rules.MULTITURN, "status": status, "partial": partial, "campaign": a.campaign,
           "repeat": a.repeat_index, "run": run.name,
           "definition": {"id": d["id"], "sha256": sha256(run / "definition.json")},
           "submission": {"name": s["name"], "family": s["family"], "sha256": sha256(run / "submission.json"),
                          "effective_speculative_config": json.loads(hide(json.dumps(sc)))},
           "engine": eng, "runner": runner_hashes(),
           "hardware": {"gpus": hw["gpus"], "cuda": hw["cuda"], "host_label": a.host_label, "tier": d["hardware"]["tier"]},
           "server_args": ["vllm", *map(hide, args)], "kv_pool_tokens": kv,
           "target": {"repo": tgt["repo"], "revision": tgt["revision"], "files": tfiles}, "drafter": drafter,
           "rows": len(rows), "boot_s": boot_s, "phase_s": phases, "greedy_rating": rating, "wall_s": time.time() - t_start,
           "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t_start))}
    (run / "manifest.json").write_text(json.dumps(man, indent=1))
    sums = [f"{sha256(p)}  {p.relative_to(run)}" for p in sorted(run.rglob("*")) if p.is_file() and p.name != "SHA256SUMS"]
    (run / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print(f"RUN_DONE {run.name} status={status} wall {man['wall_s']:.0f} s", flush=True)
    return 0 if status == "ok" else 1
