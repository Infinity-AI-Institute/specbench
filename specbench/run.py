"""SpecDecBench runner: one server boot and one audited run directory per method (run on the GPU box).

  specbench run configs/targets/T.json [configs/methods/T/M.json ...] [--local configs/local.json]
                [--reference RUN_DIR] [--concurrency 1,4] [--repeat-index 0] [--dry-run]

With no method files it runs every file in configs/methods/<target id>/, 'none' first (the speedup denominator and the
lossless reference). Box-specific paths come from configs/local.json (gitignored): engine venv, HF cache, data
directory (workloads under <data>/wl-<target id>/, runs under <data>/runs/), host label. --dry-run stops before the
server boot (validation, engine, hardware, workload and weight hashing only).

A definition with "protocol": "multiturn-v2" is run by run_mt.py instead; everything below is the single-turn v1 path.

Steps (each recorded in <data>/runs/<target id>/<method name>-<UTC stamp>/):
 1. validate definition and submission (rules.py); refuse on any violation
 2. check the engine build (vllm, torch versions) and the hardware (nvidia-smi name) against the definition; refuse
    if the GPU has any compute process (someone else's job) or port 8123 is taken
 3. resolve weights: target snapshot at the pinned sha (file list with LFS sha256 oids), drafter snapshot at its pinned
    sha (sha256 of every file, computed), drafter parameter count from the safetensors headers
 4. boot vLLM on 127.0.0.1 with the definition's flags and the submission's speculative_config (model path set here)
 5. timed cells (engine/bench.py cell(): streamed, fixed sampling, /metrics acceptance counters, step timing), one
    row per (kind, concurrency) to rows.jsonl and every request's text and timings to traces/
 6. lossless screen: greedy (T=0) outputs on a fixed prompt set at c1, compared token by token with the reference
    run's greedy outputs (the 'none' submission; its own c1 vs c<floor> gives the batch-nondeterminism floor)
 7. state check: the first headline cell again at the end; a gain beyond noise means state learned across requests
 8. manifest.json (everything above plus versions, args, hashes) and SHA256SUMS over the run directory
"""
import argparse
import asyncio
import fnmatch
import hashlib
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from . import bench, rules

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

PORT = int(os.environ.get("SPECBENCH_PORT", "8123"))   # one port per GPU when several runners share a box
URL = f"http://127.0.0.1:{PORT}"


def sha256(p, buf=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(buf):
            h.update(b)
    return h.hexdigest()


def st_params(path, key_filter=None):
    """Parameter count from a safetensors header (no tensor data read)."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    tot = 0
    for k, v in hdr.items():
        if k == "__metadata__" or (key_filter and not key_filter(k)):
            continue
        c = 1
        for d in v["shape"]:
            c *= d
        tot += c
    return tot


def snapshot(repo, rev, patterns=None):
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo, revision=rev, allow_patterns=patterns))


def file_list(root, compute=False):
    """[{path, bytes, sha256 | lfs_oid}]: computed sha256, or the HF cache blob name (the LFS sha256 oid) for big files
    when compute is False (hashing a 54 GB target every run costs a minute; the blob name is the content hash)."""
    out = []
    for p in sorted(root.rglob("*")):
        if p.is_dir() or ".cache" in p.parts:
            continue
        rec = {"path": str(p.relative_to(root)), "bytes": p.stat().st_size}
        blob = Path(os.path.realpath(p)).name
        if not compute and len(blob) == 64 and rec["bytes"] > 50 << 20:
            rec["lfs_oid"] = blob
        else:
            rec["sha256"] = sha256(p)
        out.append(rec)
    return out


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def gpu_facts():
    # with CUDA_VISIBLE_DEVICES set (one runner per GPU), look only at that GPU, so a neighbour's job is not "busy"
    sel = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    i = f" -i {sel}" if sel else ""
    q = sh(f"nvidia-smi{i} --query-gpu=name,driver_version,memory.total --format=csv,noheader")
    apps = sh(f"nvidia-smi{i} --query-compute-apps=pid --format=csv,noheader")
    return {"gpus": [x.strip() for x in q.splitlines()], "compute_pids": apps.split() if apps else [],
            "cuda": sh("nvidia-smi | grep -o 'CUDA Version: [0-9.]*'")}


def port_free():
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", PORT)) != 0


def get(path, timeout=5):
    with urllib.request.urlopen(URL + path, timeout=timeout) as r:
        return r.read().decode()


def post(path, body, timeout=600):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


async def greedy(prompts, conc, max_tokens):
    """Greedy outputs with token ids, at most conc in flight. Token-level comparison is the lossless screen."""
    import aiohttp
    sem = asyncio.Semaphore(conc)
    conn = aiohttp.TCPConnector(limit=0)   # default limit=100 would cap conc above 100
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600), connector=conn) as s:
        async def one(i, msgs):
            body = {"model": "qwen", "messages": msgs, "temperature": 0.0, "max_tokens": max_tokens, "seed": i,
                    "return_token_ids": True}
            async with sem:
                async with s.post(URL + "/v1/chat/completions", json=body) as r:
                    r.raise_for_status()
                    d = await r.json()
            c = d["choices"][0]
            m = c.get("message") or {}
            return {"i": i, "token_ids": c.get("token_ids"), "finish": c.get("finish_reason"),
                    "text": (m.get("reasoning_content") or m.get("reasoning") or "") + (m.get("content") or "")}
        return await asyncio.gather(*[one(i, p) for i, p in enumerate(prompts)])


def agreement(a, b):
    """Per-prompt matched-prefix length / reference length and exact match, over token ids (text if ids missing)."""
    fr, ex = [], []
    for x, y in zip(a, b):
        u = x["token_ids"] if x.get("token_ids") is not None else list(x["text"])
        v = y["token_ids"] if y.get("token_ids") is not None else list(y["text"])
        n = 0
        while n < min(len(u), len(v)) and u[n] == v[n]:
            n += 1
        fr.append(n / max(len(v), 1))
        ex.append(u == v)
    return {"n": len(fr), "prefix_frac_mean": sum(fr) / len(fr), "exact_frac": sum(ex) / len(ex)}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="specbench run")
    ap.add_argument("definition")
    ap.add_argument("methods", nargs="*")
    ap.add_argument("--local", default=str(ROOT / "configs" / "local.json"))
    ap.add_argument("--reference", default=None, help="run dir of the 'none' run whose greedy outputs are the reference "
                                                      "(default: latest none run of this definition)")
    ap.add_argument("--concurrency", default=None, help="subset of the definition's concurrencies (marks the run "
                                                        "partial; partial runs are not leaderboard-eligible)")
    ap.add_argument("--repeat-index", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--campaign", default="dev", help="multiturn-v2 only: tag that groups the boots of one campaign")
    ap.add_argument("--skip-open-loop", action="store_true", help="multiturn-v2 only (marks the run partial)")
    a = ap.parse_args(argv)
    loc = json.loads(Path(a.local).read_text())
    a.venv = os.path.expanduser(loc["venv"])
    a.host_label = loc.get("host_label", "unlabeled")
    data = Path(os.path.expanduser(loc["data_dir"]))
    a.out = str(data / "runs")
    a.data = str(data)
    os.environ.setdefault("HF_HOME", os.path.expanduser(loc["hf_home"]))
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")   # a stalled download errors instead of hanging (11-05)
    d = rules.load(a.definition)
    a.loc = loc
    a.wl_dir = os.path.expanduser(loc.get("workloads", {}).get(d["id"], str(data / f"wl-{d['id']}")))
    methods = a.methods
    if not methods:
        mdir = ROOT / "configs" / "methods" / d["id"]
        methods = sorted(str(p) for p in mdir.glob("*.json"))
        methods.sort(key=lambda p: Path(p).stem != "none")
        if not methods:
            sys.exit(f"no method files in {mdir} (the folder must be named after the target id '{d['id']}')")
    rc = 0
    for m in methods:
        print(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} start {m}", flush=True)
        try:
            if d.get("protocol") == rules.MULTITURN:
                from . import run_mt
                rc |= run_mt.run_one(a, a.definition, m)
            else:
                rc |= run_one(a, a.definition, m)
        except SystemExit as e:        # a refused method does not stop the others
            print(e, flush=True)
            rc = 1
    return rc


def run_one(a, def_path, sub_path):
    t_start = time.time()
    d, s = rules.load(def_path), rules.load(sub_path)
    errs = rules.check_definition(d) + rules.check_submission(s, d)
    if errs:
        sys.exit("REFUSED:\n  " + "\n  ".join(errs))
    import torch
    import vllm
    if d.get("sampling_from_definition"):
        bench.SAMPLING = dict(d["sampling"])   # per-model vendor sampling (RTX PRO 6000 targets); recorded in the run
    elif bench.SAMPLING != d["sampling"]:
        sys.exit(f"REFUSED: specbench/bench.py sampling {bench.SAMPLING} != definition {d['sampling']}")
    eng = {"vllm": vllm.__version__, "torch": torch.__version__}
    for k, v in eng.items():
        if d["engine"][k] != v:
            sys.exit(f"REFUSED: {k} {v} != definition {d['engine'][k]}")
    hw = gpu_facts()
    if not hw["gpus"] or not hw["gpus"][0].startswith(d["hardware"]["gpu_name_prefix"]):
        sys.exit(f"REFUSED: GPU {hw['gpus']} is not {d['hardware']['gpu_name_prefix']} (tier {d['hardware']['tier']})")
    if hw["compute_pids"]:
        sys.exit(f"REFUSED: GPU busy, compute pids {hw['compute_pids']}")
    if not port_free():
        sys.exit(f"REFUSED: 127.0.0.1:{PORT} in use")

    wl = {}
    for kind, w in d["workload"].items():
        p = Path(a.wl_dir) / w["file"]
        got = sha256(p)
        if got != w["sha256"]:
            sys.exit(f"REFUSED: workload {p} sha256 {got} != definition {w['sha256']}")
        wl[kind] = [json.loads(x) for x in p.read_text().splitlines()]

    # 3. weights
    tgt = d["target"]
    tdir = snapshot(tgt["repo"], tgt["revision"], ["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model"])
    tfiles = file_list(tdir)
    sc = dict(s["speculative_config"] or {})
    drafter = {"files": [], "params": None, "params_note": None}
    if s.get("drafter"):
        dr = s["drafter"]
        ddir = snapshot(dr["repo"], dr["revision"], dr.get("allow_patterns") or ["*.json", "*.safetensors", "*.py"])
        public = f"hf://{dr['repo']}@{dr['revision']}"
        if dr.get("subdir"):
            ddir = ddir / dr["subdir"]
            public += f"/{dr['subdir']}"
        drafter["files"] = file_list(ddir, compute=True)
        if dr.get("transform"):
            from .transforms import REGISTRY
            out = Path(a.data) / "derived" / f"{dr['repo'].replace('/', '__')}@{dr['revision'][:12]}" \
                / (dr.get("subdir") or ".") / dr["transform"]
            note = "reused"
            if not (out / "config.json").exists():
                note = REGISTRY[dr["transform"]](ddir, out)
            drafter["source_files"] = drafter["files"]
            drafter["files"] = file_list(out, compute=True)
            drafter["transform"] = {"name": dr["transform"], "note": note,
                                    "transforms.py": sha256(HERE / "transforms.py")}
            ddir = out
            public += f" +{dr['transform']}"
        drafter["params"] = sum(st_params(p) for p in ddir.glob("*.safetensors"))
        drafter["params_note"] = "all tensors in the drafter checkpoint (tied embedding / lm_head shared with the " \
                                 "target are not in it unless the checkpoint carries them)"
        sc["model"] = str(ddir)
        sc_public = {**sc, "model": public}   # no local paths in the manifest
    elif sc.get("method") == "mtp":
        drafter["params"] = sum(st_params(tdir / f["path"], lambda k: ".mtp." in k or k.startswith("mtp."))
                                for f in tfiles if fnmatch.fnmatch(f["path"], "*.safetensors"))
        drafter["params_note"] = "target tensors named mtp.* (the native MTP block; it reuses the target's embedding " \
                                 "and lm_head, which are not counted)"
    if s.get("code"):
        cp = Path(s["code"]["path"]).expanduser()
        got = sha256(cp) if cp.is_file() else hashlib.sha256(
            b"".join(sha256(f).encode() for f in sorted(cp.rglob("*.py")))).hexdigest()
        if got != s["code"]["sha256"]:
            sys.exit(f"REFUSED: code {cp} sha256 {got} != submission {s['code']['sha256']}")
    if sc.get("method") == "suffix":
        sc.update({"suffix_decoding_max_cached_requests": 0, "suffix_decoding_corpus_tokens": 0})
    if not s.get("drafter"):
        sc_public = dict(sc)
    if a.dry_run:
        print(f"DRY_RUN ok: {s['name']} engine {eng} gpu {hw['gpus'][0]} workloads "
              f"{ {k: len(v) for k, v in wl.items()} } target files {len(tfiles)} drafter params {drafter['params']} "
              f"config {sc_public}", flush=True)
        return 0

    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    run = Path(a.out) / d["id"] / f"{s['name']}-{stamp}"
    (run / "traces").mkdir(parents=True)
    (run / "definition.json").write_text(Path(def_path).read_text())
    (run / "submission.json").write_text(Path(sub_path).read_text())

    # 4. server
    sv = d["server"]
    args = [f"{a.venv}/bin/vllm", "serve", tgt["repo"], "--revision", tgt["revision"], "--served-model-name", "qwen",
            "--host", "127.0.0.1", "--port", str(PORT), "--max-model-len", str(sv["max_model_len"]),
            "--max-num-seqs", str(sv["max_num_seqs"]), "--gpu-memory-utilization", str(sv["gpu_memory_utilization"]),
            # vLLM <= 0.32 spells it --no-enable-prefix-caching; 0.33 added --disable-prefix-caching
            "--no-enable-prefix-caching" if eng["vllm"].startswith(("0.31.", "0.32.")) else "--disable-prefix-caching",
            "--tensor-parallel-size", str(sv.get("tensor_parallel_size", 1))]
    if sv.get("language_model_only"):
        args.append("--language-model-only")
    args += [str(x) for x in sv.get("extra_args", [])]   # model-specific engine flags, part of the definition
    if s["family"] != "none":
        args += ["--speculative-config", json.dumps(sc)]
    st_path = str(run / "steptime.json")
    # step timing: the specbench plugin (plugin/, SPECBENCH_STEP_TIMING) or the older sar_vllm one (SAR_STEP_TIMING);
    # both wrap the speculator once (steptime.install is idempotent across the two)
    env = {**os.environ, "SPECBENCH_STEP_TIMING": st_path, "SAR_STEP_TIMING": st_path, "VLLM_HOST_IP": "127.0.0.1",
           "PATH": f"{a.venv}/bin:/usr/local/cuda/bin:" + os.environ["PATH"]}
    log = open(run / "server.log", "w")
    for sig in (signal.SIGTERM, signal.SIGHUP):     # so finally: stops the server if the runner itself is killed
        signal.signal(sig, lambda *_: sys.exit(1))
    t_boot = time.time()
    proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env,
                            start_new_session=True)
    (run / "server.pid").write_text(str(proc.pid))
    status, rows, loss, state = "ok", [], None, None
    try:
        for _ in range(360):
            try:
                if get("/health") is not None:
                    break
            except OSError:
                pass
            if proc.poll() is not None:
                raise RuntimeError(f"server exited {proc.returncode} during boot (server.log)")
            time.sleep(5)
        else:
            raise RuntimeError("server not healthy after 30 min")
        boot_s = time.time() - t_boot
        print(f"server up in {boot_s:.0f} s", flush=True)

        # 5. timed cells
        concs = d["concurrency"] if not a.concurrency else [int(c) for c in a.concurrency.split(",")]
        if not set(concs) <= set(d["concurrency"]):
            raise RuntimeError(f"--concurrency {concs} not a subset of {d['concurrency']}")
        for kind, w in d["workload"].items():
            for C in concs:
                n = max(w["min_req"], w["req_per_conc"] * C)
                if n > len(wl[kind]) and not w.get("allow_cycle"):
                    raise RuntimeError(f"{kind} c{C} needs {n} prompts, workload has {len(wl[kind])}")
                msgs = [wl[kind][i % len(wl[kind])]["messages"] for i in range(n)]
                tr = []
                r = asyncio.run(bench.cell(URL, "qwen", msgs, C, st_path, trace=tr))
                ids = [wl[kind][i % len(wl[kind])]["id"] for i in range(n)]
                tf = run / "traces" / f"{kind}-c{C}.jsonl"
                tf.write_text("".join(json.dumps({"prompt_id": pid, **x}) + "\n" for pid, x in zip(ids, tr)))
                r.update({"label": s["name"], "family": s["family"], "kind": kind, "conc": C,
                          "target": f"{tgt['repo']}@{tgt['revision'][:12]}", "def": d["id"], "run": run.name,
                          "repeat": a.repeat_index, "host": a.host_label, "gpu": hw["gpus"][0].split(",")[0],
                          "min_req": w["min_req"], "trace": f"traces/{tf.name}", "trace_sha256": sha256(tf),
                          "finish_length_frac": sum(x["finish"] == "length" for x in tr) / len(tr),
                          "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
                rows.append(r)
                with open(run / "rows.jsonl", "a") as f:
                    f.write(json.dumps(r) + "\n")
                print(f"{kind} c{C}: {r['out_tok_s']:.0f} tok/s, accept {r['accept_len']}, {r['wall_s']:.1f} s",
                      flush=True)

        # 6. lossless screen
        ll = d["lossless"]
        lp = [x["messages"] for x in wl[ll["kind"]][:ll["n"]]]
        g1 = asyncio.run(greedy(lp, 1, ll["max_tokens"]))
        (run / "greedy-c1.jsonl").write_text("".join(json.dumps(x) + "\n" for x in g1))
        loss = {"n": ll["n"], "max_tokens": ll["max_tokens"], "token_ids": g1[0].get("token_ids") is not None}
        if s["family"] == "none":
            gf = asyncio.run(greedy(lp, ll["floor_conc"], ll["max_tokens"]))
            (run / f"greedy-c{ll['floor_conc']}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in gf))
            loss.update({"role": "reference", "floor": agreement(gf, g1),
                         "verdict": "REFERENCE"})
        else:
            ref = Path(a.reference) if a.reference else None
            if ref is None:
                cands = sorted((Path(a.out) / d["id"]).glob("none-*/greedy-c1.jsonl"))
                ref = cands[-1].parent if cands else None
            if ref is None:
                loss.update({"verdict": "INCOMPLETE", "why": "no reference none run"})
            else:
                rg = [json.loads(x) for x in (ref / "greedy-c1.jsonl").read_text().splitlines()]
                rman = json.loads((ref / "manifest.json").read_text())
                floor = rman["lossless"]["floor"]
                ag = agreement(g1, rg)
                ok = ag["prefix_frac_mean"] >= floor["prefix_frac_mean"] - ll["tolerance"]
                loss.update({"role": "candidate", "reference": ref.name, "vs_reference": ag, "floor": floor,
                             "rule": f"prefix_frac_mean >= floor - {ll['tolerance']}",
                             "verdict": "PASS" if ok else "FAIL"})
        (run / "lossless.json").write_text(json.dumps(loss, indent=1))
        print(f"lossless: {loss['verdict']} {loss.get('vs_reference') or loss.get('floor')}", flush=True)

        # 7. state check
        sk = d.get("state_check")
        state = None
        if sk and sk["conc"] in concs:
            first = next(r for r in rows if r["kind"] == sk["kind"] and r["conc"] == sk["conc"])
            n = first["requests"]
            msgs = [wl[sk["kind"]][i % len(wl[sk["kind"]])]["messages"] for i in range(n)]
            r2 = asyncio.run(bench.cell(URL, "qwen", msgs, sk["conc"], st_path))
            gain = r2["out_tok_s"] / first["out_tok_s"] - 1
            state = {"kind": sk["kind"], "conc": sk["conc"], "first_tok_s": first["out_tok_s"],
                     "repeat_tok_s": r2["out_tok_s"], "gain": gain, "max_gain": sk["max_gain"],
                     "accept_first": first["accept_len"], "accept_repeat": r2["accept_len"]}
            # the same rerun on the none server is the floor (warm-up and cell noise; none has no drafter state)
            if s["family"] == "none":
                state["verdict"] = "REFERENCE"
            else:
                ref = Path(a.reference) if a.reference else None
                if ref is None:
                    cands = sorted((Path(a.out) / d["id"]).glob("none-*/manifest.json"))
                    ref = cands[-1].parent if cands else None
                rs = json.loads((ref / "manifest.json").read_text()).get("state_check") if ref else None
                if not rs:
                    state["verdict"] = "INCOMPLETE"
                else:
                    state["reference_gain"] = rs["gain"]
                    state["rule"] = "gain <= max(reference gain, 0) + max_gain"
                    state["verdict"] = "PASS" if gain <= max(rs["gain"], 0) + sk["max_gain"] else "FAIL"
            print(f"state check: {state['verdict']} gain {gain:+.3f}", flush=True)
    except Exception as e:  # noqa: BLE001
        status = f"error: {e}"
        print(status, flush=True)
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=30)
        except ProcessLookupError:
            pass
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=30)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                pass
        log.close()

    man = {"specbench": "v1", "status": status, "partial": bool(a.concurrency), "run": run.name,
           "definition": {"id": d["id"], "sha256": sha256(run / "definition.json")},
           "submission": {"name": s["name"], "family": s["family"], "sha256": sha256(run / "submission.json"),
                          "effective_speculative_config": sc_public or None, "training": s.get("training")},
           "engine": eng, "runner": {f: sha256(HERE / f) for f in ("run.py", "rules.py", "bench.py", "steptime.py", "transforms.py")},
           "hardware": hw | {"host_label": a.host_label, "tier": d["hardware"]["tier"]},
           "server_args": ["vllm"] + [json.dumps(sc_public) if x == json.dumps(sc) else x for x in args[1:]],
           "target": {"repo": tgt["repo"], "revision": tgt["revision"], "files": tfiles},
           "drafter": drafter, "lossless": loss, "state_check": state, "rows": len(rows),
           "boot_s": locals().get("boot_s"), "wall_s": time.time() - t_start,
           "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t_start))}
    (run / "manifest.json").write_text(json.dumps(man, indent=1))
    sums = [f"{sha256(p)}  {p.relative_to(run)}" for p in sorted(run.rglob("*")) if p.is_file() and p.name != "SHA256SUMS"]
    (run / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print(f"RUN_DONE {run} status={status}", flush=True)
    return 0 if status == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
