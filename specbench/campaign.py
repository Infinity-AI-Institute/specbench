"""Every arm of a multiturn-v2 definition, two boots each in mirrored order (A B C D E, then E D C B A).

  specbench campaign TARGET.json --tag NAME [--local configs/local.json] [--finish-by 2026-12-22T14:30Z] [--plan]

Mirroring cancels slow drift (temperature, clocks) from the comparison: each arm's two boots are centred on the same moment.
Run it again with the same tag after an interruption and it continues with the first boot that has no complete run; a
boot that was cut off starts over. It refuses to continue if the definition, a method file or the runner changed in
between, because those boots would not be comparable. A failed boot is tried twice more, then skipped and reported.

Writes <data>/campaigns/<tag>/: PID (this process), log.txt, and EXIT when it ends ("0" when every boot is complete).
SIGTERM stops the current server cleanly before exiting.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from . import rules
from .run import ROOT, sha256
from .run_mt import MARK, runner_hashes


def plan(arms):
    return [(0, x) for x in arms] + [(1, x) for x in reversed(arms)]


def completed(runs_dir, tag):
    """{(repeat, arm): manifest} for the complete runs of a campaign."""
    out = {}
    for mf in sorted(Path(runs_dir).glob("*/manifest.json")):
        m = json.loads(mf.read_text())
        if m.get("campaign") == tag and m["status"] == "ok" and not m["partial"]:
            out[(m["repeat"], m["submission"]["name"])] = m
    return out


def mismatches(done, def_sha, sub_sha, runner):
    bad = []
    for (rep, arm), m in done.items():
        if m["definition"]["sha256"] != def_sha:
            bad.append(f"{arm} r{rep}: definition changed")
        if m["submission"]["sha256"] != sub_sha.get(arm):
            bad.append(f"{arm} r{rep}: method file changed")
        bad += [f"{arm} r{rep}: {f} changed" for f, h in runner.items() if m["runner"].get(f) != h]
    return bad


def clear_orphan(runs_dir):
    """Stop a server left behind by a runner that was killed outright. Only a process group whose environment names
    one of this folder's own run directories is touched."""
    for pf in Path(runs_dir).glob("*/server.pid"):
        if (pf.parent / "manifest.json").exists():
            continue
        pid = int(pf.read_text())
        try:
            env = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
        except OSError:
            continue
        if f"{MARK}={pf.parent}".encode() in env:
            print(f"stopping orphaned server {pid} of {pf.parent.name}", flush=True)
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(pid, sig)
                except ProcessLookupError:
                    break
                time.sleep(15)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="specbench campaign")
    ap.add_argument("definition")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--local", default=str(ROOT / "configs" / "local.json"))
    ap.add_argument("--finish-by", default=None, help="UTC time; no boot starts that would, judging by the longest "
                                                      "boot so far (or --boot-min), end after it")
    ap.add_argument("--boot-min", type=float, default=20.0, help="minutes assumed for a boot before one is measured")
    ap.add_argument("--plan", action="store_true", help="print the boots that are done and still to do, then exit")
    a = ap.parse_args(argv)
    d = rules.load(a.definition)
    loc = json.loads(Path(a.local).read_text())
    data = Path(os.path.expanduser(loc["data_dir"]))
    runs = data / "runs" / d["id"]
    mdir = ROOT / "configs" / "methods" / d["id"]
    files = {x: mdir / f"{x}.json" for x in d["arms"]}
    errs = rules.check_definition(d)
    for x, f in files.items():
        errs += [f"{x}: {e}" for e in rules.check_submission(rules.load(f), d)]
    if errs:
        sys.exit("REFUSED:\n  " + "\n  ".join(errs))
    done = completed(runs, a.tag)
    bad = mismatches(done, sha256(a.definition), {x: sha256(f) for x, f in files.items()}, runner_hashes())
    if bad:
        sys.exit("REFUSED: these finished boots are not comparable with a new one; use a new --tag\n  " + "\n  ".join(bad))
    slots = plan(d["arms"])
    todo = [x for x in slots if x not in done]
    print(f"campaign {a.tag}: {len(slots) - len(todo)} of {len(slots)} boots complete; to do: "
          + " ".join(f"{arm}/r{rep}" for rep, arm in todo), flush=True)
    if a.plan:
        return 0
    by = datetime.fromisoformat(a.finish_by.replace("Z", "+00:00")) if a.finish_by else None
    if by and by.tzinfo is None:
        sys.exit("--finish-by needs a time zone, e.g. 2026-12-22T14:30Z")

    cdir = data / "campaigns" / a.tag
    cdir.mkdir(parents=True, exist_ok=True)
    pf = cdir / "PID"
    if pf.exists() and Path(f"/proc/{pf.read_text().strip()}/cmdline").exists() \
            and b"campaign" in Path(f"/proc/{pf.read_text().strip()}/cmdline").read_bytes():
        sys.exit(f"REFUSED: campaign {a.tag} is already running (pid {pf.read_text().strip()})")
    pf.write_text(str(os.getpid()))
    (cdir / "EXIT").unlink(missing_ok=True)
    child, code, stopping = None, 1, False

    def on_stop(*_):
        # Only pass the signal on: the loop below is already waiting for this child, and a second wait in here would
        # block on the first. The runner stops its own server on SIGTERM.
        nonlocal stopping
        stopping = True
        if child:
            child.send_signal(signal.SIGTERM)
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(sig, on_stop)

    longest = 60 * a.boot_min
    failed = []
    try:
        clear_orphan(runs)
        for rep, arm in todo:
            for attempt in (1, 2, 3):
                if stopping:
                    print("stopped by a signal", flush=True)
                    return 1
                if by and time.time() + longest > by.timestamp():
                    print(f"stopping before {arm}/r{rep}: it would end after {a.finish_by}", flush=True)
                    return 1
                t = time.time()
                print(f"{datetime.now(timezone.utc):%H:%M:%SZ} boot {arm}/r{rep} attempt {attempt}", flush=True)
                with open(cdir / "log.txt", "a") as log:
                    child = subprocess.Popen([sys.executable, "-m", "specbench.cli", "run", a.definition, str(files[arm]),
                                              "--local", a.local, "--repeat-index", str(rep), "--campaign", a.tag],
                                             cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                    if stopping:                          # the signal came while the child was being started
                        child.send_signal(signal.SIGTERM)
                    rc = child.wait()
                print(f"  rc {rc} in {(time.time() - t) / 60:.1f} min", flush=True)
                if rc == 0:
                    longest = max(time.time() - t, 0 if longest == 60 * a.boot_min else longest)
                    break
            else:
                failed.append(f"{arm}/r{rep}")
        if stopping and len(completed(runs, a.tag)) < len(slots):
            print("stopped by a signal", flush=True)
            return 1
        code = 1 if failed else 0
        print("campaign complete" if not failed else f"campaign ended; failed three times: {failed}", flush=True)
        return code
    finally:
        (cdir / "EXIT").write_text(f"{code}\n")
        pf.unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
