"""specbench: one entry point for every step.

  specbench validate TARGET.json [METHOD.json ...]      check a target definition and method files against the rules
  specbench workload OUT_DIR --target REPO --revision SHA build the agentic coding prompt set for a target (GPU box)
  specbench run TARGET.json [METHOD.json ...]           audited run, one server boot per method (GPU box); no methods:
                                                        every file in configs/methods/<target id>/, none first
  specbench sessions OUT_DIR --tokenizer DIR            build the multi-turn session set (protocol multiturn-v2)
  specbench campaign TARGET.json --tag NAME             every arm, two mirrored boots each, resumable (multiturn-v2)
  specbench report-mt RUNS_DIR --out DIR                table + charts for a multiturn-v2 campaign

Box-specific paths (engine venv, HF cache, data directory, host label) live in configs/local.json (gitignored; copy
configs/local.example.json).
"""
import sys

USAGE = __doc__


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(USAGE)
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd == "validate":
        from . import rules
        return rules.main(rest)
    if cmd == "workload":
        from . import workload
        return workload.main(rest)
    if cmd == "run":
        from . import run
        return run.main(rest)
    if cmd == "sessions":
        from . import sessions
        return sessions.main(rest)
    if cmd == "campaign":
        from . import campaign
        return campaign.main(rest)
    if cmd == "report-mt":
        from . import report_mt
        return report_mt.main(rest)
    print(f"unknown command {cmd}\n{USAGE}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
