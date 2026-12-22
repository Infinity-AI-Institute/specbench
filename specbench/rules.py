"""SpecDecBench rules: load a benchmark definition and a submission, and reject anything outside the rules (SPEC.md).

  python rules.py DEF.json SUB.json [SUB2.json ...]     prints OK or every violation, exit 1 on any violation

A submission may change only the drafter: its speculative_config (allow-listed keys), its weights (an HF repo at a
full commit sha) and, for a custom speculator, its code (hashed). Everything else (target, revision, engine, server
flags, sampling, prompts, concurrency) comes from the definition and is applied by run.py, never by the submission.
"""
import json
import re
import sys
from pathlib import Path

SUB_KEYS = {"name", "family", "description", "speculative_config", "drafter", "code", "training", "authors"}
FAMILIES = {"none", "mtp", "eagle3", "eagle4", "dflash", "dflash2", "dspark", "draft_model", "ngram", "suffix",
            "custom"}
# speculative_config keys a submission may set. Everything else is refused, including keys that do not exist in
# this vLLM build (a typo must not silently fall back to a default).
ALLOWED_SPEC = {
    "method", "num_speculative_tokens", "num_speculative_tokens_per_batch_size", "draft_tensor_parallel_size",
    "draft_sample_method", "rejection_sample_method", "dspark_draft_topk", "xpress_topc", "enable_adaptive_verification",
    "parallel_drafting", "disable_padded_drafter_batch", "use_local_argmax_reduction", "enforce_eager", "quantization",
    "prompt_lookup_max", "prompt_lookup_min", "suffix_decoding_max_tree_depth", "suffix_decoding_max_spec_factor",
    "suffix_decoding_min_token_prob", "suffix_decoding_max_cached_requests", "suffix_decoding_corpus_tokens",
    "speculator_options",
}
# named bans with the reason, checked before the allow-list so the message says why
BANNED_SPEC = {
    "synthetic_acceptance_length": "synthetic acceptance fakes the verify result (not lossless)",
    "synthetic_acceptance_rates": "synthetic acceptance fakes the verify result (not lossless)",
    "fly_window_size": "FLy is lossy entropy-gated acceptance",
    "fly_entropy_threshold": "FLy is lossy entropy-gated acceptance",
    "fly_entropy_top_k": "FLy is lossy entropy-gated acceptance",
    "model": "drafter weights come only from the 'drafter' block (repo at a full sha); run.py sets the path",
    "revision": "drafter revision comes only from the 'drafter' block",
    "code_revision": "drafter revision comes only from the 'drafter' block",
    "max_model_len": "server shape is fixed by the definition",
    "tensor_parallel_size": "target parallelism is fixed by the definition",
    "target_model_config": "the target is fixed by the definition",
    "target_parallel_config": "the target is fixed by the definition",
    "draft_model_config": "internal vLLM field",
    "draft_parallel_config": "internal vLLM field",
    "draft_load_config": "internal vLLM field",
    "kv_cache_dtype": "KV cache dtype is fixed by the definition",
    "attention_backend": "attention backend is fixed by the definition",
}
MULTITURN = "multiturn-v2"       # a definition without "protocol" is the single-turn v1 protocol
# under multiturn-v2 every arm verifies the same way, so the definition sets these and a submission may not
V2_FIXED_SPEC = {"rejection_sample_method", "draft_sample_method", "enable_adaptive_verification",
                 "num_speculative_tokens_per_batch_size"}
LOSSLESS_REJECTION = {"standard", "block"}          # 'synthetic' and 'fly' are lossy
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
SAFE_PATTERNS = {"*.json", "*.safetensors", "*.py", "*.txt", "*.jinja", "*.model"}   # never *.bin / *.pt (pickle)


def load(path):
    return json.loads(Path(path).read_text())


def check_definition(d):
    errs = []
    v2 = d.get("protocol") == MULTITURN
    if "protocol" in d and not v2:
        return [f"definition: unknown protocol '{d['protocol']}' (known: '{MULTITURN}'; omit it for single-turn v1)"]
    for k in ("id", "target", "engine", "server", "sampling", "workload", "concurrency", "headline", "hardware",
              *(("arms", "cells", "open_loop", "parity", "verification", "family_settings") if v2 else ("lossless",))):
        if k not in d:
            errs.append(f"definition: missing '{k}'")
    if errs:
        return errs
    if not SHA_RE.match(d["target"].get("revision", "")):
        errs.append("definition: target revision must be a full 40-hex commit sha")
    if v2:
        errs += check_multiturn(d)
    elif d["server"].get("prefix_caching", True):
        errs.append(f"definition: prefix caching must be off (cache tricks); only protocol '{MULTITURN}', which resets "
                    "the cache before every cell, allows it")
    for kind, w in d["workload"].items():
        if not re.match(r"^[0-9a-f]{64}$", w.get("sha256", "")):
            errs.append(f"definition: workload '{kind}' needs the sha256 of its prompt file")
    if d["headline"]["kind"] not in d["workload"]:
        errs.append("definition: headline kind is not a workload")
    return errs


def check_multiturn(d):
    """Rules that only apply to the multi-turn protocol."""
    errs = []
    if d["server"].get("prefix_caching") is not True:
        errs.append(f"definition: protocol '{MULTITURN}' runs with prefix caching on")
    if set(d["workload"]) != {"sessions"}:
        errs.append("definition: the multi-turn workload is one 'sessions' file")
        return errs
    have = d["workload"]["sessions"].get("sessions", 0)
    for c in d["concurrency"]:
        n = d["cells"].get(str(c), {}).get("sessions", 0)
        if not c <= n <= have:
            errs.append(f"definition: concurrency {c} needs between {c} and {have} distinct sessions, cell has {n}")
    if d["verification"].get("rejection_sample_method") not in LOSSLESS_REJECTION:
        errs.append("definition: verification.rejection_sample_method must be a lossless method")
    if d["arms"][:1] != ["none"] or len(set(d["arms"])) != len(d["arms"]):
        errs.append("definition: arms must be distinct and start with 'none' (the parity reference)")
    for fam, x in d["family_settings"].items():
        if fam not in FAMILIES or set(x) - {"speculative_config", "hf_overrides", "why"}:
            errs.append(f"definition: family_settings.{fam}: a known family with speculative_config, hf_overrides, why")
    if not d["open_loop"].get("rate_basis"):
        errs.append("definition: open_loop.rate_basis must say how the shared rate was chosen")
    return errs


def check_submission(s, d=None):
    errs = []
    extra = set(s) - SUB_KEYS
    if extra:
        errs.append(f"unknown top-level keys {sorted(extra)} (allowed: {sorted(SUB_KEYS)})")
    if not re.match(r"^[a-z0-9][a-z0-9_.-]{0,63}$", s.get("name", "")):
        errs.append("name: lowercase [a-z0-9_.-], 1-64 chars")
    fam = s.get("family")
    if fam not in FAMILIES:
        errs.append(f"family '{fam}' not in {sorted(FAMILIES)}")
    sc = s.get("speculative_config")
    if fam == "none":
        if sc is not None or s.get("drafter") or s.get("code"):
            errs.append("family none: speculative_config, drafter and code must be null")
        return errs
    if not isinstance(sc, dict):
        return errs + ["speculative_config must be an object"]
    for k, v in sc.items():
        if k in BANNED_SPEC:
            errs.append(f"speculative_config.{k}: banned ({BANNED_SPEC[k]})")
        elif d is not None and d.get("protocol") == MULTITURN and k in V2_FIXED_SPEC:
            errs.append(f"speculative_config.{k}: the same for every arm, set by the definition's 'verification' block")
        elif k not in ALLOWED_SPEC:
            errs.append(f"speculative_config.{k}: not an allowed drafter key")
    if sc.get("rejection_sample_method", "standard") not in LOSSLESS_REJECTION:
        errs.append(f"rejection_sample_method '{sc['rejection_sample_method']}' is lossy; allowed "
                    f"{sorted(LOSSLESS_REJECTION)}")
    if not isinstance(sc.get("num_speculative_tokens"), int) or not 1 <= sc["num_speculative_tokens"] <= 32:
        errs.append("num_speculative_tokens: integer 1..32")
    method = sc.get("method")
    if not isinstance(method, str):
        errs.append("speculative_config.method is required")
    if method == "suffix" and (sc.get("suffix_decoding_max_cached_requests", 1) != 0
                               or sc.get("suffix_decoding_corpus_tokens", 1) != 0):
        errs.append("suffix: the cross-request response cache is a cache trick; set "
                    "suffix_decoding_max_cached_requests 0 and suffix_decoding_corpus_tokens 0")
    if "speculator_options" in sc and not s.get("code"):
        errs.append("speculator_options needs a 'code' block (custom speculator source, hashed)")
    dr = s.get("drafter")
    needs_weights = method not in ("mtp", "ngram", "ngram_gpu", "suffix")
    if needs_weights and not s.get("code") and not dr:
        errs.append(f"method '{method}' needs a drafter block (repo + full revision sha)")
    if dr:
        if set(dr) - {"repo", "revision", "allow_patterns", "subdir", "transform"}:
            errs.append("drafter: keys repo, revision, allow_patterns, subdir, transform only")
        if dr.get("transform") is not None:
            from .transforms import REGISTRY
            if dr["transform"] not in REGISTRY:
                errs.append(f"drafter.transform '{dr['transform']}' not in specbench/transforms.py {sorted(REGISTRY)}")
        if dr.get("subdir") is not None and (not re.match(r"^[\w.-]+(/[\w.-]+)*$", dr["subdir"]) or ".." in dr["subdir"]):
            errs.append("drafter.subdir: a relative path inside the snapshot")
        if not re.match(r"^[\w.-]+/[\w.-]+$", dr.get("repo", "")):
            errs.append("drafter.repo: an HF repo id")
        bad = [p for p in dr.get("allow_patterns") or [] if p.split("/")[-1] not in SAFE_PATTERNS or ".." in p]
        if bad:
            errs.append(f"drafter.allow_patterns {bad}: only {sorted(SAFE_PATTERNS)} (no pickle formats)")
        if not SHA_RE.match(dr.get("revision", "")):
            errs.append("drafter.revision: full 40-hex commit sha (branches and short shas move or collide)")
    if method == "mtp" and dr:
        errs.append("mtp: native MTP uses the target checkpoint's own MTP weights; a drafter block means it is not "
                    "native (submit as family custom/draft_model)")
    tr = s.get("training")
    if tr is not None:
        for k in ("wall_clock_s", "hardware", "log_sha256"):
            if k not in tr:
                errs.append(f"training.{k} required when training is reported")
    if d is not None and d.get("allowed_methods") and method not in d["allowed_methods"]:
        errs.append(f"method '{method}' is not available in this engine build {d['engine']['vllm']} "
                    f"(allowed: {d['allowed_methods']})")
    return errs


def main(argv):
    d = load(argv[0])
    bad = 0
    for e in check_definition(d):
        print(e)
        bad = 1
    for p in argv[1:]:
        errs = check_submission(load(p), d)
        print(f"{p}: {'OK' if not errs else 'REJECTED'}")
        for e in errs:
            print(f"  - {e}")
        bad |= bool(errs)
    return bad


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
