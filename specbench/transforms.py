"""Named, format-only drafter transforms: a public checkpoint that vLLM cannot load as published, fixed without
changing any weight it uses. A method file names one in drafter.transform; run.py applies it to the pinned snapshot
into <data_dir>/derived/ and hashes both the source and the derived files, so the artifact stays reproducible from
the HF repo at its sha plus this file (whose sha256 goes into the manifest).

  drop_identity_d2t   EAGLE-3 checkpoints whose draft vocab is the full target vocab but which still ship a d2t
                      offset table. vLLM builds no vocab-map parameter for a full-vocab draft and fails on load
                      ("no module or parameter named draft_id_to_target_id"). An all-zero d2t is the identity map and
                      carries no information, so it is dropped; anything else is refused.
"""
import json
import shutil
from pathlib import Path


def drop_identity_d2t(src: Path, dst: Path) -> str:
    from safetensors.torch import load_file, save_file
    cfg = json.loads((src / "config.json").read_text())
    sd = load_file(str(src / "model.safetensors"))
    d2t = sd.pop("d2t", None)
    if d2t is None:
        raise ValueError("no d2t tensor: transform not applicable")
    full = cfg.get("draft_vocab_size", cfg["vocab_size"]) == cfg["vocab_size"]
    nz = int((d2t != 0).sum())
    if not (full and nz == 0):
        raise ValueError(f"d2t is not an identity map over the full vocab (nonzero {nz}, full vocab {full})")
    dst.mkdir(parents=True, exist_ok=True)
    save_file(sd, str(dst / "model.safetensors"))
    shutil.copy(src / "config.json", dst / "config.json")
    return f"dropped identity d2t {tuple(d2t.shape)}; {len(sd)} tensors kept unchanged"


REGISTRY = {"drop_identity_d2t": drop_identity_d2t}
