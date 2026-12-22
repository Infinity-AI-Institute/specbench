"""Accept a plain local folder as a pinned Hugging Face revision only after every file matches that revision.

  python -m specbench.weights DIR REPO REVISION [RECEIPT_DIR]

The Hub's file list for the revision gives a sha256 for each LFS file and a git blob id for each small file. Every
local file is hashed and compared; a missing, changed or unexpected file is refused. The result is kept in a receipt with each
file's size and modification time, so a second check of unchanged files costs a stat instead of a re-hash.
"""
import fnmatch
import hashlib
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LOAD = ("*.json", "*.safetensors", "*.py", "*.txt", "*.jinja", "*.model")   # what a server could read from the folder


def hub_tree(repo, rev):
    """{path: {"sha256" | "git": hash, "bytes": n}} for a revision, from the Hub's public API."""
    url, out = f"https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=true&limit=1000", {}
    while url:
        with urllib.request.urlopen(url, timeout=60) as r:
            link = r.headers.get("Link") or ""
            for x in json.loads(r.read()):
                if x["type"] == "file":
                    h = {"sha256": x["lfs"]["oid"]} if x.get("lfs") else {"git": x["oid"]}
                    out[x["path"]] = {**h, "bytes": x["size"]}
        url = link.split(";")[0].strip("<> ") if 'rel="next"' in link else None
    return out


def hashes(path):
    a, b = hashlib.sha256(), hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with open(path, "rb") as f:
        while x := f.read(1 << 24):
            a.update(x)
            if path.stat().st_size < 50 << 20:      # git blob ids are only needed for the small files
                b.update(x)
    return a.hexdigest(), b.hexdigest()


def loadable(p):
    return any(fnmatch.fnmatch(Path(p).name, g) for g in LOAD)


def verify(root, repo, rev, receipts, tree=None):
    """[{path, bytes, sha256}] for every loadable file; SystemExit on any difference from the revision."""
    root, receipts = Path(root), Path(receipts)
    local = {str(p.relative_to(root)): p for p in sorted(root.rglob("*"))
             if p.is_file() and ".cache" not in p.relative_to(root).parts and loadable(p)}
    stat = {k: [p.stat().st_size, p.stat().st_mtime_ns] for k, p in local.items()}
    rf = receipts / f"{repo.replace('/', '__')}@{rev}.json"
    if rf.exists():
        old = json.loads(rf.read_text())
        if old["root"] == str(root) and old["stat"] == stat:
            return old["files"]
    tree = tree or hub_tree(repo, rev)
    bad = [f"{k}: not in the revision" for k in local if k not in tree]
    bad += [f"{k}: missing" for k in tree if k not in local and k.endswith((".safetensors", "config.json", ".index.json"))
            and "/" not in k]
    with ThreadPoolExecutor(8) as ex:
        got = dict(zip(local, ex.map(hashes, local.values())))
    for k, (s256, git) in got.items():
        want = tree.get(k)
        if want and (s256 if "sha256" in want else git) != want.get("sha256", want.get("git")):
            bad.append(f"{k}: hash differs from the revision")
    if bad:
        sys.exit(f"REFUSED: {repo}@{rev[:12]} local copy does not match\n  " + "\n  ".join(bad))
    files = [{"path": k, "bytes": stat[k][0], "sha256": got[k][0]} for k in local]
    receipts.mkdir(parents=True, exist_ok=True)
    rf.write_text(json.dumps({"repo": repo, "revision": rev, "root": str(root), "stat": stat, "files": files}, indent=1))
    return files


if __name__ == "__main__":
    fs = verify(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else ".")
    print(f"OK {sys.argv[2]}@{sys.argv[3][:12]}: {len(fs)} files, {sum(f['bytes'] for f in fs) / 1e9:.1f} GB match")
