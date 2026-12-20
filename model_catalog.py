"""Which models this machine has, which one is the default, which are disabled, and background downloads.

Standard library only, Python 3.9 compatible. State lives in models.json next to the usage DB:
  {"default": "<repo id>" | null, "disabled": ["<repo id>", ...], "added": {"<repo id>": <ts>}}
Models themselves live in the Hugging Face cache (~/.cache/huggingface/hub), where mlx_lm / mlx_vlm
look for them, so nothing here duplicates or moves model files.
"""

import glob
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

REPO_RE = re.compile(r"^[A-Za-z0-9][\w.-]{0,95}/[\w.-]{1,95}$")
HF_API = os.environ.get("LLM_SERVER_HF_API", "https://huggingface.co")

# Run in the mlx-lm environment's Python, which has huggingface_hub (the server itself is stdlib-only).
_DOWNLOAD_SCRIPT = ("import sys\nfrom huggingface_hub import snapshot_download\n"
                    "print(snapshot_download(sys.argv[1]), flush=True)\n")


def hub_dir():
    return os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")


def _repo_dir(repo):
    return os.path.join(hub_dir(), "models--" + repo.replace("/", "--"))


def _dir_bytes(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                st = os.lstat(os.path.join(root, f))
            except OSError:
                continue
            if not os.path.islink(os.path.join(root, f)):
                total += st.st_size
    return total


def _snapshot(repo):
    hits = sorted(glob.glob(os.path.join(_repo_dir(repo), "snapshots", "*")), key=os.path.getmtime, reverse=True)
    return hits[0] if hits else None


def local_model_info(repo):
    """{"downloaded", "size_bytes", "vision", "kind"} for a repo in the HF cache (downloaded = has a
    config.json and at least one .safetensors file, i.e. something mlx can load)."""
    snap = _snapshot(repo)
    info = {"downloaded": False, "size_bytes": 0, "vision": False, "kind": None}
    if not snap:
        return info
    cfg_path = os.path.join(snap, "config.json")
    weights = [p for p in glob.glob(os.path.join(snap, "*.safetensors")) if os.path.exists(p)]
    if not (os.path.exists(cfg_path) and weights):
        return info
    try:  # sharded weights: every file named in the index must be there (else it's a partial download)
        with open(os.path.join(snap, "model.safetensors.index.json")) as f:
            needed = set(json.load(f).get("weight_map", {}).values())
        missing = [n for n in needed if not os.path.exists(os.path.join(snap, n))]
        if missing:
            info.update(partial=True, missing_files=len(missing),
                        size_bytes=sum(os.stat(p).st_size for p in weights))
            return info
    except (OSError, ValueError, AttributeError):
        pass
    try:
        with open(cfg_path) as f:
            cfg = json.load(f)
    except (OSError, ValueError):
        cfg = {}
    info.update(downloaded=True, vision=bool(cfg.get("vision_config")),
                kind=cfg.get("model_type") or (cfg.get("text_config") or {}).get("model_type"))
    try:
        info["size_bytes"] = sum(os.stat(p).st_size for p in weights)
    except OSError:
        pass
    return info


_DTYPE_BYTES = {"F64": 8, "I64": 8, "U64": 8, "F32": 4, "I32": 4, "U32": 4, "BF16": 2, "F16": 2, "I16": 2, "U16": 2,
                "F8_E4M3": 1, "F8_E5M2": 1, "I8": 1, "U8": 1, "BOOL": 1}
_SEARCH_CACHE = {}  # url -> (time, results): the dashboard re-filters often, Hugging Face needn't see every keystroke
_SORTS = {"downloads": "downloads", "likes": "likes", "recent": "lastModified", "trending": "trendingScore"}


def _weights_bytes(entry):
    st = entry.get("safetensors") or {}
    if isinstance(st.get("totalFileSize"), int):
        return st["totalFileSize"]
    params = st.get("parameters") or {}
    total = sum(n * _DTYPE_BYTES.get(dt, 2) for dt, n in params.items() if isinstance(n, int))
    return total or None


def search_hub(query="", author="", sort="downloads", kind="any", min_gib=None, max_gib=None, limit=40, timeout=15):
    """Search Hugging Face for MLX models. Returns (results, note). Each result: id, size_bytes (None if unknown),
    vision, bits, downloads, likes, updated. Size limits are applied here (the Hub can't filter by size), so up
    to 100 matches are fetched and filtered."""
    if not HF_API:
        return [], "Hugging Face access is turned off on this server."
    params = [("filter", "mlx"), ("sort", _SORTS.get(sort, "downloads")), ("direction", "-1"), ("limit", "100")]
    for e in ("safetensors", "downloads", "likes", "pipeline_tag", "lastModified", "tags", "gated"):
        params.append(("expand[]", e))
    if query.strip():
        params.append(("search", query.strip()[:100]))
    if author.strip():
        params.append(("author", author.strip()[:60]))
    url = f"{HF_API}/api/models?" + urllib.parse.urlencode(params)
    now = time.time()
    hit = _SEARCH_CACHE.get(url)
    if hit and now - hit[0] < 300:
        raw = hit[1]
    else:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "local-llm-server"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = json.loads(r.read())
        except (urllib.error.URLError, OSError, ValueError) as e:
            return [], f"Could not reach Hugging Face: {e}"
        _SEARCH_CACHE[url] = (now, raw)
        if len(_SEARCH_CACHE) > 50:
            _SEARCH_CACHE.pop(next(iter(_SEARCH_CACHE)))
    out, unknown = [], 0
    for m in raw if isinstance(raw, list) else []:
        tags = m.get("tags") or []
        vision = m.get("pipeline_tag") in ("image-text-to-text", "image-to-text") or "vision" in tags
        if kind == "vision" and not vision:
            continue
        if kind == "text" and (vision or m.get("pipeline_tag") not in (None, "text-generation")):
            continue
        size = _weights_bytes(m)
        gib = size / 1024 ** 3 if size else None
        if (min_gib is not None or max_gib is not None) and gib is None:
            unknown += 1
            continue
        if min_gib is not None and gib < min_gib:
            continue
        if max_gib is not None and gib > max_gib:
            continue
        bits = next((t.split("-")[0] for t in tags if re.fullmatch(r"\d+(\.\d+)?-bit", t)), None)
        out.append({"id": m.get("id"), "size_bytes": size, "vision": vision, "bits": bits,
                    "task": m.get("pipeline_tag"), "downloads": m.get("downloads"), "likes": m.get("likes"),
                    "updated": (m.get("lastModified") or "")[:10], "gated": bool(m.get("gated"))})
        if len(out) >= limit:
            break
    note = f"{unknown} more matches hidden: their size isn't published (search by name to see them)." if unknown else ""
    return out, note


def remote_repo_size(repo, timeout=15):
    """Total size in bytes of a Hugging Face repo's files, or None if it can't be found out.
    Raises ValueError if the repo does not exist."""
    if not HF_API:
        return None
    url = f"{HF_API}/api/models/{repo}?blobs=true"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "mlx-proxy"}), timeout=timeout) as r:
            data = json.loads(r.read())
    except urllib.error.HTTPError as e:
        if e.code in (401, 404):
            raise ValueError(f"'{repo}' was not found on Hugging Face (or it is private/gated).")
        return None
    except (urllib.error.URLError, OSError, ValueError):
        return None
    sizes = [s.get("size") for s in data.get("siblings") or [] if isinstance(s.get("size"), int)]
    return sum(sizes) if sizes else None


class ModelCatalog:
    def __init__(self, path, config_default, aliases, python=None, downloader=None):
        self.path = path
        self.config_default = config_default
        self.aliases = aliases               # {alias (lower case): repo id}
        self.python = python or sys.executable
        self.downloader = downloader         # optional executable taking the repo id (tests)
        self.lock = threading.RLock()
        self.downloads = {}                  # repo -> {"state", "started", "total", "error", "proc"}
        self.state = {"default": None, "disabled": [], "added": {}}
        try:
            with open(path) as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                self.state.update({k: loaded[k] for k in ("default", "disabled", "added") if k in loaded})
        except (OSError, ValueError):
            pass

    def _save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.state, f, indent=2)
        os.replace(tmp, self.path)

    # -------------------------------------------------------------- queries
    def default(self):
        with self.lock:
            return self.state.get("default") or self.config_default

    def is_enabled(self, repo):
        with self.lock:
            return repo not in self.state["disabled"]

    def known_repos(self):
        """Everything worth listing: downloaded models, models added here, alias targets, the default."""
        repos = set(self.aliases.values()) | {self.default()} | set(self.state["added"]) | set(self.downloads)
        for d in glob.glob(os.path.join(hub_dir(), "models--*--*")):
            name = os.path.basename(d)[len("models--"):]
            if "--" in name:
                repo = name.replace("--", "/", 1)
                li = local_model_info(repo)
                if li["downloaded"] or li.get("partial"):
                    repos.add(repo)
        return sorted(r for r in repos if r)

    def list(self):
        with self.lock:
            default, disabled = self.default(), set(self.state["disabled"])
            downloads = {k: dict(v) for k, v in self.downloads.items()}
        out = []
        for repo in self.known_repos():
            info = local_model_info(repo)
            dl = downloads.get(repo)
            entry = {"id": repo, "default": repo == default, "enabled": repo not in disabled,
                     "aliases": sorted(a for a, r in self.aliases.items() if r == repo), **info}
            if dl:
                entry["download"] = {"state": dl["state"], "error": dl.get("error"), "total_bytes": dl.get("total"),
                                     "done_bytes": _dir_bytes(_repo_dir(repo)) if dl["state"] == "downloading" else None,
                                     "seconds": int((dl.get("ended") or time.time()) - dl["started"])}
            out.append(entry)
        return out

    def downloading(self):
        with self.lock:
            return [r for r, d in self.downloads.items() if d["state"] == "downloading"]

    # -------------------------------------------------------------- changes
    def set_default(self, repo):
        if not local_model_info(repo)["downloaded"]:
            raise ValueError(f"'{repo}' is not downloaded yet; download it first.")
        with self.lock:
            self.state["default"] = repo
            if repo in self.state["disabled"]:
                self.state["disabled"].remove(repo)
            self._save()

    def set_enabled(self, repo, enabled):
        with self.lock:
            if not enabled and repo == self.default():
                raise ValueError(f"'{repo}' is the default model; choose another default before disabling it.")
            disabled = set(self.state["disabled"])
            (disabled.discard if enabled else disabled.add)(repo)
            self.state["disabled"] = sorted(disabled)
            self._save()

    def delete(self, repo):
        """Remove a model's files from the HF cache (the caller checks it isn't loaded)."""
        with self.lock:
            if repo == self.default():
                raise ValueError(f"'{repo}' is the default model; choose another default before deleting it.")
            if repo in self.downloading():
                raise ValueError(f"'{repo}' is still downloading.")
            self.state["added"].pop(repo, None)
            self.downloads.pop(repo, None)
            self._save()
        d = _repo_dir(repo)
        freed = _dir_bytes(d) if os.path.isdir(d) else 0
        shutil.rmtree(d, ignore_errors=True)
        return freed

    def start_download(self, repo, total=None, on_done=None):
        """Download in the background (resumes a partial download). Returns immediately."""
        if not REPO_RE.match(repo or ""):
            raise ValueError("Use the Hugging Face name, like 'mlx-community/Qwen3.8-27B-8bit'.")
        with self.lock:
            if repo in self.downloading():
                raise ValueError(f"'{repo}' is already downloading.")
            self.downloads[repo] = {"state": "downloading", "started": time.time(), "total": total}
            self.state["added"][repo] = int(time.time())
            self._save()
        threading.Thread(target=self._download, args=(repo, on_done), daemon=True).start()

    def _download(self, repo, on_done):
        cmd = [self.downloader, repo] if self.downloader else [self.python, "-c", _DOWNLOAD_SCRIPT, repo]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=24 * 3600)
            ok = proc.returncode == 0 and local_model_info(repo)["downloaded"]
            err = None if ok else ((proc.stderr or proc.stdout or "").strip().splitlines() or ["download failed"])[-1][:300]
            if proc.returncode == 0 and not ok:
                err = "downloaded, but it has no config.json + .safetensors weights, so MLX can't load it"
        except (OSError, subprocess.SubprocessError) as e:
            ok, err = False, str(e)
        with self.lock:
            self.downloads[repo].update(state="done" if ok else "error", error=err, ended=time.time())
        if on_done:
            on_done(repo, ok, err)
