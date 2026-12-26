"""Hardware/model-aware memory budgeting for mlx_lm.server, plus crash-adaptive limits.

Pure logic (no HTTP, no process management) so it can be unit-tested. Python 3.9 compatible.

Why this exists: on Apple Silicon the GPU can only use a fixed share of unified memory
(`max_recommended_working_set_size`). Model weights, the KV cache of the running request, the
server's prompt cache and prefill scratch space must all fit in it. If they don't, Metal raises
"Insufficient Memory" and the generation thread dies. This module works out, for the machine and
model at hand, how much context / prompt cache is safe, and shrinks those limits after a crash.
"""

import glob
import json
import os
import re
import subprocess
import threading
import time

GiB = 1024 ** 3
MiB = 1024 ** 2

# Fractions of the memory left after weights + headroom.
CONTEXT_SHARE = 0.50   # KV cache of the active request (prompt + generated tokens)
CACHE_SHARE = 0.30     # server prompt cache (reuse across conversation turns)
# remaining 0.20 is reserved for prefill scratch space / fragmentation

MIN_SAFETY = 0.35
SAFETY_DROP_ON_OOM = 0.8
SAFETY_RECOVER_STEP = 0.05
SAFETY_RECOVER_AFTER_SECONDS = 24 * 3600
CHARS_PER_TOKEN = 3.3  # deliberately low (=> over-estimates tokens) so we err on the safe side
TOKEN_RATIO_MIN, TOKEN_RATIO_MAX = 0.6, 2.5  # bounds for the learned real/estimated token ratio
TOKEN_RATIO_MARGIN = 1.03                    # applied on top of the learned ratio
TOKEN_RATIO_MIN_SAMPLE = 2000                # ignore small prompts (chat-template overhead dominates)

# Signatures in mlx_lm.server output that mean the generation thread / Metal died.
FATAL_LOG_PATTERNS = [
    re.compile(r"Exception in thread .*_generate"),
    re.compile(r"\[METAL\]"),
    re.compile(r"kIOGPUCommandBuffer"),
    re.compile(r"Insufficient Memory"),
]
OOM_LOG_PATTERNS = [
    re.compile(r"Insufficient Memory"),
    re.compile(r"kIOGPUCommandBufferCallbackErrorOutOfMemory"),
    re.compile(r"out of memory", re.I),
    re.compile(r"MemoryError"),
]


def is_fatal_log_text(text):
    return any(p.search(text) for p in FATAL_LOG_PATTERNS)


def is_oom_log_text(text):
    return any(p.search(text) for p in OOM_LOG_PATTERNS)


# ------------------------------------------------------------------ hardware detection
def detect_hardware(mlx_python=None, timeout=60):
    """Return {"total_ram": bytes, "gpu_limit": bytes, "source": str}.

    Asks MLX itself for the GPU working-set limit (run in the mlx venv's Python so the proxy
    stays dependency-free). Falls back to a conservative share of RAM if that fails."""
    total = 0
    try:
        total = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], timeout=5).decode().strip())
    except Exception:
        pass
    if mlx_python and os.path.exists(mlx_python):
        code = (
            "import json, mlx.core as mx\n"
            "f = getattr(mx, 'device_info', None) or mx.metal.device_info\n"
            "i = f()\n"
            "print(json.dumps({'gpu': int(i['max_recommended_working_set_size']), 'ram': int(i['memory_size'])}))\n"
        )
        try:
            out = subprocess.check_output([mlx_python, "-c", code], timeout=timeout, stderr=subprocess.DEVNULL)
            info = json.loads(out.decode().strip().splitlines()[-1])
            return {"total_ram": info["ram"] or total, "gpu_limit": info["gpu"], "source": "mlx"}
        except Exception:
            pass
    if total:
        share = 0.66 if total <= 36 * GiB else 0.75
        return {"total_ram": total, "gpu_limit": int(total * share), "source": "estimate"}
    return {"total_ram": 16 * GiB, "gpu_limit": int(10.5 * GiB), "source": "default"}


# -------------------------------------------------------------------- model inspection
def find_model_dir(model_id):
    if os.path.isdir(model_id):
        return model_id
    hub = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
    pattern = os.path.join(hub, "models--" + model_id.replace("/", "--"), "snapshots", "*")
    hits = sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True)
    return hits[0] if hits else None


def kv_bytes_per_token(cfg):
    """KV-cache bytes per token (bf16/fp16). Hybrid models only keep KV on full-attention layers."""
    t = cfg.get("text_config") or cfg
    layers = int(t.get("num_hidden_layers") or t.get("n_layer") or 32)
    kv_heads = int(t.get("num_key_value_heads") or t.get("num_attention_heads") or 8)
    heads = int(t.get("num_attention_heads") or kv_heads)
    head_dim = int(t.get("head_dim") or (int(t.get("hidden_size") or 4096) // heads))
    layer_types = t.get("layer_types")
    if isinstance(layer_types, list) and layer_types:
        attn_layers = sum(1 for x in layer_types if "full" in str(x) or str(x) == "attention")
    elif t.get("full_attention_interval"):
        attn_layers = layers // int(t["full_attention_interval"])
    else:
        attn_layers = layers
    return 2 * attn_layers * kv_heads * head_dim * 2  # K and V, 2 bytes each


def _guess_weights_from_name(model_id, gpu_limit):
    m = re.search(r"(\d+(?:\.\d+)?)\s*[bB]\b", model_id)
    bits = 4 if re.search(r"4\s*-?bit|q4", model_id, re.I) else 8 if re.search(r"8\s*-?bit|q8", model_id, re.I) else 16
    if m:
        return int(float(m.group(1)) * 1e9 * bits / 8 * 1.08)
    return int(gpu_limit * 0.5)


def inspect_model(model_id, gpu_limit=0):
    """Return {"weights_bytes", "kv_bytes_per_token", "max_context", "source"}."""
    d = find_model_dir(model_id)
    info = {"weights_bytes": 0, "kv_bytes_per_token": 128 * 1024, "max_context": 32768, "source": "guess"}
    if d:
        try:
            info["weights_bytes"] = sum(os.stat(p).st_size for p in glob.glob(os.path.join(d, "*.safetensors")))
            with open(os.path.join(d, "config.json")) as f:
                cfg = json.load(f)
            t = cfg.get("text_config") or cfg
            info["kv_bytes_per_token"] = kv_bytes_per_token(cfg)
            info["max_context"] = int(t.get("max_position_embeddings") or 32768)
            info["source"] = "config"
        except (OSError, ValueError, KeyError, TypeError):
            pass
    if not info["weights_bytes"]:
        info["weights_bytes"] = _guess_weights_from_name(model_id, gpu_limit)
    return info


def model_type(model_id):
    """The architecture name in the model's config.json ("qwen4_moe", "llama", ...), or None."""
    d = find_model_dir(model_id)
    if not d:
        return None
    try:
        with open(os.path.join(d, "config.json")) as f:
            return json.load(f).get("model_type") or None
    except (OSError, ValueError, AttributeError):
        return None


def is_vision_model(model_id):
    """True if the model ships a vision encoder (config.json has a vision_config)."""
    d = find_model_dir(model_id)
    if not d:
        return False
    try:
        with open(os.path.join(d, "config.json")) as f:
            return bool(json.load(f).get("vision_config"))
    except (OSError, ValueError, AttributeError):
        return False


_SAMPLING_FLAGS = (("temperature", "--temp"), ("top_p", "--top-p"), ("top_k", "--top-k"), ("min_p", "--min-p"))


def read_generation_values(model_id):
    """The model's own recommended sampling settings (generation_config.json) as request fields,
    e.g. {"temperature": 1.0, "top_p": 0.95, "top_k": 20}. Empty if none or greedy is requested."""
    d = find_model_dir(model_id)
    if not d:
        return {}
    try:
        with open(os.path.join(d, "generation_config.json")) as f:
            g = json.load(f)
    except (OSError, ValueError):
        return {}
    if g.get("do_sample") is False:
        return {}  # the vendor asks for greedy decoding: leave the server default alone
    out = {}
    for key, _ in _SAMPLING_FLAGS:
        v = g.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
            out[key] = int(v) if key == "top_k" else float(v)
    return out


def read_generation_defaults(model_id):
    """The model's own recommended sampling settings (generation_config.json), as mlx_lm.server flags.

    mlx_lm.server ignores that file and decodes greedily (temperature 0) unless told otherwise. For
    "thinking" models greedy decoding is a classic cause of endless repetition loops, so the proxy
    passes the vendor's values. Returns e.g. {"--temp": "1.0", "--top-p": "0.95", "--top-k": "20"}."""
    values = read_generation_values(model_id)
    return {flag: (str(values[key]) if key == "top_k" else repr(values[key]))
            for key, flag in _SAMPLING_FLAGS if key in values}


# ---------------------------------------------------------------------- budgeting
# mlx_vlm.server's prefix cache (APC) admits a prompt only if TWICE its KV cache fits next to the
# model and a fixed reserve (it budgets for the cache being copied while it grows). Measured on an
# M5 Pro 64 GB, Qwen3.8-27B 8-bit + MTP drafter: 145,655 tokens admitted, 154,995 refused.
APC_PREFILL_FACTOR = 2
APC_RESERVE_BYTES = 3 * GiB      # passed to mlx_vlm as APC_MEMORY_RESERVE_GB (its default is 10% of GPU memory)
APC_MARGIN_BYTES = int(1.5 * GiB)  # Python, activations, Metal buffers next to weights + KV
# Reusing a cached conversation on a hybrid model (Qwen3.5+: linear-attention layers keep a running
# state) restores a full snapshot: the snapshot, its copy and the 2x prefill reserve must all fit
# (about 4x the KV cache), or mlx_vlm evicts the snapshot and re-reads the whole conversation.
APC_REUSE_FACTOR = 5  # measured: every turn reused at 62k, not at 70k (8-bit Qwen3.8-27B, 64 GB)


PREFILL_TOKEN_PAIRS = 128 * 1024 * 1024  # most (prefill chunk x context limit) allowed: 512 x 256k


def kv_bits_factor(kv_bits):
    """KV-cache size relative to fp16 when quantized to `kv_bits` (group 64: scale + bias per group)."""
    try:
        bits = float(kv_bits or 0)
    except (TypeError, ValueError):
        bits = 0
    if bits <= 0 or bits >= 16:
        return 1.0
    return min(1.0, (bits + 0.5) / 16.0)


def compute_profile(hw, model, safety=1.0, apc=False, kv_bits=0, extra_bytes=0, apc_reserve=None):
    """Turn hardware + model facts into safe server settings.

    apc=True: the model runs on mlx_vlm.server with its prefix cache, whose admission rule (2x the
    prompt's KV cache must fit) sets the context limit. kv_bits: KV-cache quantization (0 = off).
    extra_bytes: memory loaded next to the weights (e.g. a speculative-decoding drafter).

    Returns a dict with: max_context_tokens, prompt_cache_bytes, prefill_step_size,
    default_max_tokens, usable_bytes, fits (False if the model barely fits at all)."""
    gpu = hw["gpu_limit"]
    weights = model["weights_bytes"] + int(extra_bytes or 0)
    kv = max(int(model["kv_bytes_per_token"] * kv_bits_factor(kv_bits)), 1)
    if apc:
        reserve = APC_RESERVE_BYTES if apc_reserve is None else int(apc_reserve)
        free = gpu - weights - reserve - max(APC_MARGIN_BYTES, int(0.03 * gpu))
        fits = free > 1 * GiB
        usable = int(max(free, 0) * safety)
        ctx = int(min(model["max_context"], usable // (APC_PREFILL_FACTOR * kv)))
        # The cache must hold a whole long conversation or it is never reused (every turn re-reads
        # everything). It is evicted on demand when a new prompt needs the room.
        cache = int(min(max(ctx * kv * 1.15, 256 * MiB), usable))
        reuse = int(min(ctx, usable // (APC_REUSE_FACTOR * kv)))
    else:
        headroom = max(3 * GiB, int(0.08 * gpu))  # OS, Python, Metal buffers, fragmentation
        free = gpu - weights - headroom
        fits = free > 1 * GiB
        usable = int(max(free, 0) * safety)
        ctx = int(min(model["max_context"], (usable * CONTEXT_SHARE) // kv))
        cache = int(min(max(usable * CACHE_SHARE, 256 * MiB), 16 * GiB))
        reuse = 0
    ctx = max(2048, (ctx // 1024) * 1024)
    prefill = 512 if usable < 8 * GiB else 1024 if usable < 16 * GiB else 2048
    # Long contexts need smaller prompt chunks: working memory per chunk grows with chunk x context. Measured on an
    # M5 Pro 64 GB, Qwen4-35B-A3B 6-bit, 230k-token prompt: chunk 2048 ran the GPU out of memory, 512 worked
    # (and cost only ~4% reading speed at 120k).
    while prefill > 256 and prefill * ctx > PREFILL_TOKEN_PAIRS:
        prefill //= 2
    return {
        "max_context_tokens": ctx,
        "prompt_cache_bytes": cache,
        "prefill_step_size": prefill,
        "default_max_tokens": int(min(32768, max(1024, ctx // 2))),
        "usable_bytes": usable,
        "fits": fits,
        "safety": round(safety, 3),
        "apc": bool(apc),
        "reuse_context_tokens": max(0, (reuse // 1024) * 1024),
        "kv_bits": float(kv_bits or 0),
        "apc_reserve_bytes": (APC_RESERVE_BYTES if apc_reserve is None else int(apc_reserve)) if apc else 0,
    }


# ----------------------------------------------------------------------- images
IMAGE_PART_TYPES = ("image_url", "input_image", "image")
VISION_MAX_PIXELS = int(os.environ.get("LLM_SERVER_VISION_MAX_PIXELS") or 4194304)  # 2048 x 2048
PIXELS_PER_IMAGE_TOKEN = 32 * 32  # Qwen-style encoders: 16 px patches, 2 x 2 merged into one token
IMAGE_TOKEN_OVERHEAD = 16         # vision start/end markers and rounding


def _is_image_part(part):
    return isinstance(part, dict) and part.get("type") in IMAGE_PART_TYPES


def count_images(body):
    """Number of image content parts in an OpenAI-style chat body."""
    n = 0
    for m in (body.get("messages") or []) if isinstance(body, dict) else []:
        content = m.get("content") if isinstance(m, dict) else None
        if isinstance(content, list):
            n += sum(1 for p in content if _is_image_part(p))
    return n


def image_size(url):
    """(width, height) of a base64 data-URL image (PNG, JPEG, GIF, WebP), read from its header only.
    None for http(s) URLs or anything unrecognised."""
    if not isinstance(url, str) or not url.startswith("data:") or "," not in url:
        return None
    import base64
    b64 = url.split(",", 1)[1][:262144]  # the header is near the start; JPEG SOF can follow big EXIF blocks
    b64 = b64[: len(b64) - len(b64) % 4]
    try:
        data = base64.b64decode(b64)
    except (ValueError, TypeError):
        return None
    if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 24:
        return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    if data[:6] in (b"GIF87a", b"GIF89a") and len(data) >= 10:
        return int.from_bytes(data[6:8], "little"), int.from_bytes(data[8:10], "little")
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP" and len(data) >= 30:
        kind = data[12:16]
        if kind == b"VP8X":
            return 1 + int.from_bytes(data[24:27], "little"), 1 + int.from_bytes(data[27:30], "little")
        if kind == b"VP8 " and len(data) >= 30:
            return int.from_bytes(data[26:28], "little") & 0x3FFF, int.from_bytes(data[28:30], "little") & 0x3FFF
        if kind == b"VP8L" and len(data) >= 25:
            bits = int.from_bytes(data[21:25], "little")
            return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
    if data[:2] == b"\xff\xd8":
        i = 2
        while i + 9 < len(data):
            if data[i] != 0xFF:
                i += 1
                continue
            marker = data[i + 1]
            if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
                i += 2
                continue
            seg = int.from_bytes(data[i + 2:i + 4], "big")
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                return int.from_bytes(data[i + 7:i + 9], "big"), int.from_bytes(data[i + 5:i + 7], "big")
            i += 2 + seg
    return None


def image_tokens(part, max_pixels=None):
    """Tokens an image part will take in the prompt. Unknown sizes (remote URLs, odd formats) are
    assumed to be as large as allowed, to stay on the safe side."""
    max_pixels = max_pixels or VISION_MAX_PIXELS
    url = part.get("image_url", part.get("image"))
    if isinstance(url, dict):
        url = url.get("url")
    size = image_size(url)
    pixels = min(size[0] * size[1], max_pixels) if size else max_pixels
    return -(-pixels // PIXELS_PER_IMAGE_TOKEN) + IMAGE_TOKEN_OVERHEAD


def estimate_prompt_tokens(body, max_pixels=None):
    """Cheap, conservative token estimate for an OpenAI-style chat/completions body. Images count by
    their pixel size (as the vision encoder sees them), not by the length of their base64 text."""
    image_toks = 0
    try:
        parts = []
        for key in ("messages", "prompt", "tools", "functions"):
            if key not in body:
                continue
            value = body[key]
            if key == "messages" and isinstance(value, list):
                stripped = []
                for m in value:
                    content = m.get("content") if isinstance(m, dict) else None
                    if isinstance(content, list) and any(_is_image_part(p) for p in content):
                        image_toks += sum(image_tokens(p, max_pixels) for p in content if _is_image_part(p))
                        m = dict(m, content=[p for p in content if not _is_image_part(p)])
                    stripped.append(m)
                value = stripped
            parts.append(json.dumps(value, ensure_ascii=False))
        chars = sum(len(p) for p in parts)
    except (TypeError, ValueError, AttributeError):
        chars = 0
    return int(chars / CHARS_PER_TOKEN) + image_toks + 64


def context_exceeded_message(limit, tokens):
    """Worded like OpenAI's own error, which agent frameworks recognise as "compact and retry"."""
    return (f"This model's maximum context length is {limit} tokens. However, your messages resulted in "
            f"about {tokens} tokens. Please reduce the length of the messages (compact or summarize the "
            f"conversation) and retry.")


def clamp_request(body, profile, ratio=1.0):
    """Apply the context budget to a request body (mutates `body`).

    ratio: measured real-tokens / estimate for this model (see TokenCalibration).
    Returns (ok, info). When not ok, info is an error message for the client. Otherwise info is
    {"prompt_tokens_est", "max_tokens"}."""
    limit = profile["max_context_tokens"]
    est = int(estimate_prompt_tokens(body) * ratio)
    if est >= limit - 256:
        return False, context_exceeded_message(limit, est)
    room = limit - est
    asked = body.get("max_tokens") or body.get("max_completion_tokens") or profile["default_max_tokens"]
    try:
        asked = int(asked)
    except (TypeError, ValueError):
        asked = profile["default_max_tokens"]
    allowed = max(1, min(asked, room))  # room >= 256 here; never inflate what the client asked for
    body["max_tokens"] = allowed
    if "max_completion_tokens" in body:
        body["max_completion_tokens"] = allowed
    return True, {"prompt_tokens_est": est, "max_tokens": allowed}


# ------------------------------------------------------------ crash-adaptive state
class AdaptiveState:
    """Persisted 'safety factor' that shrinks after out-of-memory crashes and slowly recovers."""

    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        self.data = {"safety": 1.0, "last_crash": 0.0, "last_raise": 0.0, "crashes": []}
        try:
            with open(path) as f:
                self.data.update(json.load(f))
        except (OSError, ValueError):
            pass

    @property
    def safety(self):
        return float(self.data["safety"])

    def _save(self):
        tmp = self.path + ".tmp"
        try:
            with open(tmp, "w") as f:
                json.dump(self.data, f, indent=2)
            os.replace(tmp, self.path)
        except OSError:
            pass

    def record_crash(self, oom, reason="", now=None):
        """Note a crash. OOM crashes shrink the safety factor. Returns the new factor."""
        now = now or time.time()
        with self.lock:
            self.data["last_crash"] = now
            self.data["crashes"] = (self.data["crashes"] + [{"ts": int(now), "oom": bool(oom), "reason": reason[:200]}])[-50:]
            if oom:
                self.data["safety"] = max(MIN_SAFETY, round(self.safety * SAFETY_DROP_ON_OOM, 3))
            self._save()
            return self.safety

    def degrade(self, factor=0.85, now=None):
        """Shrink without a recorded OOM (e.g. the model keeps failing to start)."""
        now = now or time.time()
        with self.lock:
            self.data["last_crash"] = now
            self.data["safety"] = max(MIN_SAFETY, round(self.safety * factor, 3))
            self._save()
            return self.safety

    # The cheap character-based estimate can be well off for some content (code, JSON, other languages,
    # long tool definitions expanded by the chat template): one agent conversation estimated at 132k
    # tokens was really 155k. Learn the real ratio per model from the token counts the model reports.
    def token_ratio(self, model):
        r = (self.data.get("token_ratio") or {}).get(model)
        return float(r) * TOKEN_RATIO_MARGIN if r else 1.0

    def observe_tokens(self, model, estimate, actual):
        """Feed one (estimate, real prompt_tokens) pair. Rises at once, falls slowly (stay on the safe side)."""
        try:
            estimate, actual = int(estimate), int(actual)
        except (TypeError, ValueError):
            return
        if estimate < TOKEN_RATIO_MIN_SAMPLE or actual <= 0:
            return
        seen = min(TOKEN_RATIO_MAX, max(TOKEN_RATIO_MIN, actual / estimate))
        with self.lock:
            ratios = dict(self.data.get("token_ratio") or {})
            old = ratios.get(model)
            new = seen if old is None or seen > old else old + (seen - old) * 0.2
            if old is not None and abs(new - old) < 0.005:
                return
            ratios[model] = round(new, 4)
            self.data["token_ratio"] = ratios
            self._save()

    def maybe_recover(self, now=None):
        """After a day without crashes, raise the factor one notch. Returns True if it changed."""
        now = now or time.time()
        with self.lock:
            if self.safety >= 1.0:
                return False
            quiet_since = max(self.data["last_crash"], self.data["last_raise"])
            if now - quiet_since < SAFETY_RECOVER_AFTER_SECONDS:
                return False
            self.data["safety"] = min(1.0, round(self.safety + SAFETY_RECOVER_STEP, 3))
            self.data["last_raise"] = now
            self._save()
            return True
