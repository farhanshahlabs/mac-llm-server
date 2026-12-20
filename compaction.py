"""Automatic context compaction for chat requests that would not fit the model's context window.

Pure logic (no HTTP, no processes), Python 3.9 compatible.

Agents resend the whole conversation every turn, so a long overnight job eventually outgrows the
context window. Instead of failing, the server shortens the conversation before the model sees it:

- The leading system message(s) and the first user message (the task) are always kept.
- The oldest messages after them are replaced by ONE note that says what happened and lists, briefly,
  what was removed (the user's later instructions, the tools that were called, the start of each
  reply), so the model knows what it already did and can re-read anything it needs.
- The most recent messages are kept word for word. Tool calls and their results are never split.
- Compaction starts when the prompt passes `trigger` x the context limit and cuts it down to `target` x
  the limit, so there is room to grow again before the next compaction.

The cut is remembered per conversation and re-applied identically on the following turns, so the
compacted prompt keeps the same beginning and the model server's prefix cache can reuse it (no full
re-read of the conversation every turn). Only when the conversation outgrows the limit again is a
new, later cut made.
"""

import hashlib
import json
import threading
from collections import OrderedDict

import mlx_profile

NOTE_MARK = "[Context compacted by the server"
USER_LINE_CHARS = 600       # a user's later instruction: keep most of it
ASSISTANT_LINE_CHARS = 200
TOOL_ARGS_CHARS = 160
TOOL_RESULT_CHARS = 120
DIGEST_SHARE = 0.06         # the outline may use this share of the context limit...
DIGEST_MAX_TOKENS = 6000    # ...but never more than this
TRUNCATE_MIN_CHARS = 2000


def _hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _text_of(content):
    """Plain text of a message content (string or list of parts); images become [image]."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for p in content:
            if isinstance(p, dict):
                if p.get("type") in mlx_profile.IMAGE_PART_TYPES:
                    out.append("[image]")
                elif isinstance(p.get("text"), str):
                    out.append(p["text"])
            elif isinstance(p, str):
                out.append(p)
        return "\n".join(out)
    return "" if content is None else str(content)


def _one_line(text, limit):
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _msg_tokens(m):
    return mlx_profile.estimate_prompt_tokens({"messages": [m]}) - 64


def _base_tokens(body):
    """Tokens of everything except the messages (tool definitions etc.)."""
    rest = {k: v for k, v in body.items() if k != "messages"}
    return mlx_profile.estimate_prompt_tokens(rest)


def head_end(messages):
    """Index just past the protected head: leading system messages + the first user message."""
    i = 0
    while i < len(messages) and isinstance(messages[i], dict) and messages[i].get("role") in ("system", "developer"):
        i += 1
    if i < len(messages) and isinstance(messages[i], dict) and messages[i].get("role") == "user":
        i += 1
    return i


def _valid_cut(messages, k):
    """A cut may not start the kept part with a tool result (its call would be gone)."""
    return k < len(messages) and isinstance(messages[k], dict) and messages[k].get("role") != "tool"


def digest(removed, max_tokens):
    """Short outline of removed messages. Deterministic."""
    lines = []
    for m in removed:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        text = _text_of(m.get("content"))
        if role == "user":
            if text.strip():
                lines.append((True, "- user: " + _one_line(text, USER_LINE_CHARS)))
        elif role == "assistant":
            if text.strip():
                lines.append((False, "- assistant: " + _one_line(text, ASSISTANT_LINE_CHARS)))
            for call in m.get("tool_calls") or []:
                fn = (call or {}).get("function") or {}
                args = fn.get("arguments")
                if not isinstance(args, str):
                    args = json.dumps(args, ensure_ascii=False)
                lines.append((False, f"- called {fn.get('name', '?')}({_one_line(args, TOOL_ARGS_CHARS)})"))
        elif role == "tool":
            if text.strip():
                lines.append((False, "  -> " + _one_line(text, TOOL_RESULT_CHARS)))
    budget_chars = int(max_tokens * mlx_profile.CHARS_PER_TOKEN)
    total = sum(len(t) + 1 for _, t in lines)
    dropped = 0
    # Over budget: drop the oldest non-user lines first (the user's instructions matter most).
    i = 0
    while total > budget_chars and i < len(lines):
        if not lines[i][0]:
            total -= len(lines[i][1]) + 1
            lines.pop(i)
            dropped += 1
        else:
            i += 1
    while total > budget_chars and lines:
        total -= len(lines[0][1]) + 1
        lines.pop(0)
        dropped += 1
    out = [t for _, t in lines]
    if dropped:
        out.insert(0, f"- ({dropped} older steps not listed)")
    return "\n".join(out)


def note_message(removed, removed_tokens, limit):
    max_tokens = int(min(DIGEST_MAX_TOKENS, limit * DIGEST_SHARE))
    outline = digest(removed, max_tokens)
    text = (f"{NOTE_MARK}: {len(removed)} earlier messages (about {removed_tokens} tokens) were removed so the "
            f"conversation fits this model's context window of {limit} tokens. The original request is above; "
            f"the most recent messages follow, unchanged. Outline of what was removed:\n{outline}\n"
            f"If you need details from the removed part, re-read the files or re-run the commands. "
            f"Do not mention this note; just continue the task.]")
    return {"role": "user", "content": text}


def apply_cut(messages, k, limit):
    """messages[:head] + note(messages[head:k]) + messages[k:]. Deterministic for the same input."""
    h = head_end(messages)
    removed = messages[h:k]
    if not removed:
        return list(messages)
    removed_tokens = sum(_msg_tokens(m) for m in removed)
    return list(messages[:h]) + [note_message(removed, removed_tokens, limit)] + list(messages[k:])


def _truncate_text(text, keep_chars):
    if len(text) <= keep_chars:
        return text
    head = int(keep_chars * 0.6)
    tail = keep_chars - head
    cut = len(text) - head - tail
    return text[:head] + f"\n[... {cut} characters removed by the server to fit the context window ...]\n" + text[-tail:]


def shrink_large_messages(messages, protected, base, target):
    """Last resort: shorten the largest message contents (middle cut) and drop images from all but
    the last message, until the estimate fits `target`. Returns (messages, changed)."""
    msgs = [dict(m) if isinstance(m, dict) else m for m in messages]
    changed = False
    last = len(msgs) - 1
    for i, m in enumerate(msgs):
        if i == last or i in protected or not isinstance(m, dict) or not isinstance(m.get("content"), list):
            continue
        parts = m["content"]
        if any(isinstance(p, dict) and p.get("type") in mlx_profile.IMAGE_PART_TYPES for p in parts):
            m["content"] = [p if not (isinstance(p, dict) and p.get("type") in mlx_profile.IMAGE_PART_TYPES)
                            else {"type": "text", "text": "[image removed by the server to fit the context window]"}
                            for p in parts]
            changed = True
    for _ in range(64):
        total = base + sum(_msg_tokens(m) for m in msgs)
        if total <= target:
            break
        sizes = [(len(_text_of(m.get("content"))), i) for i, m in enumerate(msgs)
                 if isinstance(m, dict) and i not in protected and m.get("role") != "system"]
        sizes = [s for s in sizes if s[0] > TRUNCATE_MIN_CHARS]
        if not sizes:
            break
        size, i = max(sizes)
        excess_chars = int((total - target) * mlx_profile.CHARS_PER_TOKEN) + 200
        keep = max(TRUNCATE_MIN_CHARS, min(size // 2, size - excess_chars))
        msgs[i] = dict(msgs[i], content=_truncate_text(_text_of(msgs[i].get("content")), keep))
        changed = True
    return msgs, changed


class Compactor:
    """Decides when and where to cut, and remembers cuts so later turns reuse the same prefix."""

    def __init__(self, trigger=0.85, target=0.55, min_reply=4096, memory=64):
        self.trigger = trigger
        self.target = target
        self.min_reply = min_reply
        self.memo = OrderedDict()   # head hash -> {"k": cut index, "prefix": hash of messages[:k]}
        self.lock = threading.Lock()
        self.memory = memory

    def _remember(self, key, k, prefix_hash):
        with self.lock:
            self.memo[key] = {"k": k, "prefix": prefix_hash}
            self.memo.move_to_end(key)
            while len(self.memo) > self.memory:
                self.memo.popitem(last=False)

    def _recall(self, key):
        with self.lock:
            entry = self.memo.get(key)
            if entry:
                self.memo.move_to_end(key)
            return entry

    def limits(self, limit, soft_limit=None):
        high = min(int(limit * self.trigger), limit - self.min_reply)
        target = int(limit * self.target)
        if soft_limit and soft_limit < high:
            # Keep the conversation where the model server can still reuse it between turns.
            high = int(soft_limit)
            target = min(target, int(soft_limit * self.target / self.trigger))
        return max(1024, high), max(512, target)

    def compact(self, body, limit, ratio=1.0, force_target=None, soft_limit=None):
        """Shorten body["messages"] if needed. Returns None (nothing to do) or
        {"messages", "removed", "before", "after", "reused", "truncated"} (token counts are calibrated estimates).
        force_target: compact down to this many tokens even if the trigger wasn't reached.
        soft_limit: compact once the prompt passes this many tokens (below the hard limit), e.g. the
        longest conversation the prefix cache can reuse."""
        messages = body.get("messages")
        if not isinstance(messages, list) or len(messages) < 2:
            return None
        ratio = ratio or 1.0
        before = int(mlx_profile.estimate_prompt_tokens(body) * ratio)
        high, target = self.limits(limit, soft_limit)
        if force_target:
            target = min(target, int(force_target))
        h = head_end(messages)
        key = _hash(messages[:h] or messages[:1])
        base = _base_tokens(body)

        def estimate(msgs):
            return int(mlx_profile.estimate_prompt_tokens(dict(body, messages=msgs)) * ratio)

        # 1. Re-apply the cut made on an earlier turn of this conversation (same prefix => cache reuse).
        entry = self._recall(key)
        if entry and not force_target and entry["k"] < len(messages) \
                and _hash(messages[:entry["k"]]) == entry["prefix"]:
            out = apply_cut(messages, entry["k"], limit)
            after = estimate(out)
            if after <= high:
                return {"messages": out, "removed": entry["k"] - h, "before": before, "after": after,
                        "reused": True, "truncated": False}
        elif before <= high and not force_target:
            return None

        # 2. Find the earliest cut that brings the prompt down to the target.
        sizes = [_msg_tokens(m) for m in messages]
        fixed = base + sum(sizes[:h]) + 300   # + the note's own text
        digest_tokens = int(min(DIGEST_MAX_TOKENS, limit * DIGEST_SHARE))
        cuts = []                              # (k, estimated tokens after cutting at k)
        tail = sum(sizes[h:])
        for k in range(h + 1, len(messages)):
            tail -= sizes[k - 1]
            if _valid_cut(messages, k):
                cuts.append((k, int((fixed + digest_tokens + tail) * ratio)))
        hard_high, hard_target = self.limits(limit)
        soft = high < hard_high and not force_target
        if soft and (not cuts or cuts[-1][1] > high):
            # The recent messages alone are past the soft limit: dropping history wouldn't make the
            # conversation reusable, so only the real context limit applies.
            if before <= hard_high:
                return None
            high, target, soft = hard_high, hard_target, False
        best = next((k for k, est in cuts if est <= target), cuts[-1][0] if cuts else None)
        if best is None:
            out, removed = list(messages), 0
        else:
            out, removed = apply_cut(messages, best, limit), best - h
        after = estimate(out)
        truncated = False
        # Shorten messages only when the conversation doesn't fit the real context limit.
        if after > (hard_high if soft else target):
            target = hard_target if soft else target
            # 3. Even the most recent messages alone are too big: shorten the largest ones.
            out, truncated = shrink_large_messages(out, set(), base, int(target / ratio))
            after = estimate(out)
        if not removed and not truncated:
            return None
        if best is not None and not truncated:
            self._remember(key, best, _hash(messages[:best]))
        return {"messages": out, "removed": removed, "before": before, "after": after,
                "reused": False, "truncated": truncated}
