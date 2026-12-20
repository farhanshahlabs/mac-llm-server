"""Keeps a reply inside its max_tokens instead of letting it be cut off mid-thought.

A thinking model can spend its whole output budget deliberating (e.g. working out arithmetic by hand)
and stop at max_tokens before it has written an answer; clients then report "response truncated".
Two nudges, both on by default:

- A short note at the end of the system message tells the model how long a reply may be, thinking
  included, and to keep reasoning short, use tools for long calculations, and split work that won't fit.
  The number is the client's own max_tokens rounded down to a multiple of 1024, so the system message
  stays the same from turn to turn and the prefix cache keeps working.
- On mlx_vlm.server, a thinking_budget: once the model has thought for that many tokens the server
  forces "</think>", so the rest of max_tokens is left for the answer itself.
"""

HINT_MARK = "[Reply budget:"


def hint_text(max_tokens):
    return (f"{HINT_MARK} each reply you write can be at most about {max_tokens} tokens, thinking included; "
            "anything longer is cut off. Keep your reasoning short and to the point. Don't work through long "
            "calculations or conversions by hand: run a tool or a short script instead. If a task won't fit in "
            "one reply, do the first part and say what is left.]")


def _hint_tokens(requested):
    try:
        n = int(requested)
    except (TypeError, ValueError):
        return None
    if n < 1024:
        return None  # tiny requests (titles, warm-ups, probes) need no advice and shouldn't change their prompt
    return n // 1024 * 1024


def _has_hint(content):
    if isinstance(content, str):
        return HINT_MARK in content
    if isinstance(content, list):
        return any(isinstance(p, dict) and HINT_MARK in str(p.get("text") or "") for p in content)
    return False


def add_hint(body, requested_max_tokens):
    """Add the reply-budget note to a chat request (mutates `body`). Returns True if it was added."""
    msgs = body.get("messages")
    n = _hint_tokens(requested_max_tokens)
    if not isinstance(msgs, list) or not msgs or n is None:
        return False
    text = hint_text(n)
    first = msgs[0] if isinstance(msgs[0], dict) else {}
    if first.get("role") in ("system", "developer"):
        content = first.get("content")
        if _has_hint(content):
            return False
        if isinstance(content, list):
            content = list(content) + [{"type": "text", "text": text}]
        else:
            content = f"{content}\n\n{text}" if content else text
        msgs[0] = dict(first, content=content)
    else:
        msgs.insert(0, {"role": "system", "content": text})
    return True


def thinking_budget(max_tokens, pct, min_answer):
    """Thinking tokens allowed in a reply of `max_tokens`, leaving room for the answer; None = no budget."""
    try:
        max_tokens = int(max_tokens)
    except (TypeError, ValueError):
        return None
    if pct <= 0 or max_tokens <= 0:
        return None
    budget = min(int(max_tokens * min(pct, 100) / 100), max_tokens - int(min_answer))
    return budget if budget >= 256 else None
