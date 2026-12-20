"""Presets: named model + default settings, used like a model name.

    "presets": {
      "coder":  {"model": "mlx-community/Qwen3.8-27B-4bit", "temperature": 0.2, "thinking": false,
                 "system_prompt": "You are a senior engineer. Answer with code first."},
      "writer": {"temperature": 0.9, "max_tokens": 2048, "description": "Long-form drafting"}
    }

A request with "model": "coder" goes to the preset's model (the default model when it names none). The preset's
values fill in only what the request leaves out; a client that sends its own temperature keeps it. The system
prompt is added as the first message unless the conversation already starts with a system message (then the
preset's text is put in front of it, once). Presets appear in /v1/models with "owned_by": "preset".
"""

# preset key -> request field. "thinking" maps to the two switches the MLX servers understand.
_PASSTHROUGH = ("temperature", "top_p", "top_k", "min_p", "max_tokens", "repetition_penalty",
                "presence_penalty", "frequency_penalty", "reasoning_effort", "stop", "seed")


class Presets:
    def __init__(self, raw):
        self.items = {}
        for name, p in (raw or {}).items():
            if isinstance(p, dict) and str(name).strip():
                self.items[str(name).strip().lower()] = dict(p, name=str(name).strip())

    def get(self, name):
        return self.items.get((name or "").strip().lower())

    def list(self):
        return [{"id": p["name"], "model": p.get("model") or None, "description": p.get("description") or ""}
                for p in self.items.values()]

    @staticmethod
    def apply(preset, body):
        """Fill `body` (an OpenAI chat/completions request, changed in place) from `preset`. Returns the model
        name to use instead of the preset's name ('' = the default model)."""
        for k in _PASSTHROUGH:
            if k in preset and body.get(k) is None and not (k == "max_tokens" and body.get("max_completion_tokens")):
                body[k] = preset[k]
        if "thinking" in preset:
            kw = body.get("chat_template_kwargs")
            if not isinstance(kw, dict):
                kw = {}
            if "enable_thinking" not in kw and "enable_thinking" not in body:
                kw["enable_thinking"] = bool(preset["thinking"])
                body["chat_template_kwargs"] = kw
                body["enable_thinking"] = bool(preset["thinking"])
        sp = (preset.get("system_prompt") or "").strip()
        msgs = body.get("messages")
        if sp and isinstance(msgs, list):
            first = msgs[0] if msgs else None
            if isinstance(first, dict) and first.get("role") in ("system", "developer"):
                content = first.get("content")
                if isinstance(content, str) and not content.startswith(sp):
                    first["content"] = sp + "\n\n" + content
            else:
                msgs.insert(0, {"role": "system", "content": sp})
        elif sp and isinstance(body.get("prompt"), str) and not body["prompt"].startswith(sp):
            body["prompt"] = sp + "\n\n" + body["prompt"]
        return (preset.get("model") or "").strip()
