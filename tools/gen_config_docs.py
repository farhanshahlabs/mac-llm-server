#!/usr/bin/env python3
"""Write docs/CONFIGURATION.md from settings_registry.py (run after adding or changing a setting)."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import settings_registry as reg  # noqa: E402


def fmt(v):
    if v is None:
        return "*(depends on the Mac)*"
    return "`" + json.dumps(v) + "`"


def main():
    lines = ["# Configuration reference", "",
             "Generated from `settings_registry.py` by `tools/gen_config_docs.py`; do not edit by hand.", "",
             "Each setting can be set in `config.json` (next to `server.py`) as `\"<key>\": value`, or as the",
             "environment variable `LLM_SERVER_<KEY>` (upper case), which wins. The dashboard's **Settings** card",
             "shows every setting with its current value and where it came from, and can edit `config.json`",
             "(from the Mac itself only). Changes apply after a restart (a button on the same card).", ""]
    for gid, label in reg.GROUPS:
        rows = [s for s in reg.SETTINGS if s[3] == gid]
        if not rows:
            continue
        lines += [f"## {label}", "", "| Key | Default | Meaning |", "|---|---|---|"]
        for key, default, typ, _g, level, doc in rows:
            tag = "" if level == "basic" else " *(advanced)*"
            safe_doc = doc.replace("|", "\\|")
            lines.append(f"| `{key}` | {fmt(default)} | {safe_doc}{tag} |")
        lines.append("")
    out = os.path.join(ROOT, "docs", "CONFIGURATION.md")
    with open(out, "w") as f:
        f.write("\n".join(lines))
    print(f"wrote {out} ({len(reg.SETTINGS)} settings)")


if __name__ == "__main__":
    main()
