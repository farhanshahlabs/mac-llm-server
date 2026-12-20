"""Plain chat requests -> the exact prompt a dedicated translation model (TranslateGemma) was trained on.

TranslateGemma's own chat template refuses ordinary OpenAI messages: it wants the user content as
[{"type": "text", "source_lang_code": "fi", "target_lang_code": "en", "text": "..."}], which most clients can't send
(and mlx_lm.server flattens content lists anyway). So the companion server runs it with PLAIN_GEMMA_TEMPLATE, and this
module writes the model's own instruction text into a normal user message. The tokens the model sees are the same.

Which languages:
- "source_lang" / "target_lang" fields in the request (codes like "fi", or names like "Finnish"), or
- an instruction in the message or system prompt: "Translate to Finnish: ...", "Translate the following from English
  into Arabic:", "Käännä englanniksi: ...", or
- otherwise: the source is detected (Finnish, English, Arabic, Urdu, plus a few other scripts) and the target is the
  other language of the default pair (Finnish <-> English; anything else -> English).
Only the last user message is translated (a translation needs no chat history).
Standard library only.
"""

import re

# Same wording as TranslateGemma's chat template (text input).
INSTRUCTION = ("You are a professional {src} ({src_code}) to {tgt} ({tgt_code}) translator. Your goal is to accurately "
               "convey the meaning and nuances of the original {src} text while adhering to {tgt} grammar, vocabulary, "
               "and cultural sensitivities.\nProduce only the {tgt} translation, without any additional explanations or "
               "commentary. Please translate the following {src} text into {tgt}:\n\n\n{text}")

# Gemma turn format that takes plain strings; with INSTRUCTION it renders exactly what the original template does.
PLAIN_GEMMA_TEMPLATE = (
    "{{ bos_token }}{% for message in messages %}"
    "{% if message['role'] == 'assistant' %}{{ '<start_of_turn>model\\n' + message['content'] | trim + '<end_of_turn>\\n' }}"
    "{% else %}{{ '<start_of_turn>user\\n' + message['content'] | trim + '<end_of_turn>\\n' }}{% endif %}"
    "{% endfor %}{% if add_generation_prompt %}{{ '<start_of_turn>model\\n' }}{% endif %}")

LANGS = {  # code -> English name (TranslateGemma's names); a subset of its 55 core languages
    "en": "English", "fi": "Finnish", "sv": "Swedish", "ar": "Arabic", "ur": "Urdu", "de": "German", "fr": "French",
    "es": "Spanish", "it": "Italian", "pt": "Portuguese", "nl": "Dutch", "da": "Danish", "nb": "Norwegian Bokmål",
    "no": "Norwegian", "et": "Estonian", "ru": "Russian", "uk": "Ukrainian", "pl": "Polish", "cs": "Czech",
    "tr": "Turkish", "fa": "Persian", "hi": "Hindi", "bn": "Bengali", "pa": "Punjabi", "zh": "Chinese",
    "ja": "Japanese", "ko": "Korean", "th": "Thai", "vi": "Vietnamese", "id": "Indonesian", "el": "Greek",
    "he": "Hebrew", "hu": "Hungarian", "ro": "Romanian", "so": "Somali", "ps": "Pashto",
}
_NAMES = {v.lower(): k for k, v in LANGS.items()}
_NAMES.update({
    "norwegian": "nb", "farsi": "fa", "mandarin": "zh",
    # native / Finnish names people type
    "suomi": "fi", "suomeksi": "fi", "englanti": "en", "englanniksi": "en", "ruotsi": "sv", "ruotsiksi": "sv",
    "arabia": "ar", "arabiaksi": "ar", "urduksi": "ur", "saksaksi": "de", "ranskaksi": "fr", "espanjaksi": "es",
    "venäjäksi": "ru", "svenska": "sv", "deutsch": "de", "français": "fr", "español": "es", "العربية": "ar",
    "عربی": "ar", "اردو": "ur",
})

_LANG_WORD = r"([A-Za-zÀ-ÿ؀-ۿ]+(?:\s+bokmål)?)"
_INSTR = [
    # "Translate (the following) (text) (from X) to/into Y:"
    re.compile(r"^\s*(?:please\s+)?translate(?:\s+(?:this|the\s+following|following))?(?:\s+(?:text|sentence|message|paragraph))?"
               r"(?:\s+from\s+" + _LANG_WORD + r")?\s+(?:in)?to\s+" + _LANG_WORD + r"\s*[:.\-–]?\s*", re.I),
    # "Translate from X:" (target from the default pair)
    re.compile(r"^\s*(?:please\s+)?translate\s+from\s+" + _LANG_WORD + r"\s*[:.\-–]\s*()", re.I),
    # Finnish: "Käännä englanniksi:" / "Käännä seuraava teksti suomeksi:"
    re.compile(r"^\s*käännä(?:\s+seuraava)?(?:\s+teksti)?()\s+" + _LANG_WORD + r"\s*[:.\-–]?\s*", re.I),
]

_URDU_ONLY = set("ٹڈڑںےۓہھ")
_FI_WORDS = {"ja", "on", "ei", "että", "se", "mitä", "kun", "tai", "ovat", "oli", "mutta", "kanssa", "minä", "sinä",
             "hän", "me", "te", "he", "tämä", "joka", "myös", "niin", "kuin", "voi", "olen", "olet", "kiitos", "hyvä",
             "huomenta", "päivää", "mikä", "missä", "miten", "miksi", "vain", "jo", "nyt", "sitten", "koska"}
_SV_WORDS = {"jag", "är", "på", "och", "det", "att", "ett", "till", "med", "inte", "som", "för", "har", "du", "vi",
             "hej", "tack", "också", "men", "eller", "kan", "vad", "hur", "var", "här", "där", "nu", "mycket"}
_EN_WORDS = {"the", "and", "is", "are", "of", "to", "in", "that", "it", "for", "you", "with", "this", "was", "on",
             "be", "have", "not", "what", "how", "please", "thank", "thanks", "can", "will", "would", "my", "your", "we",
             "they", "good", "night", "morning", "hello", "hi", "yes", "no", "see", "i", "me", "do", "does", "at", "a",
             "an", "our", "from", "by", "all", "get", "tomorrow", "today", "time", "meeting", "need", "want"}


def lang_code(word):
    """'Finnish' / 'fi' / 'fi-FI' / 'suomeksi' -> 'fi' (None if unknown)."""
    if not word:
        return None
    w = str(word).strip().lower().replace("_", "-")
    if w in LANGS:
        return w
    if w.split("-")[0] in LANGS and len(w.split("-")[0]) <= 3:
        return w.split("-")[0]
    return _NAMES.get(w)


def detect(text):
    """Best guess of the language of `text` (code), from the script and common words."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "en"
    n = len(letters)
    arabic = sum(1 for c in letters if "؀" <= c <= "ۿ" or "ݐ" <= c <= "ݿ" or "ﭐ" <= c <= "﻿")
    if arabic > n * 0.3:
        return "ur" if any(c in _URDU_ONLY for c in text) else "ar"
    for lo, hi, code in (("Ѐ", "ӿ", "ru"), ("ऀ", "ॿ", "hi"), ("฀", "๿", "th"),
                         ("぀", "ヿ", "ja"), ("가", "힯", "ko"), ("一", "鿿", "zh"),
                         ("Ͱ", "Ͽ", "el"), ("֐", "׿", "he")):
        if sum(1 for c in letters if lo <= c <= hi) > n * 0.3:
            return code
    words = re.findall(r"[a-zäöåéü']+", text.lower())
    fi = sum(1 for w in words if w in _FI_WORDS) + 2 * sum(1 for c in text.lower() if c in "äö")
    en = sum(1 for w in words if w in _EN_WORDS)
    sv = sum(1 for w in words if w in _SV_WORDS) + 2 * text.lower().count("å")
    if sv > fi - sum(1 for c in text.lower() if c in "äö") and sv > en and sv >= 2:
        return "sv"
    # Finnish words are long and full of double vowels/consonants: a weak signal for short texts with no hits
    if fi == en == 0 and words:
        # doubles common in Finnish but rare in English ("ee"/"oo"/"ll"/"ss" are common in both)
        doubles = sum(1 for w in words if re.search(r"(aa|ii|uu|yy|kk|tt|pp|ää|öö)", w) or w.endswith(("nen", "ssa", "sta", "lla", "lta")))
        return "fi" if doubles >= max(1, len(words) // 3) else "en"
    return "fi" if fi > en else "en"


def _text_of(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # OpenAI content parts, or TranslateGemma's own structured item
        return "\n".join(p.get("text") or "" for p in content if isinstance(p, dict) and p.get("type", "text") == "text")
    return ""


def prepare(body, default_pair=("en", "fi")):
    """Rewrite a chat request for the translation model. Returns (new body, info dict) or (None, error message)."""
    msgs = body.get("messages") or []
    users = [m for m in msgs if isinstance(m, dict) and m.get("role") == "user"]
    if not users:
        return None, "A translation request needs a user message with the text to translate."
    last = users[-1]
    content = last.get("content")
    src = lang_code(body.get("source_lang") or body.get("source_lang_code") or body.get("source_language"))
    tgt = lang_code(body.get("target_lang") or body.get("target_lang_code") or body.get("target_language"))
    if isinstance(content, list) and content and isinstance(content[0], dict) and content[0].get("target_lang_code"):
        src = src or lang_code(content[0].get("source_lang_code"))
        tgt = tgt or lang_code(content[0].get("target_lang_code"))
    text = _text_of(content).strip()
    # An instruction at the start of the message, or in the system prompt
    for pat in _INSTR:
        m = pat.match(text)
        if m and (lang_code(m.group(1)) or lang_code(m.group(2)) or (m.group(1) == "" and m.group(2) == "")):
            g_src, g_tgt = lang_code(m.group(1)), lang_code(m.group(2))
            if pat is _INSTR[1]:
                g_src, g_tgt = lang_code(m.group(1)), None
            src, tgt = src or g_src, tgt or g_tgt
            text = text[m.end():].strip()
            break
    if not tgt:
        for s in (m for m in msgs if isinstance(m, dict) and m.get("role") == "system"):
            st = _text_of(s.get("content"))
            mm = re.search(r"(?:in)?to\s+" + _LANG_WORD, st, re.I)
            if mm and lang_code(mm.group(1)):
                tgt = lang_code(mm.group(1))
                break
    if not text:
        return None, "There is no text to translate."
    src = src or detect(text)
    if not tgt:
        a, b = default_pair
        tgt = b if src == a else a
    if tgt == src:
        a, b = default_pair
        tgt = a if src != a else b
    prompt = INSTRUCTION.format(src=LANGS.get(src, src), src_code=src, tgt=LANGS.get(tgt, tgt), tgt_code=tgt, text=text)
    new = {k: v for k, v in body.items() if k not in ("messages", "source_lang", "target_lang", "source_lang_code",
                                                      "target_lang_code", "source_language", "target_language")}
    new["messages"] = [{"role": "user", "content": prompt}]
    # Thinking-style options mean nothing to a translation model; keep replies proportional to the input.
    new.pop("chat_template_kwargs", None)
    # The plain template leaves the model's end-of-turn marker as ordinary text: stop there.
    stop = new.get("stop") or []
    stop = [stop] if isinstance(stop, str) else list(stop)
    for marker in ("<end_of_turn>", "<start_of_turn>"):
        if marker not in stop:
            stop.append(marker)
    new["stop"] = stop[:4]  # OpenAI allows at most 4
    if not (new.get("max_tokens") or new.get("max_completion_tokens")):
        new["max_tokens"] = min(4096, max(256, len(text) * 2))
    return new, {"source": src, "target": tgt, "chars": len(text)}


def is_translation_model(snapshot_dir):
    """True if a model's own chat template is TranslateGemma-style (wants source/target language codes)."""
    import os
    for name in ("chat_template.jinja", "chat_template.json", "tokenizer_config.json"):
        try:
            with open(os.path.join(snapshot_dir, name), encoding="utf-8") as f:
                if "source_lang_code" in f.read():
                    return True
        except OSError:
            continue
    return False
