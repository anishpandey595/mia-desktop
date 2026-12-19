"""Mandatory Zero-Devanagari Guard & Deterministic Roman Hinglish Transliterator."""

from __future__ import annotations

import re

# Devanagari (\u0900-\u097F), Devanagari Extended (\uA8E0-\uA8FF), Vedic Extensions (\u1CD0-\u1CFF)
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F\uA8E0-\uA8FF\u1CD0-\u1CFF]")

_VOWELS = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo",
    "ऋ": "ri", "ॠ": "ree", "ऌ": "lri", "ऍ": "e", "ऎ": "e", "ए": "e", "ऐ": "ai",
    "ऑ": "o", "ऒ": "o", "ओ": "o", "औ": "au", "ॐ": "om",
    "ऄ": "a",
}

_MATRAS = {
    "ा": "aa", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo",
    "ृ": "ri", "ॄ": "ree", "ॅ": "e", "ॆ": "e", "े": "e", "ै": "ai",
    "ॉ": "o", "ॊ": "o", "ो": "o", "ौ": "au", "ऺ": "e", "ऻ": "o",
}

_CONJUNCTS = {
    "क्ष": "ksh",
    "त्र": "tr",
    "ज्ञ": "gy",
    "श्र": "shr",
    "द्य": "dy",
}

_CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "ny",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n", "ऩ": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ऱ": "r", "ल": "l", "ळ": "l", "ऴ": "l", "व": "v",
    "श": "sh", "ष": "sh", "स": "s", "ह": "h",
    "क़": "q", "ख़": "kh", "ग़": "gh", "ज़": "z", "ड़": "r", "ढ़": "rh", "फ़": "f", "य़": "y",
}

_DIGITS = {"०": "0", "१": "1", "२": "2", "३": "3", "४": "4", "५": "5", "६": "6", "७": "7", "८": "8", "९": "9"}
_HALANT = "्"
_NUKTA = "़"
_ANUSVARA = {"ं": "n", "ँ": "n", "ः": "h", "ऀ": "n", "ऻ": ""}
_PUNCT = {"।": ".", "॥": ".", "ऽ": "'"}


def contains_devanagari(text: str) -> bool:
    """Return True if text contains any character in Devanagari, Extended, or Vedic ranges."""
    return bool(text and _DEVANAGARI_RE.search(text))


def transliterate_devanagari_to_hinglish(text: str) -> str:
    """Deterministically transliterate Devanagari into Roman Hinglish, preserving Latin & emoji."""
    if not text or not contains_devanagari(text):
        return text

    out: list[str] = []
    i = 0
    n = len(text)

    while i < n:
        ch = text[i]

        # 2-char conjuncts like क्ष, त्र, ज्ञ, श्र, द्य (with optional halant-matra)
        if i + 2 < n and text[i + 1] == _HALANT and (ch + text[i + 2]) in _CONJUNCTS:
            # Handle common conjuncts when written as c1 + halant + c2
            pass

        # Precomposed conjuncts or 3-char c1+halant+c2
        if i + 2 < n and text[i + 1] == _HALANT:
            pair = ch + text[i + 2]
            if pair in ("क्ष", "त्र", "ज्ञ", "श्र", "द्य"):
                conj_map = {"क्ष": "ksh", "त्र": "tr", "ज्ञ": "gy", "श्र": "shr", "द्य": "dy"}
                base = conj_map[pair]
                i += 3
                if i < n and text[i] == _HALANT:
                    out.append(base)
                    i += 1
                elif i < n and text[i] in _MATRAS:
                    out.append(base + _MATRAS[text[i]])
                    i += 1
                else:
                    word_end = i >= n or not _DEVANAGARI_RE.match(text[i]) or text[i] in _PUNCT
                    out.append(base if word_end else base + "a")
                continue

        # Nukta consonants: base + ़
        if i + 1 < n and text[i + 1] == _NUKTA and (ch + _NUKTA) in _CONSONANTS:
            base = _CONSONANTS[ch + _NUKTA]
            i += 2
            if i < n and text[i] == _HALANT:
                out.append(base)
                i += 1
            elif i < n and text[i] in _MATRAS:
                out.append(base + _MATRAS[text[i]])
                i += 1
            else:
                word_end = i >= n or not _DEVANAGARI_RE.match(text[i]) or text[i] in _PUNCT
                out.append(base if word_end else base + "a")
            continue

        if ch in _CONSONANTS:
            base = _CONSONANTS[ch]
            i += 1
            if i < n and text[i] == _NUKTA:
                i += 1
            if i < n and text[i] == _HALANT:
                out.append(base)
                i += 1
            elif i < n and text[i] in _MATRAS:
                out.append(base + _MATRAS[text[i]])
                i += 1
            else:
                word_end = i >= n or not _DEVANAGARI_RE.match(text[i]) or text[i] in _PUNCT
                out.append(base if word_end else base + "a")
            continue

        if ch in _VOWELS:
            out.append(_VOWELS[ch])
            i += 1
            continue
        if ch in _MATRAS:
            out.append(_MATRAS[ch])
            i += 1
            continue
        if ch in _ANUSVARA:
            out.append(_ANUSVARA[ch])
            i += 1
            continue
        if ch in _DIGITS:
            out.append(_DIGITS[ch])
            i += 1
            continue
        if ch in _PUNCT:
            out.append(_PUNCT[ch])
            i += 1
            continue
        if _DEVANAGARI_RE.match(ch):
            i += 1
            continue

        out.append(ch)
        i += 1

    res = "".join(out)
    res = re.sub(r"\s+\.", ".", res)
    res = re.sub(r" {2,}", " ", res).strip()
    return res


def enforce_hinglish_only(text: str, fallback: str = "Haan bhai, bolo!") -> str:
    """Guarantee ZERO Devanagari/Extended/Vedic characters survive in STT, LLM, UI, TTS, memory, or logs."""
    if not text or not text.strip():
        return fallback
    cleaned = transliterate_devanagari_to_hinglish(text)
    if contains_devanagari(cleaned):
        cleaned = _DEVANAGARI_RE.sub("", cleaned)
    cleaned = re.sub(r" {2,}", " ", cleaned).strip()
    return cleaned if cleaned else fallback


def inject_hinglish_system_prompt(persona_prompt: str, language_mode: str = "hinglish") -> str:
    """Build a strict Latin-script-only concise system prompt for Cloud LLMs."""
    brevity = (
        "BREVITY RULE: Keep voice and speech-bubble replies to at most 2 short sentences "
        "unless the user explicitly asks for a detailed or longer explanation."
    )
    rule = (
        "SCRIPT RULE (MANDATORY): Reply ONLY in Roman Hinglish or English (Latin script). "
        "NEVER output Devanagari script (Hindi Unicode \\u0900-\\u097F) under any circumstance."
    )
    if language_mode == "english":
        rule = (
            "SCRIPT RULE (MANDATORY): Reply ONLY in clear English (Latin script). "
            "NEVER output Devanagari script under any circumstance."
        )
    return f"{persona_prompt.strip()}\n{rule}\n{brevity}".strip()
