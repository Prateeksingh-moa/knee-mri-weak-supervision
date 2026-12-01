"""Heuristic report language detection (script + stop-word counts); used for per-language reporting only."""
import re

STOP = {
    "en": r"\b(the|of|and|is|with|no|there|are)\b",
    "es": r"\b(de|del|la|el|con|sin|los|las|se)\b",
    "tr": r"\b(ve|ile|izlendi|izlenmedi|mevcut|olarak|bulgu|görünüm)\b",
    "de": r"\b(der|die|das|und|mit|kein|keine|im|ist)\b",
    "nl": r"\b(het|van|een|en|met|geen|is|de)\b",
    "fr": r"\b(du|des|le|la|les|avec|sans|est|une)\b",
    "hr": r"\b(je|i|u|se|bez|na|od|uz|zgloba)\b",
}


def detect(text):
    t = str(text)
    if re.search(r"[Ͱ-Ͽ]", t):
        return "el"
    if len(re.findall(r"[Ѐ-ӿ]", t)) > 20:
        return "bg"
    if re.search(r"[ığş]", t) and re.search(r"\b(ve|izlen|menisküs)", t, re.I):
        return "tr"
    tl = t.lower()
    scores = {k: len(re.findall(p, tl)) for k, p in STOP.items()}
    if re.search(r"[čćžšđ]", tl):
        scores["hr"] += 10
    return max(scores, key=scores.get)
