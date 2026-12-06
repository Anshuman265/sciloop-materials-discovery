"""Text checks shared by the audit and by memory sanitization (no dependencies)."""
from __future__ import annotations

import re

from .metadata import FORBIDDEN_FIELDS

ID_PATTERNS = (re.compile(r"wbm-\d+-\d+"), re.compile(r"\bmp-\d+\b"))
# "volume" is also an ordinary English word; it is excluded from the text scan
# (the metadata loader still rejects the column itself).
TEXT_FORBIDDEN = tuple(f for f in FORBIDDEN_FIELDS if f != "volume")
_FORBIDDEN_RE = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(re.escape(f) for f in TEXT_FORBIDDEN) + r")(?![A-Za-z0-9_])")
CANARY_VALUE = -987.654321


def text_violations(text: str) -> list:
    out = []
    for pat in ID_PATTERNS:
        hits = pat.findall(text)
        if hits:
            out.append(f"material-ID tokens present: {sorted(set(hits))[:5]}")
    hits = _FORBIDDEN_RE.findall(text)
    if hits:
        out.append(f"forbidden field names present: {sorted(set(hits))}")
    if f"{CANARY_VALUE}" in text:
        out.append("canary value present")
    return out


def sanitize_free_text(text: str) -> str:
    """Planner-authored text (notebook, claims) is carried forward only after
    ID-like tokens and forbidden field names are masked."""
    for pat in ID_PATTERNS:
        text = pat.sub("[id-removed]", text)
    return _FORBIDDEN_RE.sub("[field-removed]", text)
