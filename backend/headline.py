"""Remove only explicit editorial labels at the start of a caption."""
import re

_LABEL = r"(?:breaking(?:\s+news)?|just\s+in|news\s+alert|developing\s+story)"
_PREFIX = re.compile(
    rf"(?:\[{_LABEL}\]\s*[:!]?|{_LABEL}(?:\s*[:\uff1a!]+|\s*[\u2013\u2014]|\s+-\s+))\s*",
    re.IGNORECASE,
)


def split_headline(text: str) -> tuple[str, str]:
    """Return model input and the exact skipped prefix, without modifying the submission."""
    text = text.strip()
    pos = 0
    while match := _PREFIX.match(text, pos):
        pos = match.end()
    if pos and any(ch.isalnum() for ch in text[pos:]):
        return text[pos:], text[:pos].rstrip()
    return text, ""
