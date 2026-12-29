"""Tokenizer shared by BM25 and the hash embedder."""

from __future__ import annotations

import re

_TOKEN = re.compile(r"[a-z0-9][a-z0-9+#.]*")
STOPWORDS = frozenset(
    "a an and are as at be by for from has have i in is it of on or our that the their this to "
    "we will with you your who me my am".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens that keep ``c++``, ``c#`` and ``node.js`` intact."""
    out = []
    for raw in _TOKEN.findall(text.lower()):
        token = raw.rstrip(".")
        if token in STOPWORDS:
            continue
        if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is", ".js")):
            token = token[:-1]
        out.append(token)
    return out
