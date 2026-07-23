"""Codec BPE (estilo Sennrich </w>) compartido por notebooks y experimentos."""

from __future__ import annotations

import html
import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

TOKEN_RE = re.compile(r"[a-záéíóúüñ]+", re.IGNORECASE)
Merge = Tuple[str, str]


def clean_line(line: str) -> str:
    line = html.unescape(line)
    line = line.replace("\xa0", " ")
    return line


def word_tokenize(text: str) -> List[str]:
    return [m.group(0).lower() for m in TOKEN_RE.finditer(text)]


def merge_pair_in_sequence(syms: List[str], a: str, b: str) -> List[str]:
    merged = a + b
    out: List[str] = []
    i = 0
    while i < len(syms):
        if i < len(syms) - 1 and syms[i] == a and syms[i + 1] == b:
            out.append(merged)
            i += 2
        else:
            out.append(syms[i])
            i += 1
    return out


def apply_merges_to_word(word: str, merges: Sequence[Merge]) -> List[str]:
    syms = list(word) + ["</w>"]
    for a, b in merges:
        syms = merge_pair_in_sequence(syms, a, b)
    return syms


def encode_words(words: Iterable[str], merges: Sequence[Merge]) -> List[str]:
    tokens: List[str] = []
    for w in words:
        tokens.extend(apply_merges_to_word(w, merges))
    return tokens


def encode_text(text: str, merges: Sequence[Merge]) -> List[str]:
    return encode_words(word_tokenize(text), merges)


def load_merges(path: Path | str) -> List[Merge]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    merges = data["merges"]
    return [(a, b) for a, b in merges]


def save_merges(path: Path | str, merges: Sequence[Merge], num_merges: int | None = None):
    path = Path(path)
    payload = {
        "num_merges": num_merges if num_merges is not None else len(merges),
        "merges": [[a, b] for a, b in merges],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
