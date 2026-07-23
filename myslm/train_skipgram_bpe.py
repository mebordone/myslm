"""Entrenamiento Skip-gram + negative sampling sobre tokens BPE (La Voz)."""

from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, IterableDataset

from myslm.bpe import clean_line, encode_words, load_merges, word_tokenize

STOPWORDS = {
    "de", "la", "que", "el", "en", "y", "a", "los", "se", "por", "del", "las",
    "un", "una", "con", "no", "su", "para", "al", "es", "lo", "como", "más",
    "mas", "pero", "sus", "le", "ha", "me", "si", "ya", "o", "fue", "ser",
    "esta", "este", "eso", "hay", "son", "entre", "cuando", "todo", "sobre",
    "también", "tambien", "después", "despues", "años", "anos", "dos", "hace",
}

ALIASES = {
    "economía": "economia",
    "inflación": "inflacion",
    "fútbol": "futbol",
    "policía": "policia",
    "dólar": "dolar",
    "córdoba": "cordoba",
}

RELATED_PAIRS = [
    ("cordoba", "provincia"),
    ("universidad", "estudiantes"),
    ("gobierno", "ministro"),
    ("policia", "seguridad"),
    ("economia", "inflacion"),
    ("futbol", "club"),
    ("salud", "hospital"),
    ("justicia", "tribunal"),
    ("escuela", "docentes"),
    ("elecciones", "votos"),
    ("dolar", "pesos"),
    ("trabajo", "salario"),
]

UNRELATED_PAIRS = [
    ("universidad", "dolar"),
    ("gobierno", "teatro"),
    ("policia", "musica"),
    ("economia", "alumnos"),
    ("salud", "river"),
    ("justicia", "inflacion"),
    ("escuela", "boca"),
    ("elecciones", "hospital"),
    ("trabajo", "club"),
    ("ministro", "futbol"),
    ("docentes", "dolar"),
    ("tribunal", "musica"),
]


@dataclass
class TrainConfig:
    merges_path: str
    corpus_path: str = "lavoztextodump.txt"
    max_lines: Optional[int] = 5000
    embedding_dim: int = 64
    window_size: int = 5
    num_negatives: int = 5
    batch_size: int = 512
    lr: float = 0.01
    epochs: int = 1
    max_steps: Optional[int] = 800
    min_count_sym: int = 3
    max_vocab_sym: int = 8000
    filter_stopwords: bool = True
    seed: int = 42
    log_every: int = 100
    early_stop_patience: int = 3
    early_stop_every: int = 100  # steps between checks; 0 = disable step ES
    device: str = "cuda"


class SkipGramNS(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int):
        super().__init__()
        self.in_embed = nn.Embedding(vocab_size, embedding_dim)
        self.out_embed = nn.Embedding(vocab_size, embedding_dim)
        nn.init.uniform_(self.in_embed.weight, -0.5 / embedding_dim, 0.5 / embedding_dim)
        nn.init.uniform_(self.out_embed.weight, -0.5 / embedding_dim, 0.5 / embedding_dim)

    def forward(self, centers, contexts, negatives):
        v_c = self.in_embed(centers)
        v_o = self.out_embed(contexts)
        v_n = self.out_embed(negatives)
        pos = torch.sum(v_c * v_o, dim=1)
        neg = torch.bmm(v_n, v_c.unsqueeze(2)).squeeze(2)
        return (-F.logsigmoid(pos).mean()) + (-F.logsigmoid(-neg).sum(dim=1).mean())


def iter_corpus_lines(path: Path, max_lines: Optional[int] = None):
    n = 0
    with path.open(encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = clean_line(line.strip())
            if not line:
                continue
            yield line
            n += 1
            if max_lines is not None and n >= max_lines:
                break


def encode_corpus_lines(
    path: Path,
    merges,
    max_lines: Optional[int],
    filter_stopwords: bool,
) -> List[List[str]]:
    """Encode una sola vez (caro). Cache por tipo de palabra."""
    from myslm.bpe import apply_merges_to_word

    word_cache: Dict[str, List[str]] = {}
    encoded: List[List[str]] = []
    for line in iter_corpus_lines(path, max_lines=max_lines):
        words = word_tokenize(line)
        if filter_stopwords:
            words = [w for w in words if w not in STOPWORDS]
        toks: List[str] = []
        for w in words:
            if w not in word_cache:
                word_cache[w] = apply_merges_to_word(w, merges)
            toks.extend(word_cache[w])
        encoded.append(toks)
    return encoded


def build_sym_vocab_from_encoded(
    encoded_lines: List[List[str]],
    min_count: int,
    max_vocab: int,
):
    counts: Counter = Counter()
    n_tokens = 0
    for toks in encoded_lines:
        counts.update(toks)
        n_tokens += len(toks)
    items = [(s, c) for s, c in counts.items() if c >= min_count]
    items.sort(key=lambda x: (-x[1], x[0]))
    items = items[:max_vocab]
    sym2idx = {s: i for i, (s, _) in enumerate(items)}
    idx2sym = {i: s for s, i in sym2idx.items()}
    freqs = np.array([c for _, c in items], dtype=np.float64)
    id_lines: List[List[int]] = []
    for toks in encoded_lines:
        ids = [sym2idx[t] for t in toks if t in sym2idx]
        if len(ids) >= 2:
            id_lines.append(ids)
    return {
        "sym2idx": sym2idx,
        "idx2sym": idx2sym,
        "freqs": freqs,
        "n_tokens": n_tokens,
        "n_types_raw": len(counts),
        "id_lines": id_lines,
    }


def build_sym_vocab(
    path: Path,
    merges,
    max_lines: Optional[int],
    min_count: int,
    max_vocab: int,
    filter_stopwords: bool,
):
    encoded = encode_corpus_lines(path, merges, max_lines, filter_stopwords)
    return build_sym_vocab_from_encoded(encoded, min_count, max_vocab)


class BPESkipGramStream(IterableDataset):
    """Stream desde path (re-encode) o desde id_lines cacheadas."""

    def __init__(
        self,
        path: Path = None,
        merges=None,
        sym2idx: Dict[str, int] = None,
        window_size: int = 5,
        max_lines: Optional[int] = None,
        epochs: int = 1,
        filter_stopwords: bool = True,
        id_lines: Optional[List[List[int]]] = None,
    ):
        self.path = path
        self.merges = merges
        self.sym2idx = sym2idx or {}
        self.window_size = window_size
        self.max_lines = max_lines
        self.epochs = epochs
        self.filter_stopwords = filter_stopwords
        self.id_lines = id_lines

    def __iter__(self):
        for _ in range(self.epochs):
            if self.id_lines is not None:
                for ids in self.id_lines:
                    n = len(ids)
                    for i, center in enumerate(ids):
                        left = max(0, i - self.window_size)
                        right = min(n, i + self.window_size + 1)
                        for j in range(left, right):
                            if j != i:
                                yield center, ids[j]
            else:
                for line in iter_corpus_lines(self.path, max_lines=self.max_lines):
                    words = word_tokenize(line)
                    if self.filter_stopwords:
                        words = [w for w in words if w not in STOPWORDS]
                    ids = [
                        self.sym2idx[t]
                        for t in encode_words(words, self.merges)
                        if t in self.sym2idx
                    ]
                    n = len(ids)
                    for i, center in enumerate(ids):
                        left = max(0, i - self.window_size)
                        right = min(n, i + self.window_size + 1)
                        for j in range(left, right):
                            if j != i:
                                yield center, ids[j]


def make_negative_table(freqs: np.ndarray, table_size: int = 1_000_000) -> np.ndarray:
    weights = np.power(freqs, 0.75)
    weights /= weights.sum()
    return np.random.choice(len(freqs), size=table_size, p=weights).astype(np.int64)


def compose_word_vector(word: str, merges, sym2idx, emb: np.ndarray) -> Optional[np.ndarray]:
    from myslm.bpe import apply_merges_to_word

    toks = apply_merges_to_word(word, merges)
    idxs = [sym2idx[t] for t in toks if t in sym2idx]
    if not idxs:
        return None
    return emb[idxs].mean(axis=0)


def resolve_word(w: str, known: set) -> Optional[str]:
    if w in known:
        return w
    alt = ALIASES.get(w, w)
    return alt if alt in known else None


@torch.no_grad()
def evaluate_gap(model, merges, sym2idx, device) -> Dict[str, float]:
    from myslm.bpe import apply_merges_to_word

    emb = model.in_embed.weight.detach().cpu().numpy()
    # Build word vectors for all words appearing in eval pairs
    words_needed = set()
    for a, b in RELATED_PAIRS + UNRELATED_PAIRS:
        words_needed.add(a)
        words_needed.add(b)
        words_needed.update(ALIASES.keys())

    known = set()
    vectors = {}
    for w in words_needed:
        toks = apply_merges_to_word(w, merges)
        idxs = [sym2idx[t] for t in toks if t in sym2idx]
        if idxs:
            v = emb[idxs].mean(axis=0)
            n = np.linalg.norm(v) + 1e-12
            vectors[w] = v / n
            known.add(w)

    def cos(a, b):
        return float(vectors[a] @ vectors[b])

    related_ok = []
    for a, b in RELATED_PAIRS:
        aa, bb = resolve_word(a, known), resolve_word(b, known)
        if aa and bb and aa in vectors and bb in vectors:
            related_ok.append((aa, bb))
    unrelated_ok = []
    for a, b in UNRELATED_PAIRS:
        aa, bb = resolve_word(a, known), resolve_word(b, known)
        if aa and bb and aa in vectors and bb in vectors:
            unrelated_ok.append((aa, bb))

    rel = [cos(a, b) for a, b in related_ok]
    unrel = [cos(a, b) for a, b in unrelated_ok]
    mean_rel = float(np.mean(rel)) if rel else float("nan")
    mean_unrel = float(np.mean(unrel)) if unrel else float("nan")
    gap = mean_rel - mean_unrel

    rng = np.random.default_rng(0)
    # random baseline in same dim
    d = emb.shape[1]
    rand_rel, rand_unrel = [], []
    for a, b in related_ok:
        ra, rb = rng.normal(size=d), rng.normal(size=d)
        ra /= np.linalg.norm(ra) + 1e-12
        rb /= np.linalg.norm(rb) + 1e-12
        rand_rel.append(float(ra @ rb))
    for a, b in unrelated_ok:
        ra, rb = rng.normal(size=d), rng.normal(size=d)
        ra /= np.linalg.norm(ra) + 1e-12
        rb /= np.linalg.norm(rb) + 1e-12
        rand_unrel.append(float(ra @ rb))
    gap_rand = float(np.mean(rand_rel) - np.mean(rand_unrel)) if rand_rel and rand_unrel else float("nan")

    return {
        "mean_rel": mean_rel,
        "mean_unrel": mean_unrel,
        "gap": gap,
        "gap_rand": gap_rand,
        "n_related": len(related_ok),
        "n_unrelated": len(unrelated_ok),
    }


def train_skipgram_bpe(cfg: TrainConfig, vocab_cache: Optional[Dict] = None) -> Dict:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(cfg.device if torch.cuda.is_available() or cfg.device == "cpu" else "cpu")
    if cfg.device == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")

    merges = load_merges(cfg.merges_path)
    corpus = Path(cfg.corpus_path)
    if vocab_cache is not None:
        vocab = vocab_cache
    else:
        print("  encoding corpus (una vez)...")
        t_enc = time.perf_counter()
        vocab = build_sym_vocab(
            corpus,
            merges,
            cfg.max_lines,
            cfg.min_count_sym,
            cfg.max_vocab_sym,
            cfg.filter_stopwords,
        )
        print(f"  encode+vocab in {time.perf_counter()-t_enc:.1f}s |V|={len(vocab['sym2idx'])}")
    sym2idx = vocab["sym2idx"]
    idx2sym = vocab["idx2sym"]
    freqs = vocab["freqs"]
    id_lines = vocab.get("id_lines")
    if len(sym2idx) < 10:
        raise RuntimeError(f"Vocabulario BPE demasiado chico: {len(sym2idx)}")

    neg_table = make_negative_table(freqs)
    dataset = BPESkipGramStream(
        path=corpus if id_lines is None else None,
        merges=merges if id_lines is None else None,
        sym2idx=sym2idx,
        window_size=cfg.window_size,
        max_lines=cfg.max_lines,
        epochs=cfg.epochs,
        filter_stopwords=cfg.filter_stopwords,
        id_lines=id_lines,
    )
    loader = DataLoader(dataset, batch_size=cfg.batch_size)
    model = SkipGramNS(len(sym2idx), cfg.embedding_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr)

    model.train()
    t0 = time.perf_counter()
    total_loss = 0.0
    n_batches = 0
    n_pairs = 0
    best_loss = float("inf")
    wait = 0
    stopped_early = False

    for centers, contexts in loader:
        centers = centers.to(device)
        contexts = contexts.to(device)
        idx = np.random.randint(0, len(neg_table), size=(centers.size(0) * cfg.num_negatives))
        negatives = torch.from_numpy(neg_table[idx].reshape(centers.size(0), cfg.num_negatives)).to(
            device
        )
        loss = model(centers, contexts, negatives)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1
        n_pairs += centers.size(0)
        avg = total_loss / n_batches

        if n_batches % cfg.log_every == 0:
            print(f"  step {n_batches:5d}  loss={avg:.4f}  pairs={n_pairs:,}")

        if cfg.early_stop_every and n_batches % cfg.early_stop_every == 0:
            if avg < best_loss - 1e-4:
                best_loss = avg
                wait = 0
            else:
                wait += 1
                if wait >= cfg.early_stop_patience:
                    print(f"  early stop @ step {n_batches} (best_loss={best_loss:.4f})")
                    stopped_early = True
                    break

        if cfg.max_steps is not None and n_batches >= cfg.max_steps:
            break

    train_time = time.perf_counter() - t0
    avg_loss = total_loss / max(n_batches, 1)
    gap_metrics = evaluate_gap(model, merges, sym2idx, device)

    return {
        "model": model,
        "merges": merges,
        "sym2idx": sym2idx,
        "idx2sym": idx2sym,
        "config": asdict(cfg),
        "avg_loss": avg_loss,
        "best_loss": best_loss if best_loss < float("inf") else avg_loss,
        "n_batches": n_batches,
        "n_pairs": n_pairs,
        "train_time_s": train_time,
        "stopped_early": stopped_early,
        "vocab_size": len(sym2idx),
        "n_tokens_stream": vocab["n_tokens"],
        "device": str(device),
        **gap_metrics,
    }


def save_checkpoint(result: Dict, out_path: Path | str):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model = result["model"]
    ckpt = {
        "model_state": model.state_dict(),
        "sym2idx": result["sym2idx"],
        "idx2sym": {str(k): v for k, v in result["idx2sym"].items()},
        "bpe_merges": result["merges"],
        "config": result["config"],
        "metrics": {
            "avg_loss": result["avg_loss"],
            "gap": result["gap"],
            "gap_rand": result["gap_rand"],
            "mean_rel": result["mean_rel"],
            "mean_unrel": result["mean_unrel"],
            "n_batches": result["n_batches"],
            "n_pairs": result["n_pairs"],
            "train_time_s": result["train_time_s"],
            "vocab_size": result["vocab_size"],
        },
    }
    torch.save(ckpt, out_path)
    return out_path
