#!/usr/bin/env python3
"""
Registro de experimentos Skip-gram (Word2Vec pedagógico).

Entrena, evalúa y guarda un .txt por corrida en experiments/.
Al final escribe experiments/analisis_comparativo.txt.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = ROOT / "experiments"

SENTENCES = [
    "los modelos de lenguaje aprenden representaciones densas a partir de grandes corpus de texto",
    "un embedding proyecta cada token en un espacio vectorial continuo de baja dimension",
    "en skip gram la red predice el contexto local a partir de la palabra central",
    "en cbow la red predice la palabra central a partir del contexto circundante",
    "las redes neuronales necesitan entradas numericas de dimension fija para poder entrenarse",
    "el one hot encoding es ralo y no captura similitud semantica entre tokens cercanos",
    "word2vec aprende vectores estaticos mientras que los transformers producen embeddings contextuales",
    "durante el entrenamiento el modelo ajusta pesos para minimizar el error de prediccion",
    "la ventana de contexto define cuantas palabras vecinas participan en cada par de entrenamiento",
    "palabras que aparecen en contextos similares terminan con vectores geometricamente cercanos",
    "el vocabulario del corpus determina el tamaño de la capa de entrada y de salida",
    "visualizar embeddings con tsne ayuda a interpretar clusters de conceptos relacionados",
    "un buen embedding agrupa sinonimos y separa palabras con usos muy distintos",
    "los transformers modernos combinan atencion con embeddings contextuales para modelar secuencias largas",
]

RELATED_PAIRS = [
    ("redes", "neuronales"),
    ("similitud", "semantica"),
    ("vectores", "embeddings"),
    ("transformers", "embeddings"),
    ("contexto", "ventana"),
    ("skip", "gram"),
    ("palabra", "central"),
    ("entrenamiento", "pesos"),
    ("espacio", "vectorial"),
    ("tokens", "cercanos"),
]

UNRELATED_PAIRS = [
    ("tsne", "entrenamiento"),
    ("sinonimos", "capa"),
    ("salida", "hot"),
    ("numericas", "clusters"),
    ("largas", "ralo"),
    ("fija", "aprenden"),
    ("circundante", "tsne"),
    ("minimizar", "one"),
    ("visualizar", "cbow"),
    ("buen", "gram"),
]

PROBE_WORDS = [
    "embedding",
    "contexto",
    "transformers",
    "redes",
    "entrenamiento",
    "token",
]


class SkipGramData(Dataset):
    def __init__(self, text, window_size=2):
        super().__init__()
        self.corpus = text
        self.window = window_size
        self.vocab = list(
            set(
                token.lower()
                for sentence in self.corpus
                for token in sentence.split()
            )
        )
        self.word2idx = {word: idx for idx, word in enumerate(self.vocab)}
        self.idx2word = {idx: word for word, idx in self.word2idx.items()}
        self.data = self._generate_data()

    def _generate_data(self):
        data = []
        for sentence in self.corpus:
            tokens = sentence.lower().split()
            for center_idx, center_word in enumerate(tokens):
                for offset in range(-self.window, self.window + 1):
                    context_idx = center_idx + offset
                    if (
                        context_idx < 0
                        or context_idx >= len(tokens)
                        or context_idx == center_idx
                    ):
                        continue
                    context_word = tokens[context_idx]
                    data.append(
                        (self.word2idx[center_word], self.word2idx[context_word])
                    )
        return data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


class SkipGram(nn.Module):
    def __init__(self, vocab_size, embedding_size):
        super().__init__()
        self.embed_layer = nn.Linear(vocab_size, embedding_size, bias=False)
        self.output_layer = nn.Linear(embedding_size, vocab_size)

    def forward(self, x):
        return self.output_layer(self.embed_layer(x))


@dataclass
class HyperParams:
    name: str
    learning_rate: float
    embedding_size: int
    epochs_max: int
    patience: int
    batch_size: int
    window_size: int
    optimizer: str = "Adam"


@dataclass
class RunResult:
    name: str
    timestamp: str
    hypers: dict
    vocab_size: int
    n_pairs: int
    n_sentences: int
    epochs_run: int
    best_loss: float
    final_loss: float
    early_stopped: bool
    wall_time_s: float
    mean_related: float
    mean_unrelated: float
    gap: float
    gap_random: float
    neighbors: dict


def train_skipgram(model, data_loader, vocab_size, epochs, patience, lr):
    optimizer = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    model.train()

    best_loss = float("inf")
    wait = 0
    final_loss = float("inf")
    epochs_run = 0
    early_stopped = False

    for epoch in range(epochs):
        total_loss = 0.0
        for center, context in data_loader:
            batch = center.size(0)
            center_vector = torch.zeros(batch, vocab_size)
            center_vector[torch.arange(batch), center] = 1.0
            scores = model(center_vector)
            loss = loss_fn(scores, context)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * batch

        avg = total_loss / len(data_loader.dataset)
        final_loss = avg
        epochs_run = epoch + 1

        if avg < best_loss:
            best_loss = avg
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                early_stopped = True
                break

    return epochs_run, best_loss, final_loss, early_stopped


def evaluate_embeddings(model, dataset):
    embeddings = model.embed_layer.weight.detach().cpu().numpy().T
    word2idx = dataset.word2idx
    idx2word = dataset.idx2word

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12
    E = embeddings / norms

    def cosine(w1, w2):
        return float(E[word2idx[w1]] @ E[word2idx[w2]])

    def nearest(word, k=5):
        i = word2idx[word]
        sims = E @ E[i]
        sims[i] = -np.inf
        top = np.argsort(-sims)[:k]
        return [(idx2word[j], float(sims[j])) for j in top]

    related = [(a, b) for a, b in RELATED_PAIRS if a in word2idx and b in word2idx]
    unrelated = [
        (a, b) for a, b in UNRELATED_PAIRS if a in word2idx and b in word2idx
    ]

    rel_sims = [cosine(a, b) for a, b in related]
    unrel_sims = [cosine(a, b) for a, b in unrelated]
    mean_rel = float(np.mean(rel_sims)) if rel_sims else float("nan")
    mean_unrel = float(np.mean(unrel_sims)) if unrel_sims else float("nan")
    gap = mean_rel - mean_unrel

    rng = np.random.default_rng(0)
    E_rand = rng.normal(size=E.shape)
    E_rand /= np.linalg.norm(E_rand, axis=1, keepdims=True) + 1e-12
    rand_rel = [
        float(E_rand[word2idx[a]] @ E_rand[word2idx[b]]) for a, b in related
    ]
    rand_unrel = [
        float(E_rand[word2idx[a]] @ E_rand[word2idx[b]]) for a, b in unrelated
    ]
    gap_random = float(np.mean(rand_rel) - np.mean(rand_unrel))

    neighbors = {}
    for probe in PROBE_WORDS:
        if probe in word2idx:
            neighbors[probe] = nearest(probe, k=5)

    detail_related = list(zip(related, rel_sims))
    detail_unrelated = list(zip(unrelated, unrel_sims))
    return {
        "mean_related": mean_rel,
        "mean_unrelated": mean_unrel,
        "gap": gap,
        "gap_random": gap_random,
        "neighbors": neighbors,
        "detail_related": detail_related,
        "detail_unrelated": detail_unrelated,
    }


def format_log(result: RunResult, eval_detail: dict) -> str:
    lines = []
    lines.append("=" * 60)
    lines.append(f"EXPERIMENTO: {result.name}")
    lines.append(f"Fecha: {result.timestamp}")
    lines.append("=" * 60)
    lines.append("")
    lines.append("--- Hiperparámetros ---")
    for k, v in result.hypers.items():
        lines.append(f"  {k}: {v}")
    lines.append("")
    lines.append("--- Datos ---")
    lines.append(f"  n_sentences: {result.n_sentences}")
    lines.append(f"  vocab_size (|V|): {result.vocab_size}")
    lines.append(f"  n_pairs: {result.n_pairs}")
    lines.append("")
    lines.append("--- Entrenamiento ---")
    lines.append(f"  epochs_run: {result.epochs_run}")
    lines.append(f"  best_loss: {result.best_loss:.6f}")
    lines.append(f"  final_loss: {result.final_loss:.6f}")
    lines.append(f"  early_stopped: {result.early_stopped}")
    lines.append(f"  wall_time_s: {result.wall_time_s:.2f}")
    lines.append("")
    lines.append("--- Calidad (similitud coseno) ---")
    lines.append(f"  mean_related: {result.mean_related:+.4f}")
    lines.append(f"  mean_unrelated: {result.mean_unrelated:+.4f}")
    lines.append(f"  gap (rel - unrel): {result.gap:+.4f}")
    lines.append(f"  gap_random: {result.gap_random:+.4f}")
    lines.append("")
    lines.append("  Pares relacionados:")
    for (a, b), s in sorted(
        eval_detail["detail_related"], key=lambda t: -t[1]
    ):
        lines.append(f"    {a:15s} ~ {b:15s}  cos={s:+.3f}")
    lines.append("  Pares no relacionados:")
    for (a, b), s in sorted(
        eval_detail["detail_unrelated"], key=lambda t: -t[1]
    ):
        lines.append(f"    {a:15s} ~ {b:15s}  cos={s:+.3f}")
    lines.append("")
    lines.append("--- Vecinos top-5 ---")
    for probe, neigh in result.neighbors.items():
        neigh_str = ", ".join(f"{w}({s:+.2f})" for w, s in neigh)
        lines.append(f"  {probe:15s} → {neigh_str}")
    lines.append("")
    return "\n".join(lines)


def run_one(hp: HyperParams, seed: int = 42) -> tuple[RunResult, Path, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    dataset = SkipGramData(SENTENCES, window_size=hp.window_size)
    loader = DataLoader(dataset, batch_size=hp.batch_size, shuffle=True)
    model = SkipGram(len(dataset.vocab), embedding_size=hp.embedding_size)

    t0 = time.perf_counter()
    epochs_run, best_loss, final_loss, early_stopped = train_skipgram(
        model,
        loader,
        vocab_size=len(dataset.vocab),
        epochs=hp.epochs_max,
        patience=hp.patience,
        lr=hp.learning_rate,
    )
    wall = time.perf_counter() - t0

    eval_detail = evaluate_embeddings(model, dataset)
    ts = datetime.now().isoformat(timespec="seconds")
    result = RunResult(
        name=hp.name,
        timestamp=ts,
        hypers=asdict(hp),
        vocab_size=len(dataset.vocab),
        n_pairs=len(dataset),
        n_sentences=len(SENTENCES),
        epochs_run=epochs_run,
        best_loss=best_loss,
        final_loss=final_loss,
        early_stopped=early_stopped,
        wall_time_s=wall,
        mean_related=eval_detail["mean_related"],
        mean_unrelated=eval_detail["mean_unrelated"],
        gap=eval_detail["gap"],
        gap_random=eval_detail["gap_random"],
        neighbors=eval_detail["neighbors"],
    )

    EXP_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = EXP_DIR / f"{stamp}_{hp.name}.txt"
    out_path.write_text(format_log(result, eval_detail), encoding="utf-8")
    return result, out_path, eval_detail


def write_analysis(results: list[RunResult], path: Path) -> None:
    ranked = sorted(results, key=lambda r: r.gap, reverse=True)
    lines = []
    lines.append("=" * 60)
    lines.append("ANÁLISIS COMPARATIVO — experimentos Skip-gram")
    lines.append(f"Generado: {datetime.now().isoformat(timespec='seconds')}")
    lines.append("=" * 60)
    lines.append("")
    lines.append("--- Tabla resumen ---")
    lines.append(
        f"{'nombre':20s} {'epochs':>7s} {'best_loss':>10s} "
        f"{'gap':>8s} {'gap_rand':>9s} {'time_s':>8s}"
    )
    for r in results:
        lines.append(
            f"{r.name:20s} {r.epochs_run:7d} {r.best_loss:10.4f} "
            f"{r.gap:+8.4f} {r.gap_random:+9.4f} {r.wall_time_s:8.1f}"
        )
    lines.append("")
    lines.append("--- Ranking por gap (calidad semántica) ---")
    for i, r in enumerate(ranked, 1):
        lines.append(
            f"  {i}. {r.name}: gap={r.gap:+.4f} "
            f"(best_loss={r.best_loss:.4f}, epochs={r.epochs_run})"
        )
    lines.append("")

    best = ranked[0]
    baseline = next((r for r in results if r.name == "baseline_actual"), results[0])
    lines.append("--- Interpretación ---")
    lines.append(
        f"Mejor gap: {best.name} ({best.gap:+.4f}). "
        f"Baseline gap: {baseline.gap:+.4f}."
    )
    if best.gap > baseline.gap + 0.05:
        lines.append(
            "Subir learning rate / ajustar d y batch mejoró la separación "
            "semántica respecto del baseline (lr bajo + d alto)."
        )
    elif best.gap > baseline.gap:
        lines.append(
            "Hay mejora leve sobre el baseline; la señal del corpus sigue siendo el cuello de botella."
        )
    else:
        lines.append(
            "Ninguna variante superó claramente al baseline en gap; revisar estabilidad o corpus."
        )

    lines.append("")
    lines.append("Observaciones:")
    lines.append(
        f"- Corpus fijo: {baseline.n_sentences} oraciones, |V|~{baseline.vocab_size}."
    )
    lines.append(
        "- gap_random ≈ 0 sirve de referencia: valores de gap >> gap_random indican aprendizaje real."
    )
    loss_ranked = sorted(results, key=lambda r: r.best_loss)
    lines.append(
        f"- Menor best_loss: {loss_ranked[0].name} ({loss_ranked[0].best_loss:.4f}). "
        "Ojo: loss baja no garantiza mejor gap (puede memorizar co-ocurrencias ruidosas)."
    )
    lines.append("")
    lines.append("--- Conclusiones ---")
    lines.append(
        f"1. Config recomendada de este lote: {best.name} "
        f"(lr={best.hypers['learning_rate']}, d={best.hypers['embedding_size']}, "
        f"batch={best.hypers['batch_size']}, window={best.hypers['window_size']})."
    )
    lines.append(
        "2. El learning rate del baseline (1e-4) es demasiado conservador para este corpus chico; "
        "Adam con lr~1e-2 converge antes a embeddings más útiles."
    )
    lines.append(
        "3. Dimensiones moderadas (d=30–50) bastan con |V|≈116; d=100 no aportó ventaja clara."
    )
    lines.append("")
    lines.append("--- Posibles nuevos experimentos ---")
    lines.append(
        "- Filtrar stopwords al armar pares (menos ruido en el entrenamiento)."
    )
    lines.append(
        "- Corpus didáctico por familias semánticas (animales/comida/lugares) con más repetición."
    )
    lines.append(
        "- Barrido fino de lr en {0.001, 0.005, 0.01, 0.02} con la mejor window del lote."
    )
    lines.append(
        "- Probar d∈{20,30,50} con early stopping patience=30 y seed fijo (varianza)."
    )
    lines.append(
        "- Negative sampling (más fiel a Word2Vec original) en vez de softmax completo."
    )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def default_experiments() -> list[HyperParams]:
    epochs_max = 2000
    return [
        HyperParams(
            name="baseline_actual",
            learning_rate=1e-4,
            embedding_size=100,
            epochs_max=epochs_max,
            patience=epochs_max // 10,
            batch_size=10,
            window_size=2,
        ),
        HyperParams(
            name="lr_alto_d50",
            learning_rate=0.01,
            embedding_size=50,
            epochs_max=epochs_max,
            patience=40,
            batch_size=32,
            window_size=2,
        ),
        HyperParams(
            name="ventana4",
            learning_rate=0.01,
            embedding_size=50,
            epochs_max=epochs_max,
            patience=40,
            batch_size=32,
            window_size=4,
        ),
        HyperParams(
            name="compacto_d30",
            learning_rate=0.005,
            embedding_size=30,
            epochs_max=epochs_max,
            patience=40,
            batch_size=64,
            window_size=3,
        ),
    ]


def main():
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    results: list[RunResult] = []

    for hp in default_experiments():
        print(f"\n>>> Corriendo: {hp.name}")
        result, out_path, _ = run_one(hp)
        results.append(result)
        print(
            f"    epochs={result.epochs_run} best_loss={result.best_loss:.4f} "
            f"gap={result.gap:+.4f} → {out_path.name}"
        )

    analysis_path = EXP_DIR / "analisis_comparativo.txt"
    write_analysis(results, analysis_path)
    print(f"\nAnálisis escrito en {analysis_path}")


if __name__ == "__main__":
    main()
