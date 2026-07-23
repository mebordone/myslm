#!/usr/bin/env python3
"""Barrido acotado de hiperparámetros Skip-gram BPE (subset La Voz, CUDA, early stop)."""

from __future__ import annotations

import sys
import time
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from myslm.logging_utils import write_experiment_log
from myslm.bpe import load_merges
from myslm import config as cfg
from myslm.train_skipgram_bpe import TrainConfig, build_sym_vocab, train_skipgram_bpe

EXP_DIR = ROOT / "experiments" / "bpe_sweep"
EXP_DIR.mkdir(parents=True, exist_ok=True)

MERGES_CANDIDATES = [
    ROOT / "artifacts" / "bpe" / "bpe_merges_2000.json",
    ROOT / "artifacts" / "bpe" / "bpe_merges_5000.json",
    ROOT / "artifacts" / "bpe" / "bpe_merges_500.json",
]

# Subset más chico que 5000 para que el encode BPE (Python) sea viable
SWEEP_MAX_LINES = 1500
SWEEP_MAX_STEPS = 600


def pick_merges() -> Path:
    for p in MERGES_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError(
        "No hay merges BPE. Corré primero notebooks/03_bpe.ipynb (full o smoke)."
    )


TRIALS = [
    {"name": "baseline_compact", "embedding_dim": 64, "window_size": 3, "num_negatives": 5, "lr": 0.01, "batch_size": 512},
    {"name": "d100_w5_k10", "embedding_dim": 100, "window_size": 5, "num_negatives": 10, "lr": 0.01, "batch_size": 512},
    {"name": "d50_w5_k5", "embedding_dim": 50, "window_size": 5, "num_negatives": 5, "lr": 0.01, "batch_size": 512},
    {"name": "lr_alto", "embedding_dim": 64, "window_size": 5, "num_negatives": 5, "lr": 0.05, "batch_size": 512},
    {"name": "lr_bajo", "embedding_dim": 64, "window_size": 5, "num_negatives": 5, "lr": 0.005, "batch_size": 512},
    {"name": "batch1024", "embedding_dim": 64, "window_size": 5, "num_negatives": 5, "lr": 0.01, "batch_size": 1024},
    {"name": "w3_k10", "embedding_dim": 64, "window_size": 3, "num_negatives": 10, "lr": 0.01, "batch_size": 512},
    {"name": "d100_w3_k5", "embedding_dim": 100, "window_size": 3, "num_negatives": 5, "lr": 0.01, "batch_size": 512},
]


def main():
    # unbuffered prints
    sys.stdout.reconfigure(line_buffering=True)

    merges_path = pick_merges()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"merges={merges_path}")
    print(f"device={device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    merges = load_merges(merges_path)
    corpus = cfg.corpus_path()
    cfg.ensure_corpus()
    print(f"Pre-encode corpus MAX_LINES={SWEEP_MAX_LINES} (compartido por todos los trials)...")
    t0 = time.perf_counter()
    vocab_cache = build_sym_vocab(
        corpus,
        merges,
        SWEEP_MAX_LINES,
        min_count=3,
        max_vocab=8000,
        filter_stopwords=True,
    )
    print(
        f"Cache listo en {time.perf_counter()-t0:.1f}s | "
        f"|V|={len(vocab_cache['sym2idx'])} lines_ids={len(vocab_cache['id_lines'])}"
    )

    results = []
    for trial in TRIALS:
        name = trial["name"]
        print(f"\n===== {name} =====", flush=True)
        cfg = TrainConfig(
            merges_path=str(merges_path),
            corpus_path=str(corpus),
            max_lines=SWEEP_MAX_LINES,
            embedding_dim=trial["embedding_dim"],
            window_size=trial["window_size"],
            num_negatives=trial["num_negatives"],
            batch_size=trial["batch_size"],
            lr=trial["lr"],
            epochs=1,
            max_steps=SWEEP_MAX_STEPS,
            early_stop_patience=3,
            early_stop_every=100,
            device=device,
            log_every=200,
        )
        out = train_skipgram_bpe(cfg, vocab_cache=vocab_cache)
        row = {
            "name": name,
            "gap": out["gap"],
            "gap_rand": out["gap_rand"],
            "avg_loss": out["avg_loss"],
            "train_time_s": out["train_time_s"],
            "n_batches": out["n_batches"],
            "stopped_early": out["stopped_early"],
            **{k: trial[k] for k in ("embedding_dim", "window_size", "num_negatives", "lr", "batch_size")},
        }
        results.append(row)
        write_experiment_log(
            name,
            notebook="run_experiments_bpe.py",
            device=out["device"],
            hypers={
                **trial,
                "max_steps": SWEEP_MAX_STEPS,
                "max_lines": SWEEP_MAX_LINES,
                "merges": merges_path.name,
            },
            data={"vocab_size": out["vocab_size"], "n_pairs": out["n_pairs"]},
            metrics={
                "avg_loss": out["avg_loss"],
                "gap": out["gap"],
                "gap_rand": out["gap_rand"],
                "train_time_s": out["train_time_s"],
                "n_batches": out["n_batches"],
            },
            experiments_dir=EXP_DIR,
            notes="Barrido subset BPE Skip-gram; ranking por gap. Encode cacheado.",
        )
        print(
            f"  gap={out['gap']:+.4f}  loss={out['avg_loss']:.4f}  "
            f"time={out['train_time_s']:.1f}s  batches={out['n_batches']}",
            flush=True,
        )

    ranked = sorted(
        results,
        key=lambda r: (-(r["gap"] if r["gap"] == r["gap"] else -1e9), r["train_time_s"]),
    )
    winner = ranked[0]
    analysis = ROOT / "experiments" / "analisis_bpe_sweep.txt"
    lines = [
        "=" * 60,
        "ANÁLISIS COMPARATIVO — Skip-gram BPE (subset)",
        f"Generado: {datetime.now().isoformat(timespec='seconds')}",
        f"merges: {merges_path.name}",
        f"device: {device}",
        f"protocolo: MAX_LINES={SWEEP_MAX_LINES}, MAX_STEPS={SWEEP_MAX_STEPS}, "
        "early_stop patience=3 cada 100 steps, encode cacheado",
        "=" * 60,
        "",
        "--- Tabla resumen ---",
        f"{'nombre':20s} {'gap':>8s} {'gap_r':>8s} {'loss':>8s} {'time_s':>8s} {'steps':>6s}  d  w  k    lr  batch",
    ]
    for r in ranked:
        lines.append(
            f"{r['name']:20s} {r['gap']:+8.4f} {r['gap_rand']:+8.4f} {r['avg_loss']:8.4f} "
            f"{r['train_time_s']:8.1f} {r['n_batches']:6d}  "
            f"{r['embedding_dim']:3d} {r['window_size']:2d} {r['num_negatives']:2d} "
            f"{r['lr']:5.3f} {r['batch_size']:5d}"
        )
    lines.extend(["", "--- Ranking por gap ---"])
    for i, r in enumerate(ranked, 1):
        lines.append(f"  {i}. {r['name']}: gap={r['gap']:+.4f} time={r['train_time_s']:.1f}s")
    lines.extend(
        [
            "",
            "--- Ganador ---",
            f"nombre: {winner['name']}",
            f"embedding_dim: {winner['embedding_dim']}",
            f"window_size: {winner['window_size']}",
            f"num_negatives: {winner['num_negatives']}",
            f"lr: {winner['lr']}",
            f"batch_size: {winner['batch_size']}",
            f"gap: {winner['gap']:+.6f}",
            f"train_time_s: {winner['train_time_s']:.2f}",
            "",
            "Pegar estos valores como defaults full en notebooks/04_skipgram_bpe.ipynb.",
            "",
        ]
    )
    analysis.write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\nEscrito: {analysis}")


if __name__ == "__main__":
    main()
