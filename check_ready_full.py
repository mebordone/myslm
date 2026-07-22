#!/usr/bin/env python3
"""Verifica que el andamiaje myslm esté listo para MYSLM_MODE=full (no entrena)."""

from __future__ import annotations

import ast
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
errors: list[str] = []
warns: list[str] = []


def ok(msg: str):
    print(f"  OK  {msg}")


def fail(msg: str):
    errors.append(msg)
    print(f" FAIL {msg}")


def warn(msg: str):
    warns.append(msg)
    print(f" WARN {msg}")


def main() -> int:
    print("=== check_ready_full (myslm) ===\n")

    # 1 deps
    print("[1] Dependencias")
    for mod in ("dotenv", "torch", "sklearn", "matplotlib", "nbformat"):
        try:
            __import__(mod if mod != "dotenv" else "dotenv")
            ok(mod)
        except ImportError:
            fail(f"falta módulo {mod}")
    try:
        import torch

        if torch.cuda.is_available():
            ok(f"CUDA: {torch.cuda.get_device_name(0)}")
        else:
            warn("CUDA no disponible — full en CPU será muy lento")
    except Exception as e:
        fail(f"torch: {e}")

    # 2 config
    print("\n[2] Config .env")
    if not (ROOT / ".env.example").exists():
        fail("falta .env.example")
    else:
        ok(".env.example")
    if not (ROOT / ".env").exists():
        fail("falta .env")
    else:
        ok(".env")
    if not (ROOT / "myslm_config.py").exists():
        fail("falta myslm_config.py")
    else:
        # test full mode without mutating user's .env permanently
        os.environ["MYSLM_MODE"] = "full"
        # reload
        import importlib

        import myslm_config as cfg

        importlib.reload(cfg)
        if cfg.is_smoke():
            fail("con MYSLM_MODE=full, is_smoke() debería ser False")
        else:
            ok(f"MODE={cfg.MODE} is_smoke={cfg.is_smoke()}")

    # 3 corpus
    print("\n[3] Corpus")
    corpus = ROOT / "lavoztextodump.txt"
    if corpus.exists() and corpus.stat().st_size > 1000:
        ok(f"{corpus.name} ({corpus.stat().st_size/1e6:.1f} MB)")
    else:
        fail("falta lavoztextodump.txt")

    # 4 notebooks
    print("\n[4] Notebooks")
    required = [
        "01_word2vec_skipgram_didactico.ipynb",
        "02_word2vec_lavoz_negative_sampling.ipynb",
        "03_bpe_tokenizacion.ipynb",
        "04_skipgram_bpe_lavoz.ipynb",
        "05_visualizador_embeddings_bpe.ipynb",
    ]
    for name in required:
        p = ROOT / name
        if not p.exists():
            fail(f"falta {name}")
            continue
        text = p.read_text(encoding="utf-8")
        ok(name)
        if name.startswith("02") or name.startswith("03") or name.startswith("04"):
            if "myslm_config" not in text:
                fail(f"{name} no importa myslm_config")
            else:
                ok(f"  {name} usa myslm_config")
        if name.startswith("02") and "SMOKE_TEST = False" in text and "cfg.is_smoke" not in text:
            fail("nb2 todavía hardcodea SMOKE_TEST=False sin cfg")
        if name.startswith("03") and "SkipGramNS" in text and "parte 4" not in text.lower():
            # skip-gram serio no debería estar; permitir menciones
            if "train_skipgram" in text or "MAX_STEPS = 1500" in text:
                warn("nb3 parece aún entrenar Skip-gram serio")
        if name.startswith("05") and "word_vector" not in text:
            fail("nb5 sin word_vector / composición")

    # 5 sweep
    print("\n[5] Barrido BPE")
    analysis = ROOT / "experiments" / "analisis_bpe_sweep.txt"
    if analysis.exists():
        t = analysis.read_text(encoding="utf-8")
        if "nombre:" in t and "embedding_dim:" in t:
            ok("analisis_bpe_sweep.txt con ganador")
        else:
            fail("analisis_bpe_sweep.txt incompleto")
    else:
        fail("falta experiments/analisis_bpe_sweep.txt — corré run_experiments_bpe.py")

    # 6 artifact contracts (presence for full path; smoke may exist)
    print("\n[6] Contratos de artefactos")
    merges = list((ROOT / "artifacts_bpe").glob("bpe_merges_*.json")) if (ROOT / "artifacts_bpe").exists() else []
    if merges:
        ok(f"merges BPE: {[p.name for p in merges]}")
    else:
        warn("aún no hay merges (se crean al correr nb3)")
    # full ckpt may not exist yet — warn not fail for readiness of scaffolding
    full_ckpt = ROOT / "artifacts_bpe_lavoz" / "skipgram_bpe_full.pt"
    if full_ckpt.exists():
        ok("skipgram_bpe_full.pt presente")
    else:
        warn("skipgram_bpe_full.pt aún no existe (se crea con nb4 en MODE=full)")

    # 7 helpers
    print("\n[7] Helpers")
    for f in ("experiment_log.py", "bpe_codec.py", "skipgram_bpe_train.py", "run_experiments_bpe.py"):
        if (ROOT / f).exists():
            ok(f)
        else:
            fail(f"falta {f}")

    # 8 informe
    print("\n[8] Informe")
    informe = ROOT / "experiments" / "INFORME_FINAL.md"
    if informe.exists():
        t = informe.read_text(encoding="utf-8")
        if "MYSLM_MODE=full" in t or "Cómo correr full" in t:
            ok("INFORME_FINAL con instrucciones full")
        else:
            warn("INFORME_FINAL sin sección 'Cómo correr full' aún")
    else:
        warn("falta INFORME_FINAL.md")

    print("\n[device reminder]")
    try:
        import importlib
        from dotenv import load_dotenv

        # restaurar MODE desde .env (sin dejar el override de la prueba full)
        os.environ.pop("MYSLM_MODE", None)
        load_dotenv(ROOT / ".env", override=True)
        import myslm_config as cfg2
        importlib.reload(cfg2)
        d = cfg2.device()
        print(f"  .env actual MYSLM_MODE={cfg2.MODE} device={d}")
        print("  Nb2/Nb4 full pueden tardar decenas de minutos en GPU.")
        print("  Orden full: 01 → 02 → 03 → 04 → 05")
    except Exception as e:
        warn(str(e))

    print("\n=== Resumen ===")
    if errors:
        print(f"{len(errors)} error(es):")
        for e in errors:
            print(f"  - {e}")
        print("NO listo para full.")
        return 1
    print("Andamiaje OK para poner MYSLM_MODE=full y correr 01→05 en orden.")
    if warns:
        print(f"({len(warns)} advertencia(s))")
    return 0


if __name__ == "__main__":
    sys.exit(main())
