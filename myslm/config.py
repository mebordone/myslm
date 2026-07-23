"""Configuración global myslm: MYSLM_MODE=smoke|full vía .env."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

MODE = os.getenv("MYSLM_MODE", "smoke").strip().lower()
if MODE not in ("smoke", "full"):
    raise ValueError(f"MYSLM_MODE inválido: {MODE!r} (use smoke|full)")

FORCE_CPU = os.getenv("MYSLM_FORCE_CPU", "false").strip().lower() in (
    "1",
    "true",
    "yes",
)

SEED = int(os.getenv("MYSLM_SEED", "42"))


def is_smoke() -> bool:
    return MODE == "smoke"


def is_full() -> bool:
    return MODE == "full"


def corpus_path() -> Path:
    """Ruta al corpus; override con MYSLM_CORPUS (relativa a ROOT o absoluta)."""
    raw = os.getenv("MYSLM_CORPUS", "lavoztextodump.txt").strip()
    p = Path(raw)
    if not p.is_absolute():
        p = ROOT / p
    return p


def ensure_corpus() -> Path:
    """Devuelve el path del corpus o lanza FileNotFoundError con hint de setup."""
    p = corpus_path()
    if p.exists() and p.stat().st_size > 1000:
        return p
    gz = ROOT / "data" / "lavoztextodump.txt.gz"
    hint = (
        f"Corpus no encontrado: {p}\n"
        "  Ejecutá: ./scripts/setup.sh\n"
        "  o: gzip -dc data/lavoztextodump.txt.gz > lavoztextodump.txt"
    )
    if gz.exists():
        raise FileNotFoundError(hint)
    raise FileNotFoundError(hint + f"\n  También falta {gz}")


def device():
    import torch

    if FORCE_CPU:
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def nb2_profile():
    """Perfil smoke/full para notebook 2 (palabra + NS)."""
    if is_smoke():
        return {
            "MAX_LINES": 2000,
            "EPOCHS": 1,
            "MAX_STEPS": 200,
            "LOG_EVERY": 20,
            "MAX_VOCAB_CAP": 5000,
        }
    return {
        "MAX_LINES": None,
        "EPOCHS": 5,
        "MAX_STEPS": None,
        "LOG_EVERY": 200,
        "MAX_VOCAB_CAP": None,
    }


def nb3_profile():
    """Perfil smoke/full para notebook 3 (solo BPE)."""
    if is_smoke():
        return {
            "MAX_LINES": 1000,
            "MAX_WORD_TYPES": 3000,
            "MERGE_SIZES": (500,),
        }
    return {
        "MAX_LINES": 5000,
        "MAX_WORD_TYPES": 10000,
        "MERGE_SIZES": (500, 2000, 5000),
    }


def nb4_profile():
    """Perfil smoke/full para notebook 4 (Skip-gram BPE). Hypers base; el sweep puede sobreescribir."""
    if is_smoke():
        return {
            "MAX_LINES": 3000,
            "EPOCHS": 1,
            "MAX_STEPS": 500,
            "LOG_EVERY": 50,
            "EARLY_STOP_PATIENCE": 3,
            "EARLY_STOP_EVERY": 100,
        }
    return {
        "MAX_LINES": None,
        "EPOCHS": 3,
        "MAX_STEPS": None,
        "LOG_EVERY": 200,
        "EARLY_STOP_PATIENCE": 2,
        "EARLY_STOP_EVERY": None,  # por epoch
    }


def print_banner(notebook: str):
    dev = device()
    print(f"notebook={notebook}")
    print(f"MYSLM_MODE={MODE}  (smoke={is_smoke()})")
    print(f"SEED={SEED}")
    print(f"corpus={corpus_path()}")
    print(f"device={dev}")
    if str(dev) == "cuda":
        import torch

        print(f"GPU: {torch.cuda.get_device_name(0)}")
