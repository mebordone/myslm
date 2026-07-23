"""Helper para logs de experimentos Word2Vec en experiments/."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Mapping


def write_experiment_log(
    name: str,
    *,
    notebook: str,
    device: str,
    hypers: Mapping[str, Any],
    data: Mapping[str, Any] | None = None,
    metrics: Mapping[str, Any] | None = None,
    artifacts: Mapping[str, Any] | None = None,
    notes: str | None = None,
    experiments_dir: str | Path = "experiments",
) -> Path:
    """Escribe un log de texto fechado y devuelve la ruta."""
    out_dir = Path(experiments_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = out_dir / f"{stamp}_{name}.txt"

    lines = [
        "=" * 60,
        f"EXPERIMENTO: {name}",
        f"fecha: {datetime.now().isoformat(timespec='seconds')}",
        f"notebook: {notebook}",
        f"device: {device}",
        "=" * 60,
        "",
        "--- Hiperparámetros ---",
    ]
    for k, v in hypers.items():
        lines.append(f"  {k}: {v}")

    if data:
        lines.extend(["", "--- Datos ---"])
        for k, v in data.items():
            lines.append(f"  {k}: {v}")

    if metrics:
        lines.extend(["", "--- Métricas ---"])
        for k, v in metrics.items():
            if isinstance(v, float):
                lines.append(f"  {k}: {v:.6g}")
            else:
                lines.append(f"  {k}: {v}")

    if artifacts:
        lines.extend(["", "--- Artefactos ---"])
        for k, v in artifacts.items():
            lines.append(f"  {k}: {v}")

    if notes:
        lines.extend(["", "--- Notas ---", notes.strip()])

    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
