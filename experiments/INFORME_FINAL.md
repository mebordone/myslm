# Informe final — serie myslm (Word2Vec + BPE)

**Proyecto:** `myslm` (carpeta workspace: `miyslm`)  
**Fecha:** 2026-07-22  
**Modo de control:** `MYSLM_MODE` en `.env` (`smoke` | `full`)

## Serie de notebooks

| # | Notebook | Rol |
|--|--|--|
| 1 | `notebooks/01_skipgram_didactico.ipynb` | Softmax Skip-gram didáctico |
| 2 | `notebooks/02_lavoz_negative_sampling.ipynb` | La Voz palabra + negative sampling |
| 3 | `notebooks/03_bpe.ipynb` | Solo BPE → `artifacts/bpe/bpe_merges_*.json` |
| 4 | `notebooks/04_skipgram_bpe.ipynb` | Skip-gram NS sobre BPE |
| 5 | `notebooks/05_visualizador.ipynb` | Mapa + analogías (vectores compuestos) |

## Cómo correr full

```text
1. En .env: MYSLM_MODE=full
2. Ejecutar en orden: notebooks/01 → 02 → 03 → 04 → 05
3. No saltear 03 antes de 04 (merges) ni 04 antes de 05 (checkpoint)
4. Opcional: python scripts/check_ready_full.py
```

Para desarrollo: `MYSLM_MODE=smoke` (límites de líneas/steps).

## Barrido Skip-gram BPE (`scripts/run_experiments_bpe.py`)

Protocolo: CUDA, `MAX_LINES=1500`, `MAX_STEPS=600`, early stop, encode BPE cacheado.

| Rank | Config | gap | time_s |
|--|--|--|--|
| 1 | **batch1024** (d=64, w=5, k=5, lr=0.01, batch=1024) | **+0.093** | 1.0 |
| 2 | d50_w5_k5 | +0.070 | 0.8 |
| 3 | lr_alto | +0.056 | 0.8 |

Detalle: `experiments/analisis_bpe_sweep.txt`.

**Ganador usado en nb4:** `embedding_dim=64`, `window_size=5`, `num_negatives=5`, `lr=0.01`, `batch_size=1024`.

## Resultados de corridas clave

### Nb1 (didáctico, compacto_d30)
- gap ≈ +0.46, early stop ~414 epochs — ver logs previos / `artifacts/didactico/`.

### Nb2 (palabra + NS)
- Hypers: d=100, w=5, k=10, lr=0.01, stopwords on, epochs=5 (full).
- Mode vía `myslm.config`.

### Nb3 (BPE)
- Smoke validado: merges 500 en ~2 s.
- Full: merges 500/2000/5000 en `artifacts/bpe/` (usar preferente 2000 para nb4).

### Nb4 full (ganador del sweep)
- `MYSLM_MODE=full`, merges 2000, 3 epochs, CUDA.
- encode+vocab ≈ 74 s (cache por tipo de palabra).
- ~190k batches, ~195M pares, loss≈2.61, **gap=+0.11**, ~6 min train.
- Artefacto: `artifacts/bpe_lavoz/skipgram_bpe_full.pt`

### Nb5
- Carga full si existe; compone palabra = media de subwords.
- Mapa: `artifacts/bpe_lavoz/mapa_conceptos.png`
- Analogías: útiles como demo; en corpus periodístico son frágiles.

## Conclusiones

1. Un solo interruptor `.env` evita hardcodes de smoke/full.
2. Barridos en **subset + early stop + CUDA** eligen hypers antes del full caro.
3. BPE encode en Python es el cuello de botella: **cache por palabra** y reuso de `id_lines` lo hacen viable.
4. Batch grande (1024) ganó el sweep gap/tiempo en subset.
5. El visualizador debe vivir **después** del embedding BPE (nb4→nb5).

## Aprendizajes

- Loss de NS no se compara 1:1 entre distintos `k`/ventanas.
- Gap con pocas pares related/unrelated es ruidoso; ampliar listas mejora estabilidad.
- Analogías Word2Vec + BPE compuesto ≠ garantía de razonamiento semántico.

## Mejoras posibles

- Ampliar pares de evaluación La Voz + normalización ortográfica.
- Early stop por epoch en full (hoy el full de nb4 corre los 3 epochs).
- Acelerar BPE (numba / merges indexados).
- Ablation stopwords on/off con seed fijo.

## Artefactos y tooling

| Pieza | Path |
|--|--|
| Config | `myslm/config.py`, `.env` / `.env.example` |
| BPE codec | `myslm/bpe.py` |
| Train NS BPE | `myslm/train_skipgram_bpe.py` |
| Barrido | `scripts/run_experiments_bpe.py` |
| Ready-for-full | `scripts/check_ready_full.py` |
| Logs | `experiments/`, `experiments/bpe_sweep/` |
