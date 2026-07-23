# Recorrido didáctico myslm

Cada notebook abre con **problema → idea → código**. Artefactos en `artifacts/{didactico,lavoz,bpe,bpe_lavoz}/`.

| Nb | Notebook | Problema | Idea | Sale |
|--|--|--|--|--|
| **01** | `notebooks/01_skipgram_didactico.ipynb` | One-hot no captura semántica; hace falta un espacio denso | Skip-gram + softmax: predecir contexto desde la central | `artifacts/didactico/skipgram_softmax.pt` |
| **02** | `notebooks/02_lavoz_negative_sampling.ipynb` | Softmax cuesta `O(\|V\|)`; no escala a La Voz | Negative sampling (`k ≪ \|V\|`) + streaming | `artifacts/lavoz/skipgram_ns_{smoke\|full}.pt` |
| **03** | `notebooks/03_bpe.ipynb` | Vocabulario por palabra → OOV y explosión de tipos | BPE: fusionar pares frecuentes → subwords | `artifacts/bpe/bpe_merges_*.json` |
| **04** | `notebooks/04_skipgram_bpe.ipynb` | Embeddings útiles sobre subwords del diario | Mismo Skip-gram NS, unidades = símbolos BPE | `artifacts/bpe_lavoz/skipgram_bpe_{smoke\|full}.pt` |
| **05** | `notebooks/05_visualizador.ipynb` | El modelo guarda vectores por subword, no por palabra | Componer palabra = media de subwords; mapa + analogías | `artifacts/bpe_lavoz/mapa_conceptos.png` |

## Dependencias entre notebooks

```text
01  (independiente)
02  necesita corpus
03  necesita corpus → merges
04  necesita merges de 03 (+ corpus)
05  necesita checkpoint de 04 (si no hay full, usa smoke versionado)
```

## Modo smoke vs full

Control: `MYSLM_MODE` en `.env` (ver `myslm/config.py`).

- **smoke:** límites de líneas/steps; minutos en GPU.
- **full:** corpus completo (nb2/nb4); decenas de minutos en GPU.

Informe con números de corridas: [`experiments/INFORME_FINAL.md`](../experiments/INFORME_FINAL.md).
