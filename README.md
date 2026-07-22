# myslm

Recorrido didáctico de **embeddings estáticos** (Word2Vec) sobre un corpus periodístico en español (La Voz), desde Skip-gram con softmax hasta BPE + negative sampling, con visualización de conceptos.

> El directorio local puede llamarse `miyslm` (typo histórico); el proyecto y las variables usan **`myslm`** / `MYSLM_MODE`.

## Serie de notebooks

| # | Notebook | Qué enseña |
|--|--|--|
| 1 | [`01_word2vec_skipgram_didactico.ipynb`](01_word2vec_skipgram_didactico.ipynb) | Skip-gram + softmax sobre corpus chico |
| 2 | [`02_word2vec_lavoz_negative_sampling.ipynb`](02_word2vec_lavoz_negative_sampling.ipynb) | Escala a La Voz con negative sampling |
| 3 | [`03_bpe_tokenizacion.ipynb`](03_bpe_tokenizacion.ipynb) | BPE from-scratch; guarda merges |
| 4 | [`04_skipgram_bpe_lavoz.ipynb`](04_skipgram_bpe_lavoz.ipynb) | Skip-gram sobre tokens BPE |
| 5 | [`05_visualizador_embeddings_bpe.ipynb`](05_visualizador_embeddings_bpe.ipynb) | Mapa 2D + analogías (palabra = media de subwords) |

```text
01 (softmax) → 02 (palabra+NS) → 03 (BPE) → 04 (embed BPE) → 05 (visualizar)
```

## Requisitos

- Python 3.10+
- Corpus La Voz en la raíz como `lavoztextodump.txt`
- GPU opcional pero recomendada para notebooks 2 y 4 en modo `full`

### Corpus

El dump viene comprimido en el repo (gzip, ~12 MB):

```bash
# desde la raíz del repo
gunzip -k -c data/lavoztextodump.txt.gz > lavoztextodump.txt
# o: gzip -dk data/lavoztextodump.txt.gz && mv data/lavoztextodump.txt .
```

SHA-256 del `.gz`: `55674b8e1277e9724197bec1b58a4865f1d78d669541b0c41ff52b84cb12c067`

El `.txt` sin comprimir (~35 MB) no se versiona (está en `.gitignore`).

### Instalación

```bash
python -m venv .venv
source .venv/bin/activate

# CPU
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu

# o CUDA (ejemplo cu128)
pip install -r requirements-cuda.txt
```

```bash
cp .env.example .env
# MYSLM_MODE=smoke   # desarrollo rápido
# MYSLM_MODE=full    # entrenamiento completo
```

## Smoke vs full

La variable **`MYSLM_MODE`** en `.env` controla límites de líneas, epochs y steps en las notebooks 2–4 (vía [`myslm_config.py`](myslm_config.py)).

| Modo | Uso |
|--|--|
| `smoke` | Andamiaje y pruebas (minutos) |
| `full` | Corrida completa (puede tardar decenas de minutos en GPU) |

Verificación previa al full:

```bash
python check_ready_full.py
```

Orden recomendado con `MYSLM_MODE=full`:

```text
01 → 02 → 03 → 04 → 05
```

No saltees 03 antes de 04 (hacen falta los merges) ni 04 antes de 05 (hace falta el checkpoint).

## Experimentos

- [`run_experiments.py`](run_experiments.py) — barrido Softmax (notebook 1 / corpus chico)
- [`run_experiments_bpe.py`](run_experiments_bpe.py) — barrido Skip-gram BPE (subset + early stop + CUDA)
- Resultados e informe: [`experiments/`](experiments/), en particular [`experiments/INFORME_FINAL.md`](experiments/INFORME_FINAL.md)

Ganador del barrido BPE (referencia): `batch1024` — `d=64`, `window=5`, `k_neg=5`, `lr=0.01`, `batch=1024`.

## Estructura

```text
myslm/
├── 01_…05_*.ipynb          # recorrido didáctico
├── myslm_config.py         # MYSLM_MODE smoke|full
├── bpe_codec.py            # encode/decode BPE
├── skipgram_bpe_train.py   # entrenamiento NS compartido
├── experiment_log.py
├── run_experiments*.py
├── check_ready_full.py
├── artifacts_*/            # merges, figuras (checkpoints .pt se regeneran)
└── experiments/            # logs e informes
```

## Licencia / uso académico

Material de estudio (doctorado / ML). El corpus periodístico se redistribuye solo como dump de texto comprimido para reproducibilidad didáctica; respetá los términos de la fuente original (La Voz).
