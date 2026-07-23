# myslm

Recorrido didáctico de **embeddings estáticos** (Word2Vec) sobre un corpus periodístico en español (La Voz): Softmax → negative sampling → BPE → embeddings subword → visualización.

> Nombre del proyecto: **myslm** (la carpeta local puede figurar como `miyslm`).

## Quickstart

```bash
git clone https://github.com/mebordone/myslm.git
cd myslm
./scripts/setup.sh
source .venv/bin/activate
make check
```

Abrí las notebooks en orden, o solo el visualizador (usa el checkpoint **smoke** versionado):

```bash
# Jupyter / VS Code → notebooks/05_visualizador.ipynb
```

Guía pedagógica corta: [`docs/RECORRIDO.md`](docs/RECORRIDO.md).  
Informe de corridas: [`experiments/INFORME_FINAL.md`](experiments/INFORME_FINAL.md).

## Serie de notebooks

| # | Notebook | Qué enseña |
|--|--|--|
| 1 | [`notebooks/01_skipgram_didactico.ipynb`](notebooks/01_skipgram_didactico.ipynb) | Skip-gram + softmax (corpus chico) |
| 2 | [`notebooks/02_lavoz_negative_sampling.ipynb`](notebooks/02_lavoz_negative_sampling.ipynb) | La Voz + negative sampling |
| 3 | [`notebooks/03_bpe.ipynb`](notebooks/03_bpe.ipynb) | BPE; guarda merges |
| 4 | [`notebooks/04_skipgram_bpe.ipynb`](notebooks/04_skipgram_bpe.ipynb) | Skip-gram sobre BPE |
| 5 | [`notebooks/05_visualizador.ipynb`](notebooks/05_visualizador.ipynb) | Mapa 2D + analogías |

```text
01 → 02 → 03 → 04 → 05
```

Ejecutá con cwd = raíz del repo (o usá la celda bootstrap de cada notebook si el kernel arranca en `notebooks/`).

## Smoke vs full

`MYSLM_MODE` en [`.env`](.env.example) (`smoke` | `full`). Opcional: `MYSLM_CORPUS`, `MYSLM_SEED`.

| Modo | Uso |
|--|--|
| `smoke` | Desarrollo (límites de líneas/steps) |
| `full` | Entrenamiento completo |

```bash
make check          # andamiaje listo para full
make sweep-bpe      # barrido hypers BPE (subset CUDA)
```

Orden full: `MYSLM_MODE=full` y ejecutar **01 → 02 → 03 → 04 → 05**.

### Tiempos orientativos (referencia)

| Paso | Smoke (GPU RTX 3090) | Full (GPU RTX 3090) | CPU (orden de mag.) |
|--|--|--|--|
| Nb1 Softmax | ~5 s | igual (corpus chico) | ~5–30 s |
| Nb2 La Voz NS | ~1–2 min | ~8–12 min | horas |
| Nb3 BPE | ~1–3 min | ~1–2 min (5000 merges) | similar (Python) |
| Nb4 Skip-gram BPE | ~1–2 min | ~6–10 min | muy lento |
| Nb5 visualizador | segundos | segundos | segundos |
| Barrido BPE | — | ~1–2 min (subset cacheado) | — |

CPU en nb2/nb4 full no es práctico; preferí GPU o quedate en `smoke`.

## Corpus

```bash
# lo hace setup.sh; manual:
gzip -dc data/lavoztextodump.txt.gz > lavoztextodump.txt
```

SHA-256 del `.gz`: `55674b8e1277e9724197bec1b58a4865f1d78d669541b0c41ff52b84cb12c067`

## Instalación (detalle)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
# o CUDA: pip install -r requirements-cuda.txt
cp -n .env.example .env
```

## Experimentos

- [`scripts/run_experiments.py`](scripts/run_experiments.py) — Softmax (nb1)
- [`scripts/run_experiments_bpe.py`](scripts/run_experiments_bpe.py) — Skip-gram BPE
- Análisis canónicos en [`experiments/`](experiments/); logs crudos en `experiments/archive/`

Ganador BPE de referencia: **batch1024** (`d=64`, `window=5`, `k=5`, `lr=0.01`, `batch=1024`).

## Estructura

```text
myslm/
├── notebooks/01_…05_*.ipynb
├── myslm/                 # paquete (config, bpe, train, logging)
├── scripts/               # setup, check_ready_full, barridos
├── data/lavoztextodump.txt.gz
├── artifacts/{didactico,lavoz,bpe,bpe_lavoz}/
├── artifacts/bpe_lavoz/skipgram_bpe_smoke.pt   # nb5 sin reentrenar
├── docs/RECORRIDO.md
└── experiments/
```

Imports típicos:

```python
from myslm import config as cfg
from myslm.logging_utils import write_experiment_log
from myslm.bpe import load_merges
```

## Licencia

MIT — ver [`LICENSE`](LICENSE). El dump de La Voz se incluye comprimido solo para reproducibilidad didáctica; respetá los términos de la fuente.
