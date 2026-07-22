.PHONY: setup check sweep-bpe smoke-nb3

setup:
	bash scripts/setup.sh

check:
	.venv/bin/python check_ready_full.py

sweep-bpe:
	.venv/bin/python run_experiments_bpe.py

smoke-nb3:
	@echo "Ejecutá 03_bpe_tokenizacion.ipynb con MYSLM_MODE=smoke (Jupyter o nbclient)."
	MYSLM_MODE=smoke .venv/bin/python -c "import nbformat; from nbclient import NotebookClient; from pathlib import Path; p=Path('03_bpe_tokenizacion.ipynb'); nb=nbformat.read(p, as_version=4); NotebookClient(nb, timeout=600, kernel_name='python3', resources={'metadata':{'path':str(Path.cwd())}}).execute(); nbformat.write(nb, p); print('nb3 smoke OK')"
