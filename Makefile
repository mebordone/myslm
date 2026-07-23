.PHONY: setup check sweep-bpe smoke-nb3

setup:
	bash scripts/setup.sh

check:
	.venv/bin/python scripts/check_ready_full.py

sweep-bpe:
	.venv/bin/python scripts/run_experiments_bpe.py

smoke-nb3:
	@echo "Ejecutá notebooks/03_bpe.ipynb con MYSLM_MODE=smoke (Jupyter o nbclient)."
	MYSLM_MODE=smoke .venv/bin/python -c "import nbformat; from nbclient import NotebookClient; from pathlib import Path; p=Path('notebooks/03_bpe.ipynb'); nb=nbformat.read(p, as_version=4); NotebookClient(nb, timeout=600, kernel_name='python3', resources={'metadata':{'path':str(Path.cwd())}}).execute(); nbformat.write(nb, p); print('nb3 smoke OK')"
