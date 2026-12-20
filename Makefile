PYTHON ?= python
PROFILE ?= smoke
WORKERS ?= 1
OUT ?= runs/$(PROFILE)
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1

.PHONY: install docs check demo quick audit verify pilot calibration smoke case plan main ablation paper reported render qwen-demo all figures tables

install:
	$(PYTHON) -m pip install -e ".[all,docs]"

docs:
	$(PYTHON) scripts/verify_docs.py
	$(PYTHON) scripts/export_readme.py --out runs/README.html

check:
	$(PYTHON) scripts/verify_docs.py
	$(PYTHON) -m ruff check cordon tests scripts reproduce.py
	$(PYTHON) -m ruff format --check cordon tests scripts reproduce.py
	$(PYTHON) -m pytest -q

quick:
	$(PYTHON) -m cordon episode --config configs/quick.toml --scenario S3 --seed 7 --out runs/quick

demo:
	$(PYTHON) -m cordon episode --scenario S6 --seed 7 --out runs/demo

audit:
	$(PYTHON) -m cordon audit --out runs/appendix_e.json
	$(PYTHON) -m cordon inspect --scenario S6 --seed 7 --out runs/scene.json

verify:
	$(PYTHON) scripts/verify_docs.py
	$(PYTHON) scripts/verify_artifacts.py
	$(PYTHON) scripts/verify_bundle.py

smoke case pilot:
	$(PYTHON) reproduce.py --profile $@ --workers $(WORKERS)

plan:
	$(PYTHON) reproduce.py --profile paper --dry-run

all:
	$(PYTHON) reproduce.py --profile $(PROFILE) --out $(OUT) --workers $(WORKERS)

main ablation calibration:
	$(PYTHON) reproduce.py --profile $(PROFILE) --out $(OUT) --workers $(WORKERS) --stages $@

paper:
	$(PYTHON) reproduce.py --profile paper

reported figures tables:
	$(PYTHON) reproduce.py --reported

render:
	$(PYTHON) reproduce.py --render-only --out $(OUT)

qwen-demo:
	$(PYTHON) reproduce.py --qwen-demo --download
