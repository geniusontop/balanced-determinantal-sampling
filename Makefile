PYTHON := $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
export PYTHONPATH := src
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export MPLBACKEND := Agg
export SOURCE_DATE_EPOCH := 0
REPLAY ?= build/replay

.PHONY: setup test check-data smoke reproduce-results reproduce-full

setup:
	python3 -m venv .venv
	.venv/bin/python -m pip install -r requirements.lock
	.venv/bin/python -m pip install --no-build-isolation --no-deps -e .
	.venv/bin/python -m pip check

test:
	$(PYTHON) -m pytest -q

check-data:
	sha256sum -c checksums.sha256

smoke:
	$(PYTHON) scripts/verify_math.py --output build/smoke/raw/math.json
	$(PYTHON) scripts/verify_survey.py --output build/smoke/raw/survey.json
	$(PYTHON) scripts/scaling.py smoke --output build/smoke/raw/scaling-smoke.json
	$(PYTHON) scripts/analyze_math.py --mode smoke --raw build/smoke/raw --out build/smoke/outputs

reproduce-results: check-data
	$(PYTHON) scripts/verify_survey.py --output build/verification/survey.json
	cmp results/raw/survey.json build/verification/survey.json
	$(PYTHON) scripts/analyze_math.py --raw results/raw --out outputs

reproduce-full: check-data
	$(PYTHON) scripts/verify_math.py --output $(REPLAY)/raw/math.json
	$(PYTHON) scripts/verify_survey.py --output $(REPLAY)/raw/survey.json
	$(PYTHON) scripts/scaling.py main --output $(REPLAY)/raw/scaling-main.json
	$(PYTHON) scripts/compare_math.py $(REPLAY)
	$(PYTHON) scripts/analyze_math.py --raw $(REPLAY)/raw --out $(REPLAY)/outputs
