.PHONY: help install test check run run-cached report img web jupyter docker-build docker-pipeline docker-web docker-jupyter docker-test clean

PYTHON ?= python3
UV ?= $(shell command -v uv 2>/dev/null)

help:
	@echo "Available commands:"
	@echo "  make install         Install project dependencies via uv or pip"
	@echo "  make test            Run unit test suite"
	@echo "  make check           Compile check modules and run test suite"
	@echo "  make run             Execute full analysis pipeline (with scraping fallback)"
	@echo "  make run-cached      Execute pipeline using cached dataset (no scraping)"
	@echo "  make report          Generate academic statistical markdown report"
	@echo "  make img             Regenerate publication-grade figures into img/"
	@echo "  make web             Launch interactive FastAPI web workbench on port 8000"
	@echo "  make jupyter         Launch interactive JupyterLab on port 8888"
	@echo "  make docker-build    Build Docker container images"
	@echo "  make docker-pipeline Run pipeline inside Docker container"
	@echo "  make docker-web      Start interactive web workbench inside Docker container"
	@echo "  make docker-jupyter  Start JupyterLab service inside Docker container"
	@echo "  make docker-test     Run unit test suite inside Docker container"
	@echo "  make clean           Remove temporary cache files and artifacts"

install:
ifdef UV
	uv pip install -r requirements.txt
else
	$(PYTHON) -m pip install -r requirements.txt
endif

test:
	$(PYTHON) -m unittest discover tests -v

check:
	$(PYTHON) -m py_compile main.py src/*.py helper/*.py tests/*.py
	$(PYTHON) -m unittest discover tests -v

run:
	$(PYTHON) main.py

run-cached:
	$(PYTHON) main.py --no-scrape

report:
	$(PYTHON) main.py --no-scrape --report data/statistical_report.md

img:
	$(PYTHON) -m src.visualization --input data/reddit_datascience_clean.csv --output-dir img

web:
	$(PYTHON) -m src.webapp --host 127.0.0.1 --port 8000

jupyter:
	jupyter lab --port 8888

docker-build:
	docker compose build

docker-pipeline:
	docker compose up pipeline

docker-web:
	docker compose up web

docker-jupyter:
	docker compose up jupyter

docker-test:
	docker compose run --rm test

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name ".ipynb_checkpoints" -exec rm -rf {} +
