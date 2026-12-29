VENV ?= .venv
PY := $(VENV)/bin/python
PORT ?= 8000
INSTALL_MINILM ?= 0

.PHONY: install install-minilm data run test lint eval benchmark docker-build docker-run

install:
	python3 -m venv "$(VENV)"
	"$(PY)" -m pip install -r requirements-dev.txt

install-minilm: install
	"$(PY)" -m pip install -r requirements-minilm.txt

data:
	"$(PY)" -m src.retrieval.dataset

run:
	"$(PY)" -m uvicorn src.api.app:app --port $(PORT)

test:
	EMBEDDING_PROVIDER=local-hash LLM_PROVIDER=stub "$(PY)" -m pytest

lint:
	"$(PY)" -m ruff check .

eval:
	"$(PY)" -m src.eval

benchmark:
	"$(PY)" -m src.eval --benchmark

docker-build:
	docker build --build-arg INSTALL_MINILM=$(INSTALL_MINILM) -t jobpulse:latest .

docker-run:
	docker run --rm -p 127.0.0.1:$(PORT):8000 jobpulse:latest
