# Makefile for the TECH 510 course site (MkDocs + Jupyter notebooks)
SHELL := /bin/bash

# Virtual environment (create with `make setup`)
VENV     ?= .venv
PYTHON   := $(VENV)/bin/python
JUPYTER  := $(VENV)/bin/jupyter
MKDOCS   := $(VENV)/bin/mkdocs

# Notebooks live in notebooks/, converted Markdown lands in docs/Tech510/
INPUT_DIR  := notebooks
OUTPUT_DIR := docs/Tech510
NOTEBOOKS  := $(wildcard $(INPUT_DIR)/*.ipynb)

# Single-notebook conversion: make convert NOTEBOOK=notebooks/01_python_basics.ipynb
NOTEBOOK ?= notebooks/01_python_basics.ipynb

# Notebooks are executed during conversion so charts and tables appear in the docs.
NBCONVERT := $(JUPYTER) nbconvert --to markdown --execute \
             --ExecutePreprocessor.timeout=600 --ExecutePreprocessor.kernel_name=python3

.PHONY: setup datasets convert convert-all build serve deploy all clean

setup:
	uv venv --python 3.12 $(VENV) || python3 -m venv $(VENV)
	uv pip install -p $(VENV) -r requirements.txt || $(VENV)/bin/pip install -r requirements.txt

datasets:
	$(PYTHON) scripts/make_datasets.py

convert:
	@mkdir -p $(OUTPUT_DIR)
	$(NBCONVERT) $(NOTEBOOK) --output-dir=$(OUTPUT_DIR)

# Batch convert all notebooks
convert-all:
	@echo "Converting all notebooks in $(INPUT_DIR)/ to Markdown..."
	@mkdir -p $(OUTPUT_DIR)
	@for nb in $(NOTEBOOKS); do \
		echo "Converting $$nb..."; \
		$(NBCONVERT) $$nb --output-dir=$(OUTPUT_DIR) || exit 1; \
	done

build:
	$(MKDOCS) build

serve:
	$(MKDOCS) serve

deploy: convert-all
	$(MKDOCS) gh-deploy

all: convert-all build

clean:
	rm -rf site
