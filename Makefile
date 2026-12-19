MODEL ?= haiku

.PHONY: setup data extract test lint

setup:          ## install Python dependencies into .venv
	uv sync

data:           ## regenerate the synthetic invoices, labels and manifest
	uv run python data/generate.py

extract:        ## extract the dev invoices into outputs/ (needs ANTHROPIC_API_KEY; MODEL=haiku|sonnet|opus)
	uv run python -m invoiceiq.extract --split dev --model $(MODEL) --out outputs/$(MODEL)

test:           ## run unit tests
	uv run pytest -q

lint:           ## check code style
	uv run ruff check .
