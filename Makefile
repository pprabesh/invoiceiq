MODEL ?= haiku

.PHONY: setup data extract pipeline test lint

setup:          ## install Python dependencies into .venv
	uv sync

data:           ## regenerate the synthetic invoices, labels and manifest
	uv run python data/generate.py

extract:        ## extract the dev invoices into outputs/ (needs ANTHROPIC_API_KEY; MODEL=haiku|sonnet|opus)
	uv run python -m invoiceiq.extract --split dev --model $(MODEL) --out outputs/$(MODEL)

pipeline:       ## extract (or reuse outputs/), validate and store in invoiceiq.db; prints the review queue
	uv run python -m invoiceiq.pipeline --split dev --model $(MODEL)

test:           ## run unit tests
	uv run pytest -q

lint:           ## check code style
	uv run ruff check .
