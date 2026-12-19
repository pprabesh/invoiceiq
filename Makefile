.PHONY: setup data extract test lint

setup:          ## install Python dependencies into .venv
	uv sync

data:           ## regenerate the synthetic invoices, labels and manifest
	uv run python data/generate.py

extract:        ## extract the dev invoices with Claude into outputs/ (needs ANTHROPIC_API_KEY)
	uv run python -m invoiceiq.extract --split dev

test:           ## run unit tests
	uv run pytest -q

lint:           ## check code style
	uv run ruff check .
