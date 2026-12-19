.PHONY: setup data test lint

setup:          ## install Python dependencies into .venv
	uv sync

data:           ## regenerate the synthetic invoices, labels and manifest
	uv run python data/generate.py

test:           ## run unit tests
	uv run pytest -q

lint:           ## check code style
	uv run ruff check .
