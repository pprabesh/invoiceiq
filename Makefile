MODEL ?= haiku
SPLIT ?= dev

.PHONY: setup data extract pipeline eval qa-eval app test lint

setup:          ## install Python dependencies into .venv
	uv sync

data:           ## regenerate the synthetic invoices, labels and manifest
	uv run python data/generate.py

extract:        ## extract a split into outputs/ (MODEL=haiku|sonnet|opus, SPLIT=dev|test|hard)
	uv run python -m invoiceiq.extract --split $(SPLIT) --model $(MODEL) --out outputs/$(MODEL)

pipeline:       ## extract (or reuse outputs/), validate and store in invoiceiq.db; prints the review queue
	uv run python -m invoiceiq.pipeline --split $(SPLIT) --model $(MODEL)

eval:           ## extract any missing invoices, then score against the labels (MODEL=, SPLIT=dev|test|hard|all)
	uv run python eval/run_eval.py --model $(MODEL) --split $(SPLIT) --extract

qa-eval:        ## ask Claude questions with known answers about the invoices in invoiceiq.db
	uv run python eval/qa_eval.py --model $(MODEL)

app:            ## open the review screen in your browser (after make pipeline)
	uv run streamlit run app/review.py

test:           ## run unit tests
	uv run pytest -q

lint:           ## check code style
	uv run ruff check .
