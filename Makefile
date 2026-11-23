.PHONY: install install-all up down demo ingest serve test test-integration lint fmt eval

DEV_EXTRAS = --extra dev --extra postgres --extra opensearch --extra qdrant --extra redis \
	--extra kafka --extra s3 --extra parsing --extra microsoft --extra google --extra sql \
	--extra observability

install:
	uv sync $(DEV_EXTRAS)

install-all:
	uv sync --all-extras

up:
	docker compose up -d

down:
	docker compose down

demo:
	uv run ragkit --config config/ragkit.demo.yaml ingest
	uv run ragkit --config config/ragkit.demo.yaml serve

ingest:
	uv run ragkit ingest

serve:
	uv run ragkit serve

test:
	uv run pytest -q

test-integration:
	RAGKIT_INTEGRATION=1 uv run pytest -q -m integration

lint:
	uv run ruff check src tests

fmt:
	uv run ruff format src tests && uv run ruff check --fix src tests

eval:
	uv run ragkit eval
