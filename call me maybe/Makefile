MYPY_FLAGS = --warn-return-any --warn-unused-ignores --ignore-missing-imports \
             --disallow-untyped-defs --check-untyped-defs

.PHONY: install run debug clean lint lint-strict test

## install: create .venv and install every dependency
install:
	uv sync

## run: read data/input/ and write data/output/function_calls.json
run:
	uv run python -m src

## debug: same run, under the Python debugger (pdb)
debug:
	uv run python -m pdb -m src

## clean: remove caches and generated output
clean:
	rm -rf data/output .mypy_cache .pytest_cache
	find . -path ./.venv -prune -o -name '__pycache__' -type d -exec rm -rf {} +

## lint: flake8 + mypy with the flags required by the subject
lint:
	uv run flake8 .
	uv run mypy . $(MYPY_FLAGS)

## lint-strict: flake8 + mypy --strict
lint-strict:
	uv run flake8 .
	uv run mypy . --strict

## test: unit tests (they do not need the model)
test:
	uv run pytest -q tests
