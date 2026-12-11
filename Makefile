.PHONY: install test lint typecheck check lessons demo evals clean

install:          ## create venv-agnostic editable install with dev tools
	pip install -e ".[dev]"

test:             ## unit tests + offline smoke test of every lesson
	pytest -q

lint:
	ruff check agentkit capstone lessons tests

typecheck:
	mypy agentkit

check: lint typecheck test   ## run before every commit

lessons:          ## run all lessons offline, in order
	@for f in lessons/*/*.py; do echo "\n##### $$f"; python $$f --offline || exit 1; done

demo:             ## capstone scripted demo (no API key needed)
	python -m capstone.support_agent.app --demo

evals:            ## capstone evals against the real model (needs ANTHROPIC_API_KEY)
	python -m capstone.support_agent.evals

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache build *.egg-info
	find . -name __pycache__ -type d -exec rm -rf {} +
