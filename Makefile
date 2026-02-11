.PHONY: help install dev train play eval monitor clean test lint format

PYTHON := python3
PIP := pip3

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

install: ## Install lisaloop
	$(PIP) install -e . --break-system-packages

dev: ## Install with dev dependencies
	$(PIP) install -e ".[dev]" --break-system-packages

train: ## Start training loop
	$(PYTHON) -m lisaloop.cli train --device auto

play: ## Start online poker session
	$(PYTHON) -m lisaloop.cli play --tables 4 --stake NL50

eval: ## Run evaluation against baselines
	$(PYTHON) -m lisaloop.cli eval --hands 10000

monitor: ## Launch monitoring dashboard
	$(PYTHON) -m lisaloop.cli monitor

credits: ## Check API credit balance
	$(PYTHON) -m lisaloop.cli credits

status: ## Show agent status
	$(PYTHON) -m lisaloop.cli status

test: ## Run test suite
	pytest tests/ -v --tb=short

test-unit: ## Run unit tests only
	pytest tests/unit/ -v --tb=short

test-integration: ## Run integration tests
	pytest tests/integration/ -v --tb=short -m integration

bench: ## Run benchmarks
	pytest tests/ -v --benchmark-only

lint: ## Run linter
	ruff check lisaloop/ tests/
	mypy lisaloop/ --ignore-missing-imports

format: ## Auto-format code
	ruff format lisaloop/ tests/

clean: ## Clean build artifacts
	rm -rf build/ dist/ *.egg-info .pytest_cache .mypy_cache __pycache__
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true

checkpoint-list: ## List available checkpoints
	@ls -lht data/checkpoints/*.pt 2>/dev/null || echo "No checkpoints found."

export-model: ## Export model to TorchScript
	$(PYTHON) -m lisaloop.cli export --output data/exports/lisaloop_latest.pt --format torchscript
