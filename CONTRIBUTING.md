# Contributing to SPEC-NET

Thank you for your interest in contributing to SPEC-NET!

## Development Setup

```bash
git clone https://github.com/Halil3509/spec-net.git
cd spec-net
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Verification Checklist

Before opening a pull request, please ensure all checks pass locally:

```bash
ruff check specnet tests
mypy specnet
pytest -v
specnet bench --seed 20261214 --trials 1000 --out /tmp/specnet_verify
```

## Guidelines

- Keep changes focused and well-typed (Python 3.11+ type annotations).
- Add or update unit/integration tests in `tests/` for new behavior or bug fixes.
- Never commit API keys, tokens, `.env` files, or local cache directories.
- Preserve deterministic reproducibility (`SEED=20261214`) when modifying benchmark code.
