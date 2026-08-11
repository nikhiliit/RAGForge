# Contributing

Contributions that improve reproducibility, retrieval quality, evaluation, or
operational safety are welcome.

## Development setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r dependencies/requirements.txt
python -m pip install -r dependencies/dev.txt
```

Before submitting a change, run:

```bash
ruff check .
ruff format --check .
pyright
pytest
python -m build
```

Tests should use fakes for model and storage dependencies where practical.
Mark tests that require external services with `@pytest.mark.integration`, and
never commit credentials, downloaded corpora, vector indexes, or result files.

For benchmark changes, document whether the change affects corpus identity,
prompt provenance, configuration fingerprints, or metric comparability.
