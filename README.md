# $project_name

Initialized with `pyinit`.

Created:
- `.venv`
- `src/$package_name`
- `tests`

Install the package in editable mode:

```bash
pip install -e .
```

Install the dev dependencies:

```bash
pip install -e ".[dev]"
```

Run tests:

```bash
pytest
```

Run linting:

```bash
ruff check .
```

Run formatting:

```bash
ruff format .
```
