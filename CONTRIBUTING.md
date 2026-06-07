# Contributing to AMR Perception

Thank you for your interest in improving this project. These guidelines exist to keep the codebase approachable and reliable.

## Development Setup

```bash
git clone https://github.com/<your-username>/amr-perception.git
cd amr-perception

python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -e ".[dev]"
```

## Code Style

- **Formatter**: `black src/ tests/` (line length 100)
- **Linter**: `ruff check src/ tests/`
- **Type checker**: `mypy src/ tests/`
- **Tests**: `pytest tests/ -v`

Run all checks before opening a PR.

## Git Workflow

1. Create a feature branch from `main`:
   - `feat/<short-description>` for features
   - `fix/<short-description>` for bug fixes
   - `chore/<short-description>` for tooling/docs
2. Keep commits small and focused.
3. Push and open a Pull Request against `main`.

## Commit Messages

Follow [Conventional Commits](https://www.conventionalcommits.org/):

```
feat(tracking): add TrackState dataclass for cleaner state handling
fix(evaluation): handle empty prediction sets in MOT metrics
chore(ci): bump Codecov action to v4
```

Types: `feat`, `fix`, `chore`, `docs`, `test`, `refactor`, `perf`, `ci`.

## Pull Requests

- Fill the PR template.
- Link related issues.
- Ensure CI is green.
- Update docs when behavior changes.

## Questions

Open an issue for bugs or feature requests.
