# Changelog

All notable changes to this project will be documented in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-06-07

### Added
- Project scaffolding with `pyproject.toml`, tests, CI, and docs.
- Refactored source layout under `src/amr_perception/`.
- Typed modules: `tracking.py`, `evaluation.py`, `training.py`, `utils.py`, `cli.py`.
- Baseline tracking, evaluation, and fine-tuning scripts ported to new package API.
- GitHub Actions workflows for lint and test across Python 3.9–3.12.
- Docker multi-stage build with pinned CUDA 12.1 + cuDNN 8.
- `.gitignore`, `LICENSE`, `CONTRIBUTING.md`, `CHANGELOG.md`, `SECURITY.md`.
- Dependabot config for pip dependency updates.
