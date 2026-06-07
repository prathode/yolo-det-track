# AMR Perception

[![Python](https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11%20%7C%203.12-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Build](https://img.shields.io/badge/build-CI-success)](https://github.com/parikshit/amr-perception/actions)

Real-time multi-object detection and tracking for Autonomous Mobile Robots (AMR) using [YOLO26](https://docs.ultralytics.com/models/yolo26/) and [ByteTrack](https://github.com/ifzhang/ByteTrack). Designed for traffic analysis, warehouse automation, and safety-critical perception stacks.

## Features

- **State-of-the-art detection**: YOLO26s baseline with optional fine-tuning on custom datasets
- **Multi-object tracking**: Native ByteTrack integration via Ultralytics for real-time MOT
- **Experiment tracking**: MLflow logging for metrics, params, and model artifacts
- **Evaluation suite**: MOT Challenge metrics (MOTA, IDF1, Precision, Recall) via `py-motmetrics`
- **GPU-optimized**: CUDA-ready with TensorRT export support for edge deployment (Jetson)
- **CLI-first**: Installable commands (`amr-track`, `amr-eval`, `amr-train`) via `pyproject.toml`
- **Docker ready**: Multi-stage GPU builds with pinned CUDA/cuDNN versions
- **Typed & tested**: Type hints, docstrings, pytest suite, and CI/CD with linting

## Installation

### From source (recommended)

```bash
git clone https://github.com/parikshit/amr-perception.git
cd amr-perception
pip install -e ".[dev]"
```

### With GPU support

```bash
pip install -e ".[dev,gpu]"
```

### Docker (GPU)

```bash
docker compose -f docker/docker-compose.yml up --build
```

## Quick Start

### 1. Run baseline tracking

```bash
amr-track videos/busy_street.mp4 --save-video --output-dir results/baseline
```

Outputs an annotated video and logs FPS, detection counts, and track IDs to MLflow.

### 2. Evaluate performance

```bash
amr-eval videos/busy_street.mp4 --frames 500
```

Prints MOTA, IDF1, Precision, and Recall. Provide ground truth to compute full MOT metrics.

### 3. Fine-tune on custom data

```bash
amr-train datasets/my_dataset/data.yaml --epochs 30 --batch 16 --imgsz 640
```

The best checkpoint is saved to `models/checkpoints/` and logged as an MLflow artifact.

## Project Structure

```
amr-perception/
├── src/amr_perception/
│   ├── __init__.py       # Package public API
│   ├── cli.py            # amr-track / amr-eval / amr-train entry points
│   ├── tracking.py       # TrackingPipeline + baseline wrapper
│   ├── evaluation.py     # MOT metrics via py-motmetrics
│   ├── training.py       # Fine-tuning + TensorRT export
│   └── utils.py          # Logging, video I/O, FrameReader
├── configs/
│   └── bytetrack.yaml    # ByteTrack tracker parameters
├── docker/
│   ├── Dockerfile        # Multi-stage GPU build
│   └── docker-compose.yml
├── tests/
│   └── test_package.py   # Unit tests
├── videos/               # Test assets (ignored by git)
├── results/              # Inference outputs (ignored by git)
├── models/               # Checkpoints & exports (ignored by git)
├── mlruns/               # MLflow artifacts (ignored by git)
├── pyproject.toml        # Build system, deps, tool configs
├── requirements.txt      # Pinned runtime dependencies
├── LICENSE
├── CONTRIBUTING.md
├── CHANGELOG.md
└── SECURITY.md
```

## Configuration

Edit `configs/bytetrack.yaml` to tune tracker behavior:

```yaml
tracker_type: bytetrack
track_high_thresh: 0.6
track_low_thresh: 0.1
new_track_thresh: 0.7
track_buffer: 30
match_thresh: 0.8
fuse_score: True
```

## Benchmark

| Model | Params | COCO mAP50 | GPU FPS | VRAM | Role |
|-------|--------|-----------|---------|------|------|
| YOLO26n | 3.2M | 37.3% | 80.4 | ~2GB | Edge / ultra-light |
| **YOLO26s** | **11.2M** | **44.9%** | **28.6** | **~5GB** | **Baseline** |
| YOLO26m | 25.9M | 50.2% | 17.0 | ~8GB | Offline batch |

> Baseline measured on a single GPU (RTX-class) at 640×640. Results vary by hardware and video resolution.

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, testing, and commit conventions.

```bash
# Install with dev deps
pip install -e ".[dev]"

# Lint
ruff check src/ tests/
black --check src/ tests/

# Type check
mypy src/ tests/

# Run tests
pytest tests/ -v
```

## Documentation

- `CHANGELOG.md` — Version history
- `SECURITY.md` — Vulnerability reporting

## License

MIT — see [LICENSE](LICENSE).
