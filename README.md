# LongScope

Multimodal representation learning, hybrid retrieval, and temporal grounding engine for long videos.

English · [简体中文](README.zh-CN.md) · [Usage guide](docs/USAGE.md)

## Core Features

- **Video embeddings** pair multi-resolution contrastive learning with gradient caching across devices.
- **Hybrid retrieval** combines visual vectors and transcript matches with reciprocal rank fusion.
- **Temporal grounding** ranks multi-scale windows using frame changes and query relevance.
- **Cross-modal reranking** learns pairwise order and clip relevance from positive and negative segments.
- **Clip delivery** routes uncertain queries to batched reranking and streams the selected interval as an MP4.

## Repository Structure

```text
LongScope/
├── longscope/
│   ├── tower/                       # Contrastive training
│   ├── gallery.py, hybrid.py        # Indexing and retrieval
│   ├── temporal.py, ranking.py      # Window selection and calibration
│   ├── reranker.py, train_reranker.py
│   └── service.py, clip_response.py # HTTP search and video clips
├── examples/search.py
└── docs/USAGE.md
```

## Installation & Quick Start

```bash
python -m pip install -e .
python -m longscope calibrate examples/development.json --budget 0.5
```

Install the model dependencies and prepare [checkpoints and query files](docs/USAGE.md). Create `data/catalog.json` with relative paths, durations in seconds and video digests.

```json
[{"id":"lake","path":"media/lake.mp4","duration":48.2,"sha256":"<sha256>"}]
```

```bash
python -m pip install -e ".[media,http,models,hybrid]"
python -m longscope build --catalog data/catalog.json --index gallery.npz \
  --embedding models/Qwen3-VL-Embedding-2B
python -m longscope train-timing --catalog data/catalog.json --index gallery.npz \
  --embedding models/Qwen3-VL-Embedding-2B --queries data/train.json --output timing.pt
python -m longscope score-dev --catalog data/catalog.json --index gallery.npz \
  --embedding models/Qwen3-VL-Embedding-2B --reranker models/reranker \
  --timing timing.pt --queries data/dev.json --output scores.timing.local.json
python -m longscope calibrate scores.timing.local.json --budget 0.5 > policy.json
python -m longscope serve --catalog data/catalog.json --index gallery.npz \
  --embedding models/Qwen3-VL-Embedding-2B --reranker models/reranker \
  --timing timing.pt --policy policy.json
```

Retrieve an MP4 in a second terminal.

```bash
python examples/search.py "A boat leaves the dock." --mode cascade --output answer.mp4
```

[Usage guide](docs/USAGE.md) · Train the retrieval tower and reranker, configure hybrid search and calibrate the service.
