# LongScope

**Multimodal representation learning and temporal grounding for long videos**

[简体中文](README.zh-CN.md) · [Training & inference](docs/USAGE.md) · [Benchmarks](docs/RESULTS.md) · [Contributing](CONTRIBUTING.md) · [Apache-2.0](LICENSE)

LongScope aligns text queries with video segments to locate events in long videos. It ranks time windows with a dual encoder, reranks ambiguous matches with a vision-language model, and returns the source video, timestamps and a playable MP4.

| Component | Default model | What it does |
| --- | --- | --- |
| [Retrieval](longscope/gallery.py) | [Qwen3-VL-Embedding-2B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B) | Pool 24 temporal units into 58 windows at six scales per video. |
| [Reranking](longscope/reranker.py) | Qwen-VL (7B) | Score the top five windows with up to 16 frames per candidate. |
| [Serving](longscope/service.py) | FastAPI + FFmpeg | Batch candidates or skip reranking when the top match has a large lead. |

## Quick start

From the repository root, install the core package with Python 3.11+ and calibrate a reranking policy on the included [example scores](examples/development.json). This command runs on CPU without model weights.

```bash
python -m pip install -e .
longscope calibrate examples/development.json --budget 0.5
```

The example returns a fusion weight of **0.025** and a score-gap threshold of **0.06**. Four of six queries trigger reranking in the held-out folds. The budget selects a quantile, so the realized call rate can vary. The six rows are synthetic inputs for checking the interface.

### Search your videos

Follow the [GPU setup and catalog guide](docs/USAGE.md) to build an index, calibrate on your development sources and start the local server. Then request a matching clip from a second terminal.

```bash
python examples/search.py "A boat leaves the dock." --mode cascade --output clip.mp4
```

Omit `--output` to inspect the selected window and timing without downloading video. Switch between `coarse`, `serial`, `batch` and `cascade` to compare compute policies on the same query.

## Training

- **[Cross-encoder](longscope/train_reranker.py)** · LoRA fine-tuning on temporal and cross-video negatives combines a pairwise ranking objective with a pointwise relevance loss.
- **[Dual encoder](longscope/tower/train.py)** · A separate training recipe combines 2,048/512-dimensional Matryoshka objectives, differentiable cross-rank negatives and gradient caching.
- **[Alternative retrieval](longscope/hybrid.py)** · Compare dense HNSW search, BM25 over transcripts and reciprocal rank fusion. The main natural-video evaluation uses exact inner products with the base retriever.

## Results

| Internal evaluation | Baseline | Comparison |
| --- | ---: | ---: |
| Recall@1 at temporal IoU ≥ 0.5 · 367 queries | 25.61% · retrieval | **32.15%** · retrieval + reranking |
| Median HTTP latency · one concurrent client | 3.45 s · serial | **2.61 s** · batch + cascade |

The first row measures the complete second stage. The service comparison used 325 development queries on one RTX 3090. Batching and routing improved throughput by 35.4% and lost five top-1 hits. See [protocols, controls and limitations](docs/RESULTS.md).

```bash
python results/verify.py
python -m unittest discover -s tests -v
```

The first command checks [recorded aggregates](results/summary.json). Full runs require your own videos, labels and checkpoints. The current reader samples video timestamps directly, whereas the benchmark used cached frames. Optional tests skip when their dependencies are absent.

## License

The code and documentation are licensed under the [Apache License 2.0](LICENSE). Third-party dependencies, model weights and datasets remain subject to their respective licenses.
