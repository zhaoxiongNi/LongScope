# LongScope

**Multimodal representation learning and temporal grounding for long videos**

[简体中文](README.zh-CN.md) · [Build a gallery](docs/USAGE.md#natural-video-gallery) · [Train the reranker](docs/USAGE.md#train-the-7b-reranker) · [Run the service](docs/USAGE.md#serve-and-retrieve-a-clip)

> **“The cyclist stops to talk to someone.”**<br>
> A bicycle might be visible for the entire video. The useful clip starts when the rider stops.

LongScope searches a video collection with a sentence and returns the source, start and end times, and a playable MP4. A dual encoder finds plausible windows. When the top matches are close, a vision-language model compares the query with frames from each candidate.

```mermaid
flowchart LR
    V[Source videos] --> I[Multi-scale windows]
    I --> R[Vector search]
    Q[Text query] --> R
    R --> D{Close match?}
    D -->|Small score gap| X[Joint reranking]
    D -->|Clear lead| T[Time interval]
    X --> T
    T --> C[MP4 clip]
```

## Try the routing policy

From the repository root, run the CPU example with Python 3.11+. The example uses synthetic scores and needs no model weights.

```bash
python -m longscope demo
python -m longscope calibrate examples/development.json
```

Inspect which queries trigger reranking and when the winner changes. To search real footage, follow the [setup guide](docs/USAGE.md) to index local videos, calibrate the policy and start the server. Then run the client in another terminal.

```bash
python examples/search.py "The cyclist stops to talk to someone." --mode cascade --output clip.mp4
```

Omit `--output` to inspect the match without downloading a clip. Use `coarse` to examine retrieval alone, or compare `serial` and `batch` on the same candidate set.

## How the model separates similar moments

| Decision | Method | Code |
| --- | --- | --- |
| Which windows could match? | Pool temporal features at several scales and compare normalized text and video embeddings. | [Gallery](longscope/gallery.py) · [Optional transcript fusion](longscope/hybrid.py) |
| Which action fits the query? | Train a LoRA cross-encoder with both pairwise ordering and pointwise relevance. Include plausible moments from the same video as hard negatives. | [Training](longscope/train_reranker.py) · [Scoring](longscope/reranker.py) |
| When is another model call useful? | Calibrate the score gap on development queries. Fuse retrieval scores with the model’s Yes–No logit margin. | [Ranking policy](longscope/ranking.py) |
| What does the user see? | Sample frames by presentation time, then cut the selected interval from the source with FFmpeg. | [Video I/O](longscope/video.py) · [Local service](longscope/service.py) |

The [dual-encoder training recipe](longscope/tower/train.py) supports Matryoshka embeddings, cross-device negatives and gradient caching. The search example uses the base embedding model. You can run it independently of tower training.

## Development

```bash
python -m unittest discover -s tests -v
```

[Optional dependencies and tests](docs/USAGE.md#first-run-on-cpu) · [Contributing](CONTRIBUTING.md) · [Apache-2.0](LICENSE)

Use your own videos and checkpoints. Third-party models and media retain their respective licenses.
