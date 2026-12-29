<h1 align="center">LongScope</h1>
<p align="center"><strong>Multimodal representation learning and temporal grounding for long videos</strong></p>
<p align="center">
  <a href="https://github.com/zhaoxiongNi/LongScope/actions/workflows/test.yml"><img alt="CPU checks" src="https://github.com/zhaoxiongNi/LongScope/actions/workflows/test.yml/badge.svg?branch=main"></a>
  <a href="pyproject.toml"><img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&amp;logoColor=white"></a>
  <a href="LICENSE"><img alt="Apache 2.0" src="https://img.shields.io/badge/license-Apache%202.0-357769"></a>
</p>
<p align="center">
  <a href="README.zh-CN.md">简体中文</a> &nbsp;·&nbsp; <a href="docs/USAGE.md#natural-video-gallery">Index videos</a> &nbsp;·&nbsp; <a href="docs/USAGE.md#serve-and-retrieve-a-clip">Search API</a> &nbsp;·&nbsp; <a href="docs/USAGE.md#train-the-7b-reranker">Training</a> &nbsp;·&nbsp; <a href="CONTRIBUTING.md">Contributing</a>
</p>

LongScope searches a video collection with a sentence. It returns the source video, start and end times, and a playable MP4 of the matching event.

## Find a moment

A cyclist rides through an intersection and then stops to talk. A search for a bicycle could match either scene. To distinguish the actions, the reranker reads the query alongside a sequence of frames from each candidate.

[Build a local index and start the service](docs/USAGE.md), then run this example from the repository root.

```python
from pathlib import Path
from examples.search import search

result = search("The cyclist stops to talk to someone.", output=Path("clip.mp4"))
match = result["match"]
print(match["video_id"], match["start"], match["end"])
```

Omit `output` to inspect the timestamps alone. The client writes the clip to a new file and refuses to overwrite an existing one.

## Try the ranking policy on CPU

These commands use synthetic scores. All you need is Python 3.11+.

```bash
python -m longscope demo
python -m longscope calibrate examples/development.json
```

In the first example, two windows score almost equally and reranking promotes the runner-up. In the second, a clear lead lets the system skip the reranker. The calibration command shows how to select a fusion weight and a score-gap threshold using development queries.

## Search modes

| Mode | What to inspect |
| --- | --- |
| `coarse` | Which window does the dual encoder rank first? |
| `serial` | Which clip does the vision-language model prefer when scoring candidates individually? |
| `batch` | Does scoring the same windows in one batch preserve the ranking? |
| `cascade` | Which queries trigger reranking when the decision depends on the retrieval gap? |

## Training and implementation

- **[Video representations](longscope/tower/train.py)** · Train a dual encoder with Matryoshka embeddings, cross-device negatives and gradient caching. The [gallery example](longscope/gallery.py) uses a frozen base encoder and runs independently.
- **[Temporal ranking](longscope/train_reranker.py)** · Train on similar actions from the same video and hard negatives from other sources. Combine pairwise ranking with pointwise relevance.
- **[Score fusion](longscope/ranking.py)** · Adjust retrieval scores using the Yes–No logit margin. For spoken content, try [hybrid retrieval over transcripts](longscope/hybrid.py).
- **[Clip extraction](longscope/video.py)** · Sample frames by presentation time and trim the source video with FFmpeg. The [media test](tests/test_media.py) requests and decodes an MP4.

[Dependencies and tests](docs/USAGE.md#first-run-on-cpu) · [Apache-2.0](LICENSE) · Bring your own videos and model weights.
