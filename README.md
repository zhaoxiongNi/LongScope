<h1 align="center">LongScope</h1>
<p align="center"><strong>Multimodal representation learning and temporal grounding for long videos</strong></p>
<p align="center">
  <a href="README.zh-CN.md">简体中文</a> &nbsp;·&nbsp; <a href="docs/USAGE.md#natural-video-gallery">Index videos</a> &nbsp;·&nbsp; <a href="docs/USAGE.md#serve-and-retrieve-a-clip">Search API</a> &nbsp;·&nbsp; <a href="docs/USAGE.md#train-the-7b-reranker">Training</a> &nbsp;·&nbsp; <a href="CONTRIBUTING.md">Contributing</a>
</p>

LongScope searches a video collection with a sentence. It returns the source video, start and end times, and a playable MP4 of the matching event.

## Search a video collection

Prepare a [video catalog](docs/USAGE.md#natural-video-gallery) and development queries, then run in Bash.

```bash
python -m pip install -e ".[media,http,models]"
gallery=(--catalog data/catalog.json --index gallery.npz --embedding models/Qwen3-VL-Embedding-2B)
python -m longscope build "${gallery[@]}"
python -m longscope score-dev "${gallery[@]}" --reranker models/reranker --queries data/dev.json --output scores.json
python -m longscope calibrate scores.json --budget 0.5 > policy.json
python -m longscope serve "${gallery[@]}" --reranker models/reranker --policy policy.json
```

Search and export a clip from a second terminal.

```bash
python examples/search.py "The cyclist stops to talk to someone." --mode cascade --output clip.mp4
```

## Temporal selection

After indexing, train the window selector on [labeled event boundaries](docs/USAGE.md#temporal-candidate-selection).

```bash
python -m longscope train-timing "${gallery[@]}" --queries data/train.json --output timing.pt
```

Add `--timing timing.pt` to both `score-dev` and `serve`, write scores to a new file, then recalibrate and load the new policy.

[Dual encoder](longscope/tower/train.py) · [Temporal selector](longscope/temporal.py) · [Reranker](longscope/train_reranker.py) · [Hybrid search](longscope/hybrid.py) · [Clip export](longscope/video.py) · [Apache-2.0](LICENSE)
