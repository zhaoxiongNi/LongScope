# LongScope usage

## Index videos

Use Linux, Python 3.12 and a BF16 CUDA environment. Install the GPU build of PyTorch first. Set up the embedding checkpoint with its official `scripts/qwen3_vl_embedding.py` and the [reranker checkpoint](../longscope/reranker.py) under `models/`.

```bash
python -m pip install -e ".[media,http,models,hybrid]"
```

Create `data/catalog.json`. Use paths relative to the catalog, durations in seconds and lowercase SHA-256 hashes of the video files. Include videos with enough frames to populate all 48 time bins.

```json
[{"id":"lake","path":"media/lake.mp4","duration":48.2,"sha256":"<sha256>"}]
```

```bash
python -m longscope build --catalog data/catalog.json --index gallery.npz \
  --embedding models/Qwen3-VL-Embedding-2B
```

## Train the reranker

Use a training catalog in the same format. Each interval is a video ID, start and end in seconds. Write a positive multiple of eight pairs to `train/pairs.json`. Include visually similar actions from the same video and semantic negatives from other sources.


```json
[
  {"split":"train","query":"A boat leaves the dock.",
   "positive":["lake",12,18],"negative":["lake",30,36]}
]
```


```bash
torchrun --standalone --nproc-per-node=2 -m longscope.train_reranker \
  --model models/reranker --catalog train/catalog.json \
  --pairs train/pairs.json --output adapter.pt
```

For positive and negative Yes-minus-No margins y and z, the objective is `softplus(z-y) + 0.25 * (softplus(-y) + softplus(z))`. Resume the same training run by reusing the output path and unchanged input files.

## Train the temporal selector and serve

Create `data/train.json` with timestamps in seconds. Use a separate source split for development.

```json
[{"split":"train","query":"A boat leaves the dock.","truth":["harbor",12,20]}]
```

Create `data/dev.json` with at least five source groups. The gallery must contain all referenced video IDs.


```json
[
  {"split":"dev","source":"lake-cluster","query":"A boat passes the bridge.",
   "truth":["lake",20,29]}
]
```


The selector narrows the top twenty windows to five. Use the same selector and reranker checkpoints for calibration and serving. For the tuned model, add `--adapter adapter.pt` to both `score-dev` and `serve`. To use the dense top five directly, omit `--timing` from both commands.

```bash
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

Query the service in a second shell. Use a new output path for each clip.

```bash
python examples/search.py "A boat leaves the dock." --mode cascade --output answer.mp4
```

The client sends `POST /v2/video_search` and retrieves the MP4 through `GET /v1/clip_stream`. Choose `coarse`, `serial`, `batch` or `cascade`. Cascade uses the calibrated score margin to route queries to batched reranking.

## Hybrid retrieval



Install the `media` and `hybrid` extras. Provide one transcript per window in catalog order, then in `longscope.ranking.GRID` order within each video. The following assumes a loaded `Gallery`, an encoded query vector and aligned transcript strings.

```python
from longscope.hybrid import HybridIndex

baseline = HybridIndex(gallery.matrix, transcripts, dim=2048)
rankings = baseline.search(query, query_vector, limit=20)
print(rankings["hnsw"], rankings["bm25"], rankings["rrf"])
```

The dense channel uses Faiss inner-product HNSW. The lexical channel uses BM25 with Chinese unigrams and bigrams. Reciprocal rank fusion sums `1 / (60 + rank)`. The HTTP route uses exact dense retrieval.

## Tied-encoder training


```bash
python -m pip install -e ".[models,tower]"
```


Each JSON group references a local NPZ containing `positive` and `failure` arrays of uint8 RGB frames shaped `[T,H,W,3]` with even, nonzero T. The reverse example uses the positive frames in reverse order. Conflict reuses failure pixels with contradictory text. Supply at least 32 reviewed groups and meaningful task, event and original-source identifiers.

```json
[
  {"split":"train","frames":"clips/action.npz","task":"save","event":"event-a",
   "source":"recording-a","query":"Save the document successfully",
   "positive":"Saved","reverse":"Return to editing",
   "failure":"Permission denied","conflict":"Saved"}
]
```

```sh
torchrun --standalone --nproc-per-node=2 -m longscope.tower.train \
  --model models/Qwen3-VL-Embedding-2B --groups screen/groups.json \
  --arm with_conflict --output screen-adapter
```

Run `without_conflict` in a separate output directory to mask the conflict logit. Joint 2048/512-dimensional InfoNCE uses differentiable cross-rank positive gathering and masks shared task, event or source IDs. Explicit negatives receive weight 2. GradCache replays microbatches with saved RNG state and checks embedding equality. Uneven tail ranks use count-weighted loss and zero-weight transport padding.
