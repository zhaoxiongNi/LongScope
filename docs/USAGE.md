# Running LongScope

## GPU setup

Use a Linux CUDA environment with native BF16 support. The model recipe targets Python 3.12, PyTorch 2.9, Transformers 4.57.6 and FlashAttention 2.8.3. Install a matching CUDA build of PyTorch and torchvision first, then install compatible FlashAttention binaries or build locally. The tower trainer also needs DeepSpeed.

```sh
python -m pip install -e ".[media,http,models]"
python -m pip install -e ".[tower]"
```

Supply trusted local model snapshots. The embedding loader executes the official `scripts/qwen3_vl_embedding.py` shipped with **Qwen3-VL-Embedding-2B**. Both model directories must contain safetensors weights and tokenizer/configuration files. For reranking, place the exact checkpoint specified in the [reranker loader](../longscope/reranker.py) under `models/reranker`. The following paths are examples. Bring your own videos, labels, trained adapters and model files. Keep source clusters and near-duplicates disjoint across training, development and evaluation.

## Natural video gallery

Create a JSON array in `data/catalog.json`. The path is relative to its directory. Supply the actual video duration in seconds and the hex SHA-256 of the media bytes. The loader validates paths and hashes. Treat indexed files as immutable while serving.

```json
[
  {"id":"lake","path":"media/lake.mp4","duration":48.2,"sha256":"<64 hex characters>"}
]
```

```sh
python -m longscope build --catalog data/catalog.json --index gallery.npz \
  --embedding models/Qwen3-VL-Embedding-2B
```

Use a fresh output path. Each video needs 48 occupied temporal bins. Pairs of RGB frames yield 24 normalized 2048-dimensional unit embeddings. Six scales produce 58 windows per video. Exact inner products select five windows across the entire catalog. The natural-video index uses the frozen 2B model. Its query template and weights are independent of the screen-recording trainer below.

The portable decoder uses PyAV timestamps and the nearest frame to each occupied bin center. It decodes original media on demand. The historical experiments used precomputed frame packs and a different decode path. Frame identity, latency and numerical agreement with historical runs are unverified.

## Train the 7B reranker

Use a separate training catalog with the same schema. Each pair references two clips by `[video_id, start_seconds, end_seconds]`. The manifest must contain a positive multiple of eight rows.

```json
[
  {"split":"train","query":"A boat leaves the dock.",
   "positive":["lake",12,18],"negative":["lake",30,36]}
]
```

Prepare reviewed pairs before training. The historical mix used equal counts of same-video temporal negatives and cross-source negatives from the top 20. Positive temporal intersection over union (tIoU) was at least 0.5 and same-video negative tIoU was below 0.25. Source review, duplicate checks and negative mining remain dataset preparation tasks. The trainer checks split membership, interval bounds and identical clips.

```sh
torchrun --standalone --nproc-per-node=2 -m longscope.train_reranker \
  --model models/reranker --catalog train/catalog.json \
  --pairs train/pairs.json --output adapter.pt
```

For each window the model uses up to 16 frames at 280 by 168 pixels. Only an incomplete final two-frame patch receives padding. With Yes-minus-No logit margins `y` and `z` for the positive and negative, respectively, the loss is

```text
softplus(z - y) + 0.25 * (softplus(-y) + softplus(z))
```

Each rank accumulates four pairs before an explicit gradient average. Two epochs over 4,000 pairs give 1,000 updates. Only the language attention projections receive rank-16 LoRA weights. The trainer atomically replaces the checkpoint on the first step, every 12 steps and at completion. Reuse the output path to resume with identical model, pair and catalog hashes. Use a new path after code or recipe changes. The server requires a completed checkpoint from this trainer.

## Score development queries and calibrate

A development JSON array contains one event per query. Group related and duplicate videos under the same `source` value. At least five source groups are required.

```json
[
  {"split":"dev","source":"lake-cluster","query":"A boat passes the bridge.",
   "truth":["lake",20,29]}
]
```

```sh
python -m longscope score-dev --catalog data/catalog.json --index gallery.npz \
  --embedding models/Qwen3-VL-Embedding-2B --reranker models/reranker \
  --adapter adapter.pt --queries data/dev.json --output scores.json
python -m longscope calibrate scores.json --budget 0.5 > policy.json
```

The scorer runs each candidate separately. It records the source cluster, five coarse scores in descending order, five margins and five booleans indicating the same video with tIoU ≥ 0.5. No missing-reference rows are silently discarded. To measure zero-shot behavior, omit `--adapter` and use separate output files throughout.

The calibrator partitions sources into five folds. Each held-out fold uses a fusion weight selected by hits on the other four folds and a threshold fitted on their top-two coarse gaps. The budget specifies a quantile, so ties and fold sizes can change the realized call count. The output separates out-of-fold counts from the pooled deployment policy. Bind the policy to the same model, adapter and catalog operationally. Recalibrate after changes. Development numbers do not constitute independent evaluation.

## Serve and retrieve a clip

```sh
python -m longscope serve --catalog data/catalog.json --index gallery.npz \
  --embedding models/Qwen3-VL-Embedding-2B --reranker models/reranker \
  --adapter adapter.pt --policy policy.json --port 8052
```

In a second terminal, from the repository root:

```sh
python examples/search.py "A boat leaves the dock." --mode cascade --output answer.mp4
```

The client calls `POST /v2/video_search`, reads the selected timestamps and streams a clip from `GET /v1/clip_stream`. Omit `--output` to return only metadata. Existing files are never overwritten.

| Mode | Scoring policy |
| --- | --- |
| `coarse` | First retrieved window, zero reranker calls |
| `serial` | Five forward passes |
| `batch` | One forward pass over five windows |
| `cascade` | Batch only when the top-two gap is at most the threshold |

All modes share a process and load both backbones at startup. Search is serialized. Clip delivery limits concurrent FFmpeg processes to four and cleans them up on disconnect. Unknown IDs return 404 and invalid bounds return 422. Inference failures return 503. Errors after streaming starts can interrupt playback. The service binds to loopback and has no authentication, admission control for queued requests or learned open-set rejection.

The response includes zero-based rank, candidates, margins, call count, clip URL and timings in seconds. The CUDA interval covers the scoring call. To measure user-visible latency include both HTTP requests and fully consume the clip. Measure cold start separately.

## Optional retrieval comparison

Install the `media` and `hybrid` extras. Provide one transcript per window in catalog order, then in `longscope.ranking.GRID` order within each video. The following assumes a loaded `Gallery`, an encoded query vector and aligned transcript strings.

```python
from longscope.hybrid import HybridIndex

baseline = HybridIndex(gallery.matrix, transcripts, dim=2048)
rankings = baseline.search(query, query_vector, limit=20)
print(rankings["hnsw"], rankings["bm25"], rankings["rrf"])
```

The dense channel uses Faiss inner-product HNSW. The lexical channel uses BM25 with Chinese unigrams and bigrams. Reciprocal rank fusion sums `1 / (60 + rank)`. These are standalone comparison paths. The HTTP server uses exact dense search.

## Separate tied-encoder training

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

This distribution uses a per-rank 3 GiB host LRU for frozen visual features. It preserves the visual grids and DeepStack outputs. The private persistent feature inventory and job scheduler are excluded. The trainer exports PEFT adapters after each epoch and requires a fresh output directory. It does not resume optimizer state for this separate tower run.

## Temporal candidate selection

The [selector](../longscope/temporal.py) ranks 20 windows by temporal quality and sends five to the reranker. Build a dense index with the frozen embedding model. Supply training intervals in seconds in `data/train.json`. Split source videos across training, calibration and evaluation.

```json
[{"split":"train","query":"A boat leaves the dock.","truth":["harbor",12.0,20.5]}]
```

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

For a fine-tuned reranker, pass the same `--adapter` to `score-dev` and `serve`. Recalibrate the policy after switching checkpoints. Omit `--timing` for direct top-five retrieval.
