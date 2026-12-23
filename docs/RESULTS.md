# LongScope measurements

**Internal holdout.** Adding the 7B reranker and score fusion recovered 44 queries and lost 20. The net gain was **24/367 (+6.54 percentage points)**. The holdout lacked a zero-shot reranker control, so this gain belongs to the full pipeline.

## Retrieval and localization

A top-1 hit requires the correct video and temporal intersection over union of at least 0.5. The retriever used Qwen3-VL-Embedding-2B. Both fusion arms combined its score with Qwen-VL (7B) scores on five candidates, with a 16-frame budget per clip.

| Split | Retriever | Zero-shot fusion | LoRA fusion |
|---|---:|---:|---:|
| Development, 60 sources | 88/325 | 103/325 | 106/325 |
| Internal holdout, 64 sources | 94/367 (25.61%) | Unmeasured | 118/367 (32.15%) |

Development used five folds grouped by query source and a shared gallery. The one-time holdout used a different gallery. Compare methods within a row. The paired source bootstrap gave a 95% interval of +2.18 to +10.90 points for the holdout gain. On development, the interval for the three-hit gain over zero-shot fusion included zero.

Two development changes failed to improve top-1. Raising the share of same-video negatives from 50% to 80% at 4,000 training pairs and 1,000 updates yielded 101/325. An alternative window selection rule increased top-five coverage from 158 to 182 queries while hits fell from 106 to 104.

## Within-video ranking and frame-order controls

Of 325 development queries, 167 lacked a valid top-five candidate. Of the remaining 158, only 153 had a valid window and a below-threshold window from the same video. This post hoc subset spans 58 sources and 694 window pairs. The diagnostic fixes the video and excludes score fusion.

| Scorer and frame order | Mean pairwise accuracy | Correct first window |
|---|---:|---:|
| Zero-shot, chronological | 65.96% | 76/153 |
| LoRA, chronological | 77.26% | 103/153 |
| LoRA, reversed | 71.90% | 90/153 |
| LoRA, repeated middle frame | 59.72% | 70/153 |

Average wins per query, giving ties half credit, then weight all 153 queries equally. The chronological LoRA gain was **11.30 points** over zero-shot (95% interval +4.99 to +17.79, 20,000 paired source bootstrap draws). Reversing frames changes positions and repeating one frame removes content. These controls leave the role of temporal reasoning unresolved.

## Local HTTP benchmark

One RTX 3090, concurrency one, interleaved requests on the same development queries. Timing ran from query submission through clip receipt, excluding startup, warm-up and subsequent decoding checks. Each arm delivered 325 decodable clips with zero errors or abstentions. Rates use requests divided by total timed seconds per arm.

| Path | Hits /325 | Queries sent to 7B | 7B forwards | Requests/s | P50 / P95 (s) |
|---|---:|---:|---:|---:|---:|
| Serial candidates | 106 | 325 | 1,625 | 0.2559 | 3.454 / 7.018 |
| Batched candidates | 106 | 325 | 325 | 0.2673 | 3.292 / 7.129 |
| Batch + cascade | 101 | 165 | 165 | 0.3465 | 2.612 / 6.641 |

The cascade reranked small top-two retrieval margins using the median from the other four source folds. It avoided 800/1,625 candidate scores. Throughput rose **35.4% over serial** and **29.6% over batching**, at a cost of five hits. Batching alone increased P95. Serial and batched top choices matched the offline selection on 325 and 312 queries respectively.

In offline replay, random routing within each fold at equal cost averaged 97.50 hits across 10,000 draws. The cascade's 101 hits fell inside the 95% simulation interval of 90–105.

## Check the numbers

Run `python results/verify.py` from the repository root using only Python's standard library. It checks the [frozen aggregates](../results/summary.json), reconciles counts and computes rates and differences. The snapshot records historical measurements from the December 22, 2026 review. Query-weighted means, bootstrap intervals, random replay and HTTP timings are reported summaries. The script uses rounded rates for relative changes. Rebuilding those measurements would require the original predictions and request logs. This release did not rerun inference or training.
