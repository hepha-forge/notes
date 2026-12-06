I wanted to know which frozen vision encoder "sees" handwritten amounts best, so I ran a linear-ish probe benchmark on three towers. Two results surprised me more than the ranking itself.

**Setup.** 7,500 synthetic amounts like `665,89` / `7.73`, built from real NIST handwritten digits (3,579 writers). Splits are writer-disjoint (checked on every run): 6,000 train (600 held out for layer selection), 1,000 test (716 unseen writers), 500 "hard" test (358 other writers, digits smaller, blurrier, slanted, with strike-throughs and stray strokes — none of these degradations appear in training). Same pixels for every tower: bicubic resize to 112 or 224 px height. Each tower is frozen; I cache its output at 1/4, 1/2, 3/4 depth and the last block, pool each patch column into 2 bands (top/bottom half), then train the same small reader on top: projection to 256, GRU 2×128, CTC, 3,000 steps × 32, AdamW 1e-3, 3 seeds. Layer chosen on validation only.

Towers: PixtralViT-Large-4 (Mistral Large 4's vision tower, 1.64 B params), Qwen3.5's vision tower (0.42 B, MLX), SigLIP2 so400m patch14-384 (0.41 B, tiled at 378 px). Floor: same probe on raw pixels downsized to 32 px, no encoder.

**Exact-match accuracy, best layer (mean ± sd over 3 seeds):**

| Tower | Height | Best layer | Test | Hard test |
|---|---|---|---|---|
| Mistral Large 4 | 112 | 23/30 | 96.5 ± 0.1 | 35.2 ± 1.4 |
| Mistral Large 4 | 224 | 23/30 | 96.0 ± 0.1 | 32.2 ± 1.6 |
| Qwen3.5 | 112 | 20/27 | 96.8 ± 0.3 | 56.3 ± 2.2 |
| Qwen3.5 | 224 | 20/27 | 97.1 ± 0.2 | 58.4 ± 8.9 |
| SigLIP2 | 112 | 14/27 | 94.6 ± 0.9 | 40.9 ± 1.9 |
| SigLIP2 | 224 | 14/27 | 96.7 ± 0.2 | 33.1 ± 4.1 |
| raw pixels (floor) | 32 | — | 59.7 ± 1.4 | 0.4 ± 0.2 |

Sampling margin at 95 %: about ±2 points on test, ±6 on hard test. So on clean handwriting the three are tied; on degraded handwriting the smallest tower (Qwen3.5) leads by 15–26 points.

**Finding 1 — the last layer is not where the digits are.** For all three towers the best layer is an intermediate one (3/4 depth for Mistral and Qwen, 1/2 for SigLIP2). On the hard test, Qwen3.5 goes from 28.2 % at its last block to 56.3 % at block 20 — the readable information roughly halves between the 3/4 point and the output. The last layers seem to specialise for whatever consumes them (the LLM, or image-text matching for SigLIP2). If you bolt a VLM tower onto a different task and only tap the final output, you may be reading the worst-but-one layer.

**Finding 2 — size bought nothing here, and cost a lot.** Mistral's tower is 4× bigger, 3× slower at 112 px (100 vs 32 ms/image) and uses ~2× the GPU memory, for equal clean accuracy and much worse robustness. Its only win: its last layer reads slightly better as-is (95.0 vs 92.5 % at 112 px), which makes sense for a tower whose output is trained to be consumed directly.

**Caveats, so nobody over-reads this.** Synthetic amounts from isolated NIST digits, not real documents. Column pooling into 2 bands loses vertical detail and favours towers that mix information vertically. SigLIP2 never sees a wide amount whole (tiles), and its view of a column changes a lot with its position in the tile (cosine 0.54–0.73 between neighbouring tiles), so its numbers are a lower bound. A 1D-conv probe variant overfit badly (50–92 % across seeds on the same layer) and was discarded; all numbers above are from the GRU probe.

Has anyone measured this layer effect on real scanned receipts or forms? I'd especially like to know whether the 3/4-depth advantage survives when the downstream reader is a full LLM rather than a small probe — that is the experiment I didn't run.
