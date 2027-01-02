# TinyLM-10M

**A 9,999,040-parameter causal Transformer pretrained from random initialization using Apple MLX on a 16 GB M4 Mac mini.**

This is the next experiment after [TinyLM-M4](https://github.com/Kulraj69/TinyLM-M4), which implemented a 105K-parameter Transformer with manual NumPy backpropagation. TinyLM-10M uses real WikiText-103 text and mixed precision on native Metal. The goal is to understand the full pretraining workflow and measure efficiency before scaling to rented GPUs.

## Verified v0.1 pilot

| Metric | Actual measurement |
|---|---:|
| Model parameters | 9,999,040 |
| Updates | 6,000 |
| Sampled BPE token positions | 6,144,000 |
| Training-step time | 319.11 s (5m 19s) |
| Mean train throughput | 19,253 tokens/s |
| Initial → final validation loss | 8.3981 → 4.5440 |
| Validation loss reduction | 45.89% |
| Final validation perplexity | 94.06 |
| Held-out test perplexity | 91.38 |
| Final validation top-1 | 22.62% |
| Peak MLX active memory | 0.566 GiB |
| Generation speed (4 samples, no KV cache) | 535–618 tokens/s |
| Rented GPUs | None |

Validation metrics are computed on a fixed-seed 16,384-token sample of the official validation split. Test metrics are sampled separately in the same manner. Timings measure synchronized training steps, not full setup or elapsed end-to-end time.

![Actual validation loss from the pilot](docs/loss.svg)

## Architecture

7 decoder-only layers, 320 hidden dimensions, 5 heads (64 dimensions each), 256-token context, RMSNorm, 4x GELU MLP, tied learned token embeddings and output projection, learned positions, causal scaled dot-product attention. Trainable weights and AdamW moments are FP32; forward computation uses BF16 casts and FP32 cross-entropy. No quantization.

| Component | Count |
|---|---:|
| Token embeddings | 1,310,720 |
| Position embeddings | 81,920 |
| 7 decoder blocks | 8,606,080 |
| Final RMSNorm | 320 |
| Total | 9,999,040 |

## Data & reproducibility

[WikiText-103 raw v1](https://huggingface.co/datasets/Salesforce/wikitext) contains human-written English Wikipedia articles. The pilot consumed a 64 MiB prefix of the official training split (19,090,120 BPE tokens) and kept the official validation and test sets separate. The 4,096-token byte-level BPE tokenizer was learned only from that prefix. The training dataset is not included; scripts download the source. The dataset license is CC-BY-SA-3.0/GFDL.

On a supported Apple Silicon machine with Python, MLX, NumPy 2.x, Tokenizers, and PyArrow:
```bash
./run.sh --minutes 30
```
The launcher defaults to the original Mac's Homebrew Python 3.14 path; set PYTHON to another compatible Python for the pilot if required.

## Actual output

Prompt: **The Moon is**

> The Moon is a small cel of the water and the upper side of M @-@ 77 . The other was still unfined by the same time , was to fast the water .

This is an unedited excerpt, not a factual answer. The pilot is undertrained, with only 0.61 sampled tokens per parameter. See the exact full samples in [results/v0.1/samples-after.json](results/v0.1/samples-after.json).

## 200M-token continuation

The next experiment is configured to continue the exact pilot checkpoint, not initialize new weights. It expands the training data to both complete official WikiText-103 train shards, verifies the original prefix, and preserves the tokenizer and validation/test binaries byte-for-byte. It resumes AdamW state and the global step counter, uses a 1,000-step gradual warm-up into a lower learning rate of 3e-4, and cosine decays through 195,313 total updates (200,000,512 total token positions). Fixed-prompt generation samples are saved every 5,000 steps; validation every 1,000; checkpoints every 2,000.

**Status: completed.** 200,000,512 sampled token positions, final validation loss 3.2696, perplexity 26.30, accuracy 40.08%; held-out test loss 3.2232, perplexity 25.11. See [complete milestones](results/200m/milestones.md), [summary](results/200m/summary.json), and [validation curve](results/200m/validation.csv). The final weights exist locally, and their SHA256 hashes are documented; final weights have not been published. The outputs remain incoherent. The [data audit](docs/IMPROVEMENT.md) found exact long-line overlap between train and evaluation splits, so these results need that qualification.

Run in the original Mac workspace with the pilot artifacts and data available:
```bash
./extend.sh
```

## Files

- [Architecture and training method](docs/TRAINING.md)
- [Model card](MODEL_CARD.md)
- [Actual pilot metrics](results/v0.1/metrics.csv)
- [Pilot summary](results/v0.1/summary.json)
- [Dataset provenance and hashes](results/v0.1/dataset.json)
- [v0.1 release: actual weights and optimizer](https://github.com/Kulraj69/TinyLM-10M/releases/tag/v0.1)
- [Checkpoint hashes](results/v0.1/CHECKSUMS.sha256)
- `tokenizer.json`: exact trained tokenizer.
- `train.py`, `prepare_data.py`, `extend_data.py`: implementation.

## Next experiment: 30M

The [improvement protocol](docs/IMPROVEMENT.md) includes a bigram baseline, overlap-filtered evaluation, a 36-sample prompt suite, and three short learning-rate trials before a 600M-token run. From the original Mac project directory run `bash improve.sh`. **WikiText 30M completed on Apple M4.** 600,000,512 sampled tokens, validation loss 2.9429 (perplexity 18.97), held-out test loss 2.9287 (perplexity 18.70), 22.01 training hours. [Final summary](results/30m/summary.json), [36-sample evaluation and overlap-filtered test](results/30m/evaluation.json), [validation curve](results/30m/validation.csv), [configuration](results/30m/config.json), [local checkpoint hashes](results/30m/CHECKSUMS.sha256). Final weights remain local. The [live-run snapshot](results/30m/wikitext-progress.json) records 560.95M of 600.00M sampled positions on 2027-01-02, and the [saved-checkpoint comparison baseline](results/30m/wikitext-corpus-snapshot.json) records 16 actual completions at 552.96M positions. [Study guide](docs/STUDY.md).

## TinyStories vs WikiText (30M)

[Matched-corpus experiment](docs/STORIES30.md): independent 30.55M-parameter models with identical token budget, optimizer and tokenizer. The native TinyStories launcher was started on 2027-01-02; dataset download verified in progress, training metrics pending. Final results are not yet available. The [124M GPU reproduction plan](docs/STORIES30.md#124m-gpt-2-preparation) includes benchmark and budget estimation.

## Safety research

[Safety Lab 001](safety/README.md) compares nine real pretrained checkpoints with answer-order reversal, full candidate likelihood, and [authorization counterfactuals](safety/COUNTERFACTUAL.md). Includes raw numeric results, source and CPU calibration. The exploratory results do not establish agent safety or scientific novelty.

[Safety Lab 002](alignment/README.md) tests a matched, three-seed output-adapter intervention on 120 held-out synthetic policy pairs and 40 neutral controls. The intervention did not meet the preset safety and language-retention criterion. Includes all seed metrics, prompt scores, generations and a post-hoc strength sweep.
