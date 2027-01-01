# Training methodology

The model is a decoder-only Transformer trained with next-token cross-entropy. Every batch has 4 randomly sampled windows of 256 input IDs and shifted targets, or 1,024 sampled token positions. Attention is strictly causal; a verification test changes future tokens and measures zero maximum difference in earlier logits.

The pilot initialized all matrix weights normally with standard deviation 0.02, layers apply RMSNorm with learned scale, and residual attention and GELU MLP branches. Token embeddings are tied to the output projection. RMSNorm and linear weights are cast to the BF16 activation type for forward computation; cross-entropy is calculated in FP32. The underlying FP32 parameters are updated with MLX automatic differentiation and AdamW (betas 0.9, 0.95, weight decay 0.1, bias correction, global gradient norm clipping at 1). The 6,000-step pilot used 100-step warmup and cosine decay from a base learning rate of 6e-4 to 6e-5.

The data script reads the official WikiText raw parquet split, retains lines including separators, and learns byte-level BPE only from the training prefix. Validation and test tokens are never sampled for gradient updates. Fixed-seed evaluation takes 16 batches, or 16,384 positions, for each split. A unigram baseline is estimated only from training frequencies. The pilot uses repeated random windows, not an epoch-based sampler. The reported time is the sum of synchronized training updates; actual wall time is longer.

The extension preserves tokenizer identity, exact pilot token-prefix equality, and the held-out splits. It continues weights, optimizer moments and RNG state from the last pilot checkpoint and uses a distinct output directory. The global counter includes the 6.144M pilot tokens. The extension targets 200M total sampled positions, not 200M additional positions. It expands the corpus to the full official train split; exact token count is recorded only after preparation. Periodic generation uses the same four prompts/seeds, top-40 sampling, temperature 0.8, without a KV cache. Samples and held-out loss are tracking signals, not a comprehensive quality or factuality benchmark.

## Pilot results

- Validation loss: 8.3981268 → 4.5439654; perplexity 4438.74 → 94.06.
- Test sample loss 4.514991 and perplexity 91.38.
- Validation top-1 accuracy 0.061% → 22.62%.
- 6,144,000 sampled tokens in 319.11 seconds of synchronized updates.
- No quantized training or inference.

The 200M continuation is a separate experiment. Do not compare character-level perplexity of the first 105K model with BPE perplexity here.
