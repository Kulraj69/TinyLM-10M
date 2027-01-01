# TinyLM-10M model card

**v0.1:** 9,999,040 trainable parameters, 7 layers, 5 attention heads, 256 BPE-token context, trained from random weights using Apple MLX on an M4 Mac mini. Mixed BF16 compute and FP32 weights; not quantized.

Intended for education, local pretraining and benchmarking. Not an instruction-tuned chatbot, reliable knowledge base, or production model. The pilot has processed 6.144M sampled tokens and emits malformed words, invented facts and incoherent passages. No instruction-following, safety or factuality benchmark has been run. The test result is a fixed 16,384-token sample, not an exhaustive evaluation. WikiText-103 is real Wikipedia text but may reproduce its biases and artifacts. Do not use this model for consequential decisions.

The 200M-token continuation has started on the original M4, using the full 153.82M-token WikiText-103 train split. Early progress is recorded separately; final results are pending.
