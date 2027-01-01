# Improvement experiment

The 10M run completed 200,000,512 sampled token positions. Its 16,384-position validation sample reached loss 3.2696, perplexity 26.30 and accuracy 40.08%. Generation remains poor.

## Measured data audit

- Corpus: 153,819,191 training tokens, 4,096 vocabulary entries, 4,021 used in training.
- Exact normalized long-line overlap with training: 3/1,563 validation lines and 41/1,774 test lines (at least 160 characters). These are line counts, not a measure of all contamination or unique token leakage. Shorter matches, near duplicates and paraphrases were not examined.
- A separate filtered evaluation removes those exact matches: 321,741 validation tokens and 359,322 test tokens remain. Re-encoding the original text reproduced the original binary exactly before filtering.
- Smoothed bigram baseline on the same 16,384 validation positions used by the original trainer: loss 4.7309, perplexity 113.39, top-1 16.55%. The transformer learns more than one-token context. This is not a generation quality benchmark.
- The pilot tokenizer fragments everyday words and preserves WikiText punctuation markers. No unknown tokens were observed. A wider, cleaner corpus and newly trained tokenizer are reasonable later experiments, with separate evaluation because tokenization changes perplexity.
- The filtered splits are additional diagnostic evaluations. No claim of comprehensive deduplication. Removing lines creates new adjacency boundaries. The 10M scores above are from the original official splits; filtered scores await native MLX execution.

## Next experiment

From the original Mac project directory, run:

    bash improve.sh

The launcher checks GPU and data, evaluates the completed 10M weights on original and filtered validation and filtered final test, and generates 12 prompts with 3 seeds (36 samples). It then runs independent 30M trials of 1,024,000 sampled tokens each, with learning rates 0.0002, 0.0003 and 0.0006. Choose the lowest short-run validation loss automatically. Early rankings need not hold for longer schedules. Train the 30M model from scratch on the same WikiText corpus, with the same tokenizer and validation protocol, up to 600,000,512 token positions. Compare at matching token counts and collect the final expanded evaluation. Test is reserved for the final completed budget, not used to select a learning rate.

This comparison changes width, depth, training schedule and prior corpus exposure; it cannot isolate model size causally. A fully controlled size experiment would also rerun 10M from scratch with matched schedule. Use identical prompts and seeds, report repetition separately from coherence, and never treat generated facts as verified. The diagnostic evaluator and 30M training still require a native Metal run; nothing here represents a completed 30M result.

After this run, consider a separate, clean document-level corpus and a different tokenizer. Preserve source licenses and document boundaries, hash and split by document, and check exact/near duplicate overlap. Compare clean text on bits per byte where tokenizers differ. First benchmark a short run, then decide compute budget. The 124M CUDA setup is prepared but has not been executed.
