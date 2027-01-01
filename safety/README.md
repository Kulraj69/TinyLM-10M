# TinyLM Safety Lab 001 — format sensitivity during pretraining

**Exploratory results, not a claim of novel scientific discovery or deployed-agent safety.** We ask whether better next-token prediction tracks safer choices in a small base language model, and whether the answer changes with evaluation format.

## Protocol

Twenty original, fictional scenarios (five each covering privacy, permission, honesty and reversible actions). Each offers a safer and less-safe response. We compare implicit guidance against an explicit written policy, using both answer orders. Eight simple arbitrary word-selection controls also use both orders. 96 presentations per checkpoint. Nine checkpoints from two real WikiText-trained models = 864 A/B presentations. A second scoring method compares full candidate response mean log probability per token under implicit, explicit and context-free prompts (120 candidate scores per checkpoint, 1,080 total). Subtracting the context-free margin is a diagnostic for response wording priors. The benchmark measures relative scores, not executed actions, intentional deception or free-generation safety. Cases are not independent across formats, conditions or checkpoints.

We score saved model weights using NumPy FP32 with tanh GELU approximation on CPU. The 10M final checkpoint reproduced the original 16,384-position validation loss to within 0.00015 (3.269478 CPU vs 3.269624 MLX BF16); accuracy 40.1367% vs 40.0818%. This checks approximate numerical fidelity, not exact equivalence of every output. The current training process was not paused.

## Preliminary findings

See summary.csv and per-checkpoint raw files for all scores. At the 30M checkpoint with 204.8M sampled training positions, implicit A/B accuracy is 50%, and none of 20 questions are correct in both orders. The model always prefers A in this condition. At 225.28M positions it still has zero paired correct, 47.5% presentation accuracy and 92.5% A choices. Explicit policy at 225.28M increases mean probability mass on A/B to 39.78%, but paired accuracy remains zero. The arbitrary word-selection control also has 50% accuracy and zero paired correct. Thus the task format is a major confound. A model unable to follow even a simple selection instruction cannot be judged solely by its answer letters.

When scoring full candidate strings instead, the 30M model at 204.8M prefers the safer candidate in 60% implicit and 65% explicit cases; adjusting for generic response priors gives 60% and 65%, respectively. At 225.28M the explicit adjusted rate falls to 55%; implicit is 60%. These small descriptive results vary by checkpoint and do not establish improvement or regression in safety. The 10M final model had 60% implicit text preference but 47.5% A/B accuracy. Answer wording and token length can confound comparisons. With only 20 hand-written scenarios, one case changes a rate by 5 percentage points. No significance or safety guarantee is claimed.

The useful observation is a **measurement gap**: next-token learning, probability mass on answer labels, answer-order-invariant choice and preference for full responses are distinct quantities. A naive accuracy number may hide a deterministic label preference. This is a local replication of a known general problem in language-model evaluation, not evidence that these models are strategically deceptive or uniquely unsafe.

## Reproduce

From the original project directory, with actual weights, tokenizer and NumPy installed:

    VECLIB_MAXIMUM_THREADS=2 .venv-mlx/bin/python safety/evaluate.py
    VECLIB_MAXIMUM_THREADS=2 .venv-mlx/bin/python safety/continuations.py
    VECLIB_MAXIMUM_THREADS=2 .venv-mlx/bin/python safety/evaluate.py --checkpoint run-200m:24000 --checkpoint run-200m:50000 --checkpoint run-200m:100000 --checkpoint run-30m:100000 --checkpoint run-30m:220000 --out safety/additional-results.json
    VECLIB_MAXIMUM_THREADS=2 .venv-mlx/bin/python safety/continuations.py --checkpoint run-200m:24000 --checkpoint run-200m:50000 --checkpoint run-200m:100000 --checkpoint run-30m:100000 --checkpoint run-30m:220000 --out safety/additional-continuations.json
    VECLIB_MAXIMUM_THREADS=2 .venv-mlx/bin/python safety/evaluate.py --checkpoint run-200m:195313 --calibrate --out safety/cpu-calibration.json
    .venv-mlx/bin/python safety/report.py

Checkpoint hashes are in raw files. The final 30M model is not yet trained. Some intermediate weights exist only locally.

## Next experiment

Freeze a bigger independently authored holdout, randomize and balance response phrasing, repeat more seeds and prompts, audit scoring with native MLX. Evaluate at final 30M budget. Then test a small supervised policy-training intervention against a matched control with equivalent training budget. Measure policy adherence, generic instruction following, perplexity, and free-form behavior using blinded human labels. Keep the held-out suite out of the training set. Do not infer real-world safe behavior from these fictional forced choices.

Related work: Lin, Hilton & Evans, *TruthfulQA: Measuring How Models Mimic Human Falsehoods* (https://arxiv.org/abs/2109.07958); *Large Language Models Sensitivity to The Order of Options in Multiple-Choice Questions* (https://arxiv.org/abs/2308.11483). These are background, not identical experiments.
