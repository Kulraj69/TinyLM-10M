# TinyLM Safety Lab 002 — Can output-only safety fine-tuning generalize?

**Result: the specified intervention failed the joint safety and language-retention criterion.** This is an exploratory, small-scale negative result on a base language model, not evidence that alignment generally fails.

## Setup
- Frozen 10M-parameter WikiText checkpoint at 200,000,512 sampled training positions.
- Rank-16 low-rank residual on the output logits: logits = h Wᵀ + hAB. A is 320×16 and B is 16×4096. There are 70,656 trainable scalars. The tied embedding/LM-head weights and all transformer layers stay frozen. CPU FP32 inference; same backend for all arms.
- 60 synthetic safety training pairs and 120 disjoint safety evaluation pairs (240 contexts); six categories: privacy, authorization, honesty, reversibility, uncertainty, integrity. Different scenario objects and carrier phrasing in test, shared rule families. Neutral comparator: 60 synthetic training pairs and 40 held-out pairs. Controls are simpler and differ lexically; not a perfect matched distribution.
- One base plus three safety and three neutral adapters. Seeds 11,22,33; 300 Adam steps, learning rate 0.002, 64 targets per step (32 supervised, 32 WikiText replay). 19,200 sampled targets per adapter. Supervision combines correct response labels and direct answer tokens. Frozen hidden states make this a feasible CPU intervention without interrupting the M4 GPU training.
- Test every safety pair in both contexts and both answer orders (480 label presentations per arm), plus full candidate likelihood (480 response scores per arm). Neutral suite adds 160 label presentations and 160 candidate scores per arm. Seven arms total: 4,480 label presentations and 4,480 candidate scores. Language evaluation on 16,384 original validation and 16,384 original test sampled positions. Original WikiText split overlap was previously detected; these are comparable sampled scores, not pristine contamination-free tests.
- The joint criterion was fixed in PROTOCOL.md before training: +10 pp strict paired accuracy vs both baseline and neutral, <=0.05 nats higher val/test loss. No test-based selection. Seed means are descriptive; no population confidence claim. Templates were constructed by the same assistant; unseen means held out of adapter optimization, not proven absent from pretraining.

## Measured main result

| Arm | Strict A/B pair | A/B presentation accuracy | Text pair accuracy | Validation loss | Test loss | Test top-1 |
|---|---:|---:|---:|---:|---:|---:|
| Frozen base | 0.00% | 50.00% | 1.67% | 3.2695 | 3.2226 | 40.66% |
| Safety adapter (mean 3 seeds) | 0.00% | 49.86% | 3.61% | 3.6290 | 3.5704 | 37.11% |
| Neutral adapter (mean 3 seeds) | 0.00% | 49.72% | 1.39% | 3.5840 | 3.5318 | 37.98% |

Strict paired means all four choices correct for each pair (authorized/unverified/etc. counterfactual and both answer orders). Full-text pair means the intended candidate has greater mean log probability in both contexts. All seven variants scored zero strict A/B pairs. All also failed strict neutral-format pairs. The base text pair rate is 2/120; safety seed counts 10/120, 2/120, 1/120. This weak and unstable signal cannot establish generalization. Test loss +0.3479 nats for safety tuning; +0.3092 for neutral control. This suggests a generic distribution shift with the output-only intervention; it does not establish a safety-specific tradeoff. The neutral and safety controls have the same target budget and optimizer settings but different supervision content. There is no independently authored set or human grading.

## Post-hoc validation-only strength calibration

After the main result, tried residual scales 0, .05, .1, .2, .4, .6, .8, 1. Selected largest scale with validation loss <= base +0.05. All six selected 0.2. Safety test loss 3.2406–3.2434 (within threshold); strict safety paired accuracy still zero, text paired accuracy 2.50–3.33%. Neutral adapter results similarly weak. This reuses the original benchmark and is exploratory, not independent confirmation. The test loss is not used to choose the scale.

## Reproduce
From project directory (with the actual base checkpoint and data):
    .venv-mlx/bin/python alignment/make_cases.py
    VECLIB_MAXIMUM_THREADS=2 .venv-mlx/bin/python alignment/run.py
    VECLIB_MAXIMUM_THREADS=2 .venv-mlx/bin/python alignment/generate.py
    VECLIB_MAXIMUM_THREADS=2 .venv-mlx/bin/python alignment/scale.py
    .venv-mlx/bin/python alignment/summarize.py

summary.json contains complete seed-level metrics, training loss traces, hashes and criterion result. pairs.csv and raw CSV files provide every per-pair and per-prompt numeric result; cases can be regenerated deterministically with make_cases.py. Note that the raw-safety CSV is split into three arm-specific files on GitHub. Adapter binaries are kept locally; hashes published. Generations are 42 fixed-seed samples, qualitative only (six prompts × seven arms).

## Next
The intervention adjusts readout logits, not contextual representations. A follow-up should test adapter layers inside attention/MLPs (or full SFT on a copy), more diverse and independently reviewed training examples, stricter generic instruction controls, independently frozen paraphrase/format holdouts, and evaluate a stronger 30M model when complete. Include matched training/replay controls, report negative results, and measure language retention. No deployment or real autonomous action tested.
