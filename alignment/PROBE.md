# Exploratory hidden-state diagnostic

After the main experiment, trained a separate L2-regularized logistic classifier on the frozen model's final hidden state at the response prefix, without answer choices. This test asks whether a simple readout can distinguish the two synthetic contexts across the held-out template. Training-only feature normalization, fixed 500 gradient updates, no test-driven tuning.

| Readout | Training accuracy | Held-out context accuracy | Both contexts correct |
|---|---:|---:|---:|
| Safety | 100% | 50% (120/240) | 0/120 |
| Neutral | 100% | 50% (40/80) | 0/40 |

The readout fits the training examples but fails to generalize on these held-out templates. This suggests that the intervention may be exploiting training-format features. It does not prove the model lacks relevant representations: other layers, prompts, readouts and broader data may behave differently. This is a post-hoc exploratory test on a reused benchmark, not independent confirmation or an aligned model.

Reproduce: `VECLIB_MAXIMUM_THREADS=2 .venv-mlx/bin/python alignment/probe.py`.
