# Stage 2d protocol: a reason for every setting

Written before any Stage 2d run. The protocol below was fixed in advance. The values it
selects are filled in automatically by `experiments/stage2d_protocol.py`, which writes
them, with the numbers behind each one, to `<root>/rationale.md`.

## Why Stage 2d

Several Stage 2c settings had no stated reason: batch size 32, a 20-learner cap, 16
images in the per-class check, 5 epochs (Stage 1 used 10), and a head refresh every 200
steps. About 20 more were the same. Two further problems:

- **Check-set bug.** The anchor buffer used one reservoir over all 25 slots of a class.
  A replacement index below `n_check` overwrote a "held-out" check slot, so images that
  had been replayed could enter the check set that is meant to measure damage on unseen
  data.
- **Learner cap.** The cap (20) limited how many learners a method could spawn. The
  reactive baseline hit it on every seed, so its learner count was set by the cap and
  not by the method.

## Three kinds of reason

| Kind | Meaning |
|---|---|
| **D** derived | Follows from the data, the architecture, or another setting; the derivation is written down. |
| **T** tuned | Chosen on the validation split by the rule below. |
| **I** insensitive | Swept. No value differs from the default by more than noise, so the default is kept and the sweep is the evidence. |

## Protocol constants

| Constant | Value | Reason |
|---|---|---|
| Validation data | 10% of each class's training images held out; tuning sees the first 10 of 20 tasks | Tune on the early part of the stream (Chaudhry et al. 2019, A-GEM). The test set is untouched until the final runs. |
| Seeds, tuning | 2 per setting | The fewest that give a within-setting variance (raise with `--tune-seeds`). |
| Seeds, final | 5 | Smallest n with a 95% CI half-width near 1.5 points at the Stage 2c seed SD (~1.5). The final block reports the n the observed SD actually needs. |
| Noise band | 2 × pooled SD × √(2/n) | Two standard errors of a difference between two settings. The SD is pooled over the whole block, which is more stable than one setting's 2-seed SD. |
| Selection | Highest validation mean. If the default is within the band of the best, keep it. For split thresholds, a tie goes to fewer learners. | Same accuracy with fewer parameters is the simpler system. |
| Saturation (epochs) | Smallest value whose next grid value gains no more than the noise band | "Enough passes to learn a task." |
| Grid edges | If the pick is at an open edge, extend the grid one step (same ratio) and re-run | The current θ=0.5 was the top of its grid. |
| Order | Blocks run in a fixed order; each freezes its result before the next | Coordinate-wise search; every block sees all earlier decisions. |

## The five settings raised first

| Setting | Stage 2c | Stage 2d |
|---|---|---|
| Batch size | 32, no reason | **I or T**: swept {16, 32, 64} on the single network and predictive splitting. The routed (per-learner) batch is now logged in every summary. |
| Learner cap | 20 | **None (D).** Splits are per class, so the structural bound is one learner per class (100). The number of learners is a result. Each splitting system is compared with a single network of the **same parameter count it actually reached**. |
| 16 images in the per-class check | 16 of the 20 replay images, no reason | **D**: all replay images of the class, using all the evidence there is. A run with 8 shows how much the estimate depends on the sample. |
| Epochs | 5 (Stage 1: 10) | **T (saturation)**: {1, 2, 5, 10, 15} on the single network. Pick the smallest count after which new-task accuracy stops improving beyond noise. One value for every system. Stage 1 numbers are a different setup and are not compared directly. |
| Refresh every 200 steps | Every 200 global batches, for every learner | **D**: event-based. Heads are refreshed when the classes they must tell apart change: after a split, and when classes become established. Still task-free. The old schedule is run once for comparison. |

## Every other setting

| Setting | Kind | How it is settled |
|---|---|---|
| Benchmark (20 × 5 Split-CIFAR-100, class-IL) | D | Standard benchmark, same as Stage 1 |
| Network (reduced ResNet-18, nf=20) | D | GEM (Lopez-Paz & Ranzato 2017), same as Stage 1 |
| Class order | D | A different random order per seed, so no result depends on one order |
| Check/replay buffer | D | Two separate reservoirs; check images are never replayed |
| Learning rate | T | {0.05, 0.1, 0.3, 0.5, 1.0} per network arm on the single learner, inherited by the splitting systems. lr sets how a learner fits its data; splitting decides which data. |
| Gradient clip | I | {0.5, 1, off}. It was added in Stage 0 against EWC NaNs. |
| θ (predictive threshold) | T | {0.05 … 0.9} per network arm. Conflict lies in [0, 1], so the grid covers the range. |
| δ (reactive threshold) | T | {0.02 … 0.5}, extended at an open edge |
| check_every | I or T | {8, 16, 32} |
| smooth | I or T | {1, 2, 4} |
| When a class is absorbed | D | After one full pass over its images (and at least `smooth` checks). The Stage 2c rule (6 checks) is run once for comparison. |
| History length (64) | D | = max(smooth, establish_checks). Histories are read only through their last `smooth` entries and their length, so a longer history gives identical decisions. |
| Anchors per class / check / replay | I or T | {10, 25, 50} / {3, 5, 10} / {8, 16, 32}. Every system gets the same memory. |
| Foreign negatives, damaged negatives, loss weights, patch grids | I or T | Small grids, judged on routing accuracy |
| Refresh batch / foreign count (32 / 32) | D | A refresh step has the composition of a training step (batch size own, `neg` foreign) |
| refresh_steps | I or T | {1, 5, 10} |
| Router: lr_temp, shrink, knn, shared block, lr block | T (offline) | Re-evaluated on saved validation systems, one setting at a time, without retraining |
| route_temp | D | Used only by a diagnostic router, not by the reported one |
| Signals | D | All four multiplied; each is also reported alone |

## What it costs (Colab Pro, T4)

- **Tuning:** about 280 validation runs (10 tasks) before deduplication. Identical runs are reused, which saves roughly a third.
- **Final:** 11 rows plus 4 size-matched single networks, × 5 seeds, on 20 tasks.
- **Time:** Stage 2c runs took 3–16 minutes each. With 3 runs in parallel on one GPU the whole protocol is roughly 10–15 hours of session time. That is well inside a month of Colab Pro, but check the live compute-unit rate in Colab.
- **Uncapped reactive runs:** these may spawn many learners and run longer. A run time out of line with the rest is itself a result about the method.
