# Consensus stability under float noise (2026-11-25)

## Problem
The same upload gave sample ARI .295 (k 7) through the app and about .50 (k 11) in the experiments. The text was identical. The embeddings differed by at most 1.04e-7 (batching noise in the embedder).

## Root cause
1. **UMAP is chaotic.** A 1e-7 change in the input moves the seeded 10-D layout by up to 5.8 units. A single run's ARI on sample ranges from .12 to .50, and k from 2 to 10.
   - `init="random"`, so the start is identical. The kNN graph is effectively identical too.
   - A tiny weight change shifts an edge's sampling epoch, and the nonconvex SGD amplifies it.
   - A seeded run is reproducible only for bit-identical input. Otherwise it is a random draw, so noise variance and seed variance are the same thing.
2. **Five consensus runs did not average this out.** HDBSCAN on a co-association matrix with only 6 distinct levels acts like a threshold, so the result falls into one of two modes. The app's embeddings hit the bad mode at seeds 0, 1 and 2 (.295, .288, .282). The cached experiment embeddings, 1e-7 away, happened not to.
3. **Earlier evidence missed it.** Earlier evidence used 3 seeds. That is too few to see a mode that appears in about 1 draw in 5 on some sets.

Rejected cause: rounding the embeddings to 4 decimals (`exp/stability.py`). With n × 384 values, some always sit on a rounding boundary, so 0 of 9 noisy trials were bit-identical. Agreement did not change.

## Experiment
Script: `exp/consensus_variance.py`, output in `var/cache/gate/consensus_variance*.jsonl`.
- **Sets:** 9 labelled sets, using the app's own embeddings (`build_texts` + `embeddings.embed`, MiniLM on CPU).
- **Draws:** 20 independent draws per set, with non-overlapping seed blocks.
- **Parity check:** draw 0 reproduces the app's labels exactly.
- **Metrics:** ARI is noise-inclusive. "agree" is the mean pairwise ARI between draws.

| variant | mean | sd | p10 | agree |
|---|---|---|---|---|
| single run (no consensus) | .423 | .061 | .384 | .713 |
| **5 runs, HDBSCAN on co (before)** | .469 | .024 | .439 | .792 |
| 10 runs | .473 | .017 | .452 | .811 |
| 20 runs | .473 | .015 | .456 | .837 |
| 5 runs, 500 epochs | .468 | .020 | .448 | .810 |
| 5 runs, spectral init | .470 | .023 | .448 | .795 |
| 20 runs, average-linkage EAC cut .5 | .438 | .019 | .420 | .912 |
| 20 runs, EAC max-lifetime cut | .407 | .045 | .353 | .792 |
| **20 runs, runs 1-19 at 100 epochs (adopted)** | .473 | .014 | .458 | .846 |

- EAC agrees most with itself, but it is consistently wrong: it over-merges (uav .91 to .83, sample .47 to .35).
- Per set, the adopted variant vs before:
  - gains: aerospace .505 to .529, adversarial .324 to .342, sample .465 to .477, uav_phase2 .903 to .913, multidomain .689 to .703.
  - losses: bit_control .185 to .169, dependency_gold .183 to .154, promise .058 to .049. These three are granularity-limited sets (see `error_analysis.md`).

## Paired A/B in the production text path (old `ca205db` vs new)
10 sets x seeds 0-4, same cached embeddings; per-set table in the session scratchpad, summary here.

| model | mean ARI | worst seed (mean over sets) | agreement |
|---|---|---|---|
| gte | .523 -> .529 | .499 -> .517 | .827 -> .908 |
| MiniLM | .523 -> .521 | .506 -> .513 | .871 -> .928 |

Largest per-set changes:
- **Gains:** gte stress_600 +.072, aerospace +.024/+.039, multidomain +.008/+.031.
- **Losses:** dependency_gold -.031/-.028, MiniLM sample -.028 (5 seeds; the 20-draw run says +.012), MiniLM uav_fms_2k -.019.

The uav_fms_2k loss is granularity, not error. The converged consensus splits two of the 17 gold groups into coherent subtopics:
- Datalink: "primary/secondary radio" vs link manager/decoder.
- GroundStation: "operator display/moving map" vs ground control station.

200 epochs does not recover it (.946). Five runs reached .979 only because the coarse co-association matrix missed the split.

## Rejected alternative: medoid partition
I tested picking the run with the highest mean ARI to the other 19 runs, then applying rescue. This keeps a single run's granularity. 10 sets x 10 draws:

| variant | mean | p10 | agree |
|---|---|---|---|
| medoid | .502 | .471 | .857 |
| adopted | .522 | .512 | .862 |

The medoid wins only on the granularity-limited sets: bit_control .206, dependency_gold .200. It loses badly on sample (.380, p10 .290) and on uav_phase2/stress (.845/.856).

## Eval gates
`python -m eval run --model real --suite fast` fails 2 gates against the stored baselines. The old code (`ca205db`) passes the same eval.
- **bit_control `hungarian_accuracy_pct`:** 47.25 -> 39 (k 6 -> 10).
- **uav_fms_2k `accuracy_noise_inclusive_pct`:** 96.85 -> 94.34 (k 17 -> 18; the subtopic split above).

The eval uses one seed. Over 20 draws, bit_control falls .185 -> .169 and uav_fms_2k averages .973. Refreshing the baselines needs the user's OK.

## Cost
Each extra consensus run used to call `reduce.reduce`, which also computed the 2-D viz UMAP and then discarded it. That was about half the time of each run: 2.44 s vs 1.24 s at 1,204 rows.

The extra runs now compute only the 10-D layout, at 100 epochs (about 0.6 s at 1,204 rows). So 19 extra runs cost about the same as the 4 full runs did before.

Threads cannot parallelise the runs: the seeded UMAP SGD kernel is `njit(parallel=False)` without `nogil`.

## Limits
Runs are deterministic only for bit-identical embeddings. Another CPU, BLAS or batch size can still produce a different draw. The fix narrows the spread (sd .024 to .014, worst-decile ARI .439 to .458); it does not remove it.
