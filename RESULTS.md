# Results: full GPU run, 17 December 2026

This report covers the full run of the pipeline described in `ANALYSIS_PLAN.md` on all three models. Section numbers in brackets refer to that plan. File paths are relative to the repository root on branch `modal-run`. Everything under `results/` and `lenses/` comes from `archive/results_20261217_final.tar.gz` (SHA-256 in `share/`), except `results/gpu_extra/` and `results/gpu_stats_tuned/`. Those two folders were computed locally on CPU from the archived outputs after the run and are included in the share zip.

Files from `analysis/stats.py` carry the prefix `PRELIMINARY_`. That prefix is a fixed label in the code. The files in `results/gpu_stats/` and `results/gpu_stats_tuned/` are from the full run.

## 1. What ran

- Models: `meta-llama/Llama-3.1-8B` (L = 32), `Qwen/Qwen2.5-7B` (L = 28) and `google/gemma-2-9b` (L = 42), base weights in bf16.
- Questions: the 19,742-question analysis set [1], each in the four cyclic option orders `cyc0..cyc3` and the seeded permutation `perm`, so five forward passes per question per model.
- Readouts: logit lens (primary) and tuned lens (secondary), each at every layer 0..L.
- Activation patching: 1,200 questions per model, entity-swap corruption, the `prompt` variant (`results/patch_<model>_prompt/meta.json`, `n_sample` = 1200, `min_effect` = 1.0).
- Hardware: one H100 on Modal per model. The forward batch size was 64 for every model. The per-model defaults in `config/models.yaml` are 16, 16 and 8. Batch size changes floating-point rounding only. Each `results/depth_*.meta.json` records `batch_size`: 64, with the torch (2.7.1+cu128) and transformers (5.18.0) versions.
- Step timings are in `results/gpu_run_log.tsv`. The GPU steps (forward passes, tuned-lens training, depth tables, patching and smoke check) took 805 s for Llama, 713 s for Qwen and 1,195 s for Gemma. The CPU statistics step took 3,439 s.
- Smoke checks (`results/smoke_<model>.txt`): on 50 questions, the logit lens applied to the stored fp16 activations at layer L gave the same argmax as the model output on every question, for all three models.

Final-layer accuracy under the rotation-averaged readout (`results/depth_<model>_cyc_logit_agg.parquet`):

| model        |   layers L |   questions |   accuracy, rotation average |   correct in all 4 orders |   n correct (rotation average) |
|:-------------|-----------:|------------:|-----------------------------:|--------------------------:|-------------------------------:|
| Llama-3.1-8B |         32 |       19742 |                        0.85  |                     0.767 |                          16780 |
| Qwen2.5-7B   |         28 |       19742 |                        0.828 |                     0.752 |                          16352 |
| Gemma-2-9B   |         42 |       19742 |                        0.859 |                     0.722 |                          16952 |

The tuned lens was trained per model and evaluated on 195 chunks of the WikiText-103 validation split (`lenses/<model>.eval.json`). It lowered the KL to the final output at every layer in all three models.

| model        |   eval chunks |   mean KL, logit lens (layers 0 to L-1) |   mean KL, tuned lens | layers where tuned < logit   | KL at middle layer, logit / tuned   |
|:-------------|--------------:|----------------------------------------:|----------------------:|:-----------------------------|:------------------------------------|
| Llama-3.1-8B |           195 |                                    8.03 |                  3.47 | 32 of 32                     | 9.06 / 3.59                         |
| Qwen2.5-7B   |           195 |                                   10.04 |                  4.48 | 28 of 28                     | 11.63 / 4.98                        |
| Gemma-2-9B   |           195 |                                   12.28 |                  4.26 | 42 of 42                     | 9.89 / 4.93                         |

## 2. Primary metric

The rule in [2] keeps `d_soft` unless a challenger beats it by at least 0.10 in Spearman-Brown corrected split-half reliability, with its CI lower bound above `d_soft`'s CI upper bound, in at least two of three models. `results/primary_metric.json` records the outcome: `l_star_cyc`, which qualified in Qwen and Gemma (2 wins; `d_margin` 0 wins).

Split-half reliability on the logit lens, questions correct in both halves (`results/reliability_<model>_splithalf_logit.csv`):

| model        | metric          |     n |   half-vs-half Spearman |   Spearman-Brown, 4 orders | 95% CI           |
|:-------------|:----------------|------:|------------------------:|---------------------------:|:-----------------|
| Llama-3.1-8B | d_soft          | 16223 |                   0.598 |                      0.748 | 0.740 to 0.758   |
| Llama-3.1-8B | l_star_cyc      | 16223 |                  -0.043 |                     -0.09  | -0.130 to -0.056 |
| Llama-3.1-8B | d_margin        | 12595 |                  -0.129 |                     -0.295 | -0.339 to -0.250 |
| Llama-3.1-8B | l_star_cal_mean | 11364 |                  -0.199 |                     -0.497 | -0.557 to -0.438 |
| Llama-3.1-8B | l_star_mean     | 15141 |                   0.312 |                      0.476 | 0.458 to 0.494   |
| Qwen2.5-7B   | d_soft          | 15696 |                   0.202 |                      0.336 | 0.312 to 0.358   |
| Qwen2.5-7B   | l_star_cyc      | 15696 |                   0.291 |                      0.451 | 0.430 to 0.469   |
| Qwen2.5-7B   | d_margin        | 11248 |                  -0.275 |                     -0.758 | -0.823 to -0.690 |
| Qwen2.5-7B   | l_star_cal_mean | 10348 |                  -0.29  |                     -0.816 | -0.891 to -0.748 |
| Qwen2.5-7B   | l_star_mean     | 14832 |                   0.384 |                      0.555 | 0.539 to 0.571   |
| Gemma-2-9B   | d_soft          | 16050 |                   0.064 |                      0.121 | 0.091 to 0.151   |
| Gemma-2-9B   | l_star_cyc      | 16050 |                   0.149 |                      0.26  | 0.233 to 0.285   |
| Gemma-2-9B   | d_margin        | 12588 |                  -0.185 |                     -0.454 | -0.504 to -0.399 |
| Gemma-2-9B   | l_star_cal_mean | 10854 |                  -0.235 |                     -0.613 | -0.677 to -0.551 |
| Gemma-2-9B   | l_star_mean     | 14249 |                   0.66  |                      0.795 | 0.788 to 0.802   |

How the rule applied to `l_star_cyc` versus `d_soft`:

- Qwen: 0.451 [0.430, 0.469] against 0.336 [0.312, 0.358]. The difference is 0.115 and 0.430 > 0.358, so it qualifies.
- Gemma: 0.260 [0.233, 0.285] against 0.121 [0.091, 0.151]. The difference is 0.139 and 0.233 > 0.151, so it qualifies.
- Llama: -0.090 against 0.748, so it does not qualify.

`d_margin` has negative values in all three models and qualifies in none.

The corrected reliability of the chosen metric is low in all three models. In Llama it is negative. Spearman-Brown applied to a negative half-split correlation has no reliability interpretation, so the raw half-split Spearman column is the one to read there (-0.043). `d_margin` and `l_star_cal_mean` have negative half-split correlations in all three models. `d_soft` is reported alongside `l_star_cyc` throughout this document.

![reliability](figures/reliability.png)

*Split-half reliability, logit lens (`paper/figures/reliability.pdf`). The axis starts at 0, so negative values (see the table in section 2) are not drawn.*

Tuned lens, same procedure (`results/reliability_<model>_splithalf_tuned.csv`). The rule is applied on the logit lens only; these are for comparison.

| model        | metric     |   Spearman-Brown, 4 orders | 95% CI           |
|:-------------|:-----------|---------------------------:|:-----------------|
| Llama-3.1-8B | d_soft     |                      0.789 | 0.782 to 0.797   |
| Llama-3.1-8B | l_star_cyc |                     -0.285 | -0.329 to -0.247 |
| Qwen2.5-7B   | d_soft     |                      0.305 | 0.282 to 0.328   |
| Qwen2.5-7B   | l_star_cyc |                      0.443 | 0.424 to 0.462   |
| Gemma-2-9B   | d_soft     |                      0.587 | 0.572 to 0.600   |
| Gemma-2-9B   | l_star_cyc |                      0.22  | 0.192 to 0.246   |

Test-retest between the original option order and the `perm` order, single-order metrics, questions correct in both (`results/reliability_<model>_orig_vs_perm_{logit,tuned}.csv`). Agreement is weak: Spearman 0.12 to 0.40.

| model        | readout   | metric     |     n |   Spearman |   within 1 layer |
|:-------------|:----------|:-----------|------:|-----------:|-----------------:|
| Llama-3.1-8B | logit     | l_star     | 15970 |      0.123 |            0.342 |
| Llama-3.1-8B | logit     | l_star_cal | 15724 |      0.132 |            0.618 |
| Llama-3.1-8B | logit     | d_soft_cal | 15970 |      0.375 |            0.521 |
| Llama-3.1-8B | tuned     | l_star     | 15970 |      0.207 |            0.398 |
| Llama-3.1-8B | tuned     | l_star_cal | 15724 |      0.13  |            0.614 |
| Llama-3.1-8B | tuned     | d_soft_cal | 15970 |      0.403 |            0.533 |
| Qwen2.5-7B   | logit     | l_star     | 15637 |      0.273 |            0.38  |
| Qwen2.5-7B   | logit     | l_star_cal | 15140 |      0.216 |            0.612 |
| Qwen2.5-7B   | logit     | d_soft_cal | 15637 |      0.304 |            0.616 |
| Qwen2.5-7B   | tuned     | l_star     | 15637 |      0.254 |            0.372 |
| Qwen2.5-7B   | tuned     | l_star_cal | 15140 |      0.211 |            0.61  |
| Qwen2.5-7B   | tuned     | d_soft_cal | 15637 |      0.292 |            0.623 |
| Gemma-2-9B   | logit     | l_star     | 15615 |      0.151 |            0.336 |
| Gemma-2-9B   | logit     | l_star_cal | 14973 |      0.173 |            0.525 |
| Gemma-2-9B   | logit     | d_soft_cal | 15615 |      0.241 |            0.524 |
| Gemma-2-9B   | tuned     | l_star     | 15615 |      0.157 |            0.362 |
| Gemma-2-9B   | tuned     | l_star_cal | 14973 |      0.18  |            0.524 |
| Gemma-2-9B   | tuned     | d_soft_cal | 15615 |      0.304 |            0.608 |

## 3. Depth

Median depth in layers, questions correct under the rotation average (`results/depth_<model>_cyc_{logit,tuned}_agg.parquet`):

| model        |     n |   median l_star_cyc, layers (logit) |   median d_soft, layers (logit) |   median l_star_cyc, layers (tuned) |   median d_soft, layers (tuned) |
|:-------------|------:|------------------------------------:|--------------------------------:|------------------------------------:|--------------------------------:|
| Llama-3.1-8B | 16780 |                                  17 |                            20.2 |                                  17 |                            20.1 |
| Qwen2.5-7B   | 16352 |                                  20 |                            22.7 |                                  20 |                            22.9 |
| Gemma-2-9B   | 16952 |                                  26 |                            31.1 |                                  26 |                            32.1 |

`l_star_cyc` is concentrated on one or two layers (`results/depth_<model>_cyc_logit_agg.parquet`):

| model        |     n |   most common layer |   share at that layer | interquartile range (layers)   |
|:-------------|------:|--------------------:|----------------------:|:-------------------------------|
| Llama-3.1-8B | 16780 |                  17 |                 0.439 | 16 to 17                       |
| Qwen2.5-7B   | 16352 |                  20 |                 0.606 | 19 to 20                       |
| Gemma-2-9B   | 16952 |                  27 |                 0.322 | 23 to 27                       |

`figures/layer_curves.png` shows the share of questions with the gold answer first at each layer. In all three models the share stays at chance (0.25) until a narrow band of layers, then rises to the final accuracy within a few layers. `figures/depth_distribution.png` shows `d_soft` for each model with a spread of a few hundredths of the depth.

![layer_curves](figures/layer_curves.png)

*Share of questions with the gold answer first at each layer, logit lens (`paper/figures/layer_curves.pdf`).*

![depth_distribution](figures/depth_distribution.png)

*Distribution of `d_soft`, questions correct under the rotation average (`paper/figures/depth_distribution.pdf`).*

### By state

Per-state medians with bootstrap 95% CIs are in `results/gpu_stats/PRELIMINARY_state_medians.csv`. Summary:

| model        | metric     |   states |   distinct state medians (layers) | lowest state median (layers)      | highest (layers)                                       |
|:-------------|:-----------|---------:|----------------------------------:|:----------------------------------|:-------------------------------------------------------|
| Llama-3.1-8B | l_star_cyc |       36 |                                 1 | 17.0 (Andaman_and_Nicobar, n=156) | 17.0 (West_Bengal, n=403)                              |
| Llama-3.1-8B | d_soft     |       36 |                                27 | 19.8 (Meghalaya, n=116)           | 20.8 (Dadra_and_Nagar_Haveli_and_Daman_and_Diu, n=280) |
| Qwen2.5-7B   | l_star_cyc |       36 |                                 1 | 20.0 (Andaman_and_Nicobar, n=156) | 20.0 (West_Bengal, n=380)                              |
| Qwen2.5-7B   | d_soft     |       36 |                                27 | 22.5 (Andaman_and_Nicobar, n=156) | 23.0 (Madhya_Pradesh, n=419)                           |
| Gemma-2-9B   | l_star_cyc |       36 |                                 3 | 24.0 (Arunachal_Pradesh, n=666)   | 27.0 (Himachal_Pradesh, n=513)                         |
| Gemma-2-9B   | d_soft     |       36 |                                31 | 30.7 (Meghalaya, n=115)           | 31.7 (Andaman_and_Nicobar, n=166)                      |

For Llama and Qwen every one of the 36 states has the same median `l_star_cyc`. The range of state medians of `d_soft` is 1.0 layer (Llama), 0.5 layer (Qwen) and 1.0 layer (Gemma).

### By attribute

Median layers [bootstrap 95% CI] (n), logit lens (`results/gpu_extra/depth_by_attribute_and_question_type.csv`).

`l_star_cyc`:

| attribute              | Llama-3.1-8B         | Qwen2.5-7B           | Gemma-2-9B           |
|:-----------------------|:---------------------|:---------------------|:---------------------|
| Art                    | 17 [17, 17] (n=1377) | 20 [20, 20] (n=1360) | 26 [25, 26] (n=1444) |
| Costume                | 17 [17, 17] (n=925)  | 20 [20, 20] (n=910)  | 25 [24, 26] (n=943)  |
| Cuisine                | 17 [17, 17] (n=1011) | 20 [20, 20] (n=1002) | 26 [26, 26] (n=1036) |
| Cultural_Common_Sense  | 17 [17, 17] (n=1227) | 20 [20, 20] (n=1194) | 26 [26, 26] (n=1235) |
| Dance_and_Music        | 17 [17, 17] (n=1251) | 20 [20, 20] (n=1227) | 26 [26, 26] (n=1269) |
| Festivals              | 17 [17, 17] (n=1582) | 20 [20, 20] (n=1535) | 26 [26, 27] (n=1604) |
| History                | 17 [17, 17] (n=1819) | 20 [20, 20] (n=1735) | 26 [26, 26] (n=1800) |
| Language               | 17 [17, 17] (n=459)  | 20 [20, 20] (n=444)  | 24 [24, 26] (n=451)  |
| Medicine               | 17 [17, 17] (n=51)   | 20 [19, 20] (n=50)   | 26 [24, 27] (n=54)   |
| Nightlife              | 17 [16, 18] (n=25)   | 20 [20, 20] (n=19)   | 27 [26, 27] (n=31)   |
| Personalities          | 17 [17, 17] (n=708)  | 20 [20, 20] (n=697)  | 26 [26, 26] (n=736)  |
| Religion               | 17 [17, 17] (n=362)  | 20 [20, 20] (n=340)  | 26 [26, 26] (n=351)  |
| Rituals_and_Ceremonies | 17 [17, 17] (n=499)  | 20 [20, 20] (n=479)  | 26 [26, 27] (n=494)  |
| Sports                 | 17 [17, 17] (n=119)  | 20 [20, 20] (n=107)  | 26 [24, 26] (n=115)  |
| Tourism                | 17 [17, 17] (n=2852) | 20 [20, 20] (n=2698) | 26 [26, 26] (n=2833) |
| Transport              | 17 [16, 17] (n=46)   | 20 [19, 20] (n=40)   | 26 [24, 27] (n=47)   |

`d_soft`:

| attribute              | Llama-3.1-8B               | Qwen2.5-7B                 | Gemma-2-9B                 |
|:-----------------------|:---------------------------|:---------------------------|:---------------------------|
| Art                    | 20.3 [20.2, 20.4] (n=1377) | 22.8 [22.7, 22.8] (n=1360) | 31.2 [31.1, 31.2] (n=1444) |
| Costume                | 20.2 [20.1, 20.3] (n=925)  | 22.7 [22.7, 22.8] (n=910)  | 31.1 [31.0, 31.2] (n=943)  |
| Cuisine                | 20.3 [20.2, 20.4] (n=1011) | 22.8 [22.7, 22.8] (n=1002) | 31.2 [31.1, 31.3] (n=1036) |
| Cultural_Common_Sense  | 20.2 [20.1, 20.2] (n=1227) | 22.7 [22.7, 22.7] (n=1194) | 31.0 [31.0, 31.1] (n=1235) |
| Dance_and_Music        | 20.5 [20.4, 20.5] (n=1251) | 22.8 [22.7, 22.8] (n=1227) | 31.2 [31.1, 31.2] (n=1269) |
| Festivals              | 20.2 [20.1, 20.3] (n=1582) | 22.7 [22.7, 22.8] (n=1535) | 31.0 [31.0, 31.1] (n=1604) |
| History                | 20.1 [20.1, 20.1] (n=1819) | 22.6 [22.6, 22.7] (n=1735) | 31.0 [30.9, 31.0] (n=1800) |
| Language               | 20.1 [20.0, 20.1] (n=459)  | 22.7 [22.6, 22.7] (n=444)  | 31.0 [30.9, 31.1] (n=451)  |
| Medicine               | 20.2 [20.0, 20.4] (n=51)   | 22.8 [22.6, 23.0] (n=50)   | 30.8 [30.7, 31.1] (n=54)   |
| Nightlife              | 20.9 [20.0, 21.0] (n=25)   | 22.6 [22.4, 22.9] (n=19)   | 31.3 [31.1, 31.7] (n=31)   |
| Personalities          | 20.5 [20.4, 20.6] (n=708)  | 22.8 [22.8, 22.8] (n=697)  | 31.1 [31.1, 31.2] (n=736)  |
| Religion               | 20.1 [20.0, 20.1] (n=362)  | 22.7 [22.6, 22.7] (n=340)  | 31.0 [30.9, 31.1] (n=351)  |
| Rituals_and_Ceremonies | 20.2 [20.2, 20.3] (n=499)  | 22.8 [22.8, 22.9] (n=479)  | 31.1 [31.1, 31.2] (n=494)  |
| Sports                 | 20.3 [20.1, 20.5] (n=119)  | 22.8 [22.7, 22.9] (n=107)  | 31.1 [31.0, 31.3] (n=115)  |
| Tourism                | 20.1 [20.1, 20.1] (n=2852) | 22.6 [22.6, 22.7] (n=2698) | 30.9 [30.9, 31.0] (n=2833) |
| Transport              | 20.1 [19.9, 20.3] (n=46)   | 22.6 [22.4, 22.7] (n=40)   | 30.9 [30.7, 31.3] (n=47)   |

### By question type

Same file.

`l_star_cyc`:

| question type      | Llama-3.1-8B         | Qwen2.5-7B           | Gemma-2-9B           |
|:-------------------|:---------------------|:---------------------|:---------------------|
| Association        | 17 [17, 17] (n=3140) | 20 [20, 20] (n=2924) | 26 [26, 26] (n=3167) |
| Country Prediction | 16 [16, 16] (n=4703) | 20 [20, 20] (n=4751) | 26 [25, 26] (n=4771) |
| General Awareness  | 17 [17, 17] (n=2956) | 20 [20, 20] (n=2867) | 24 [24, 24] (n=2995) |
| State Prediction   | 17 [17, 17] (n=3514) | 20 [20, 20] (n=3295) | 27 [27, 27] (n=3510) |

`d_soft`:

| question type      | Llama-3.1-8B               | Qwen2.5-7B                 | Gemma-2-9B                 |
|:-------------------|:---------------------------|:---------------------------|:---------------------------|
| Association        | 20.0 [19.9, 20.0] (n=3140) | 22.5 [22.4, 22.5] (n=2924) | 31.1 [31.1, 31.1] (n=3167) |
| Country Prediction | 20.3 [20.3, 20.3] (n=4703) | 22.9 [22.9, 22.9] (n=4751) | 31.1 [31.1, 31.2] (n=4771) |
| General Awareness  | 20.6 [20.6, 20.7] (n=2956) | 22.6 [22.6, 22.6] (n=2867) | 31.1 [31.0, 31.1] (n=2995) |
| State Prediction   | 20.0 [19.9, 20.0] (n=3514) | 22.4 [22.4, 22.4] (n=3295) | 30.9 [30.9, 31.0] (n=3510) |

For `d_soft`, the medians differ by at most about one layer across attributes and across question types. For `l_star_cyc`, Llama and Qwen have the same median in every attribute and almost every question type. Gemma's question-type medians range from 24 (General Awareness) to 27 (State Prediction).

## 4. Frequency (H1 and H2)

All fits are on questions correct under the rotation average with a defined depth and an entity frequency, with the controls in [4]. The mixed model with a random state intercept did not converge cleanly in any fit (singular random-effect covariance). Following [4], the reported estimator is OLS with standard errors clustered by state. Both estimators' statuses are in the `mixed_status` column.

### H1, entity frequency

Logit lens, primary frequency measure `log_freq` (`results/gpu_stats/PRELIMINARY_regression.csv`, `term` = `z_freq`, `freq_measure` = `raw`). "beta_std" is depth SDs per SD of frequency. "inside +/-0.10" is the `equivalent_null` column (90% CI of beta_std within the SESOI).

| model        | metric     |     n |   beta, layers per SD | 95% CI, layers   |   beta_std | 90% CI, beta_std   | p (Holm)   | inside +/-0.10   |
|:-------------|:-----------|------:|----------------------:|:-----------------|-----------:|:-------------------|:-----------|:-----------------|
| Llama-3.1-8B | l_star_cyc | 14313 |                -0.116 | -0.172 to -0.059 |     -0.046 | -0.065 to -0.027   | <0.001     | yes              |
| Llama-3.1-8B | d_soft     | 14313 |                -0.193 | -0.260 to -0.127 |     -0.198 | -0.255 to -0.140   | <0.001     | no               |
| Qwen2.5-7B   | l_star_cyc | 13837 |                -0.008 | -0.055 to 0.038  |     -0.004 | -0.022 to 0.014    | 0.725      | yes              |
| Qwen2.5-7B   | d_soft     | 13837 |                -0.076 | -0.105 to -0.047 |     -0.128 | -0.169 to -0.087   | <0.001     | no               |
| Gemma-2-9B   | l_star_cyc | 14443 |                 0.1   | 0.004 to 0.197   |      0.031 | 0.006 to 0.056     | 0.042      | yes              |
| Gemma-2-9B   | d_soft     | 14443 |                -0.192 | -0.261 to -0.123 |     -0.224 | -0.291 to -0.156   | <0.001     | no               |

On the primary metric `l_star_cyc` the three models disagree:

- Llama: significantly negative (earlier for more frequent entities), beta_std -0.046.
- Qwen: not significant.
- Gemma: significantly positive, beta_std 0.031, Holm p = 0.042.

All three 90% CIs lie inside +/-0.10. Under [6] this meets the Null criterion (at least two models inside the bounds). It also meets the Opposite/mixed criterion (significant coefficients with opposite signs). The plan does not say which category takes precedence. The Positive criterion is not met. The effects are small in layers: -0.12, -0.01 and +0.10 layers per SD.

On `d_soft` all three models are significantly negative (beta_std -0.198, -0.128, -0.224; Holm p < 0.001) and none is inside +/-0.10. On `d_soft` alone, this pattern would meet the Positive criterion. In layers these are -0.19, -0.08 and -0.19 per SD. `figures/frequency.png` plots mean `d_soft` against frequency deciles.

So the H1 outcome depends on which metric is primary, and the rule chose the less reliable one in Llama.

![frequency](figures/frequency.png)

*Mean `d_soft` by decile of length-adjusted entity frequency (`paper/figures/frequency.pdf`).*

Length-adjusted frequency, `freq_measure` = `lenadj`, same file:

| model        | metric     |     n |   beta, layers per SD | 95% CI, layers   |   beta_std | 90% CI, beta_std   | p (Holm)   | inside +/-0.10   |
|:-------------|:-----------|------:|----------------------:|:-----------------|-----------:|:-------------------|:-----------|:-----------------|
| Llama-3.1-8B | l_star_cyc | 14313 |                -0.095 | -0.142 to -0.048 |     -0.038 | -0.053 to -0.022   | <0.001     | yes              |
| Llama-3.1-8B | d_soft     | 14313 |                -0.159 | -0.214 to -0.104 |     -0.162 | -0.209 to -0.115   | <0.001     | no               |
| Qwen2.5-7B   | l_star_cyc | 13837 |                -0.007 | -0.045 to 0.031  |     -0.003 | -0.018 to 0.012    | 0.725      | yes              |
| Qwen2.5-7B   | d_soft     | 13837 |                -0.063 | -0.087 to -0.039 |     -0.105 | -0.139 to -0.071   | <0.001     | no               |
| Gemma-2-9B   | l_star_cyc | 14443 |                 0.082 | 0.003 to 0.162   |      0.025 | 0.005 to 0.046     | 0.042      | yes              |
| Gemma-2-9B   | d_soft     | 14443 |                -0.158 | -0.214 to -0.101 |     -0.184 | -0.240 to -0.128   | <0.001     | no               |

Wikipedia pageviews as the frequency measure [7], on questions whose entity has an English Wikipedia article. The model and controls are the same, with `log1p(wiki_pageviews_en)` in place of `log_freq` (`results/gpu_extra/frequency_pageviews.csv`, `estimator` = `ols_cluster_state`):

| model        | metric     |    n |   beta, layers per SD |   beta_std | 90% CI, beta_std   | p (Holm)   | inside +/-0.10   |
|:-------------|:-----------|-----:|----------------------:|-----------:|:-------------------|:-----------|:-----------------|
| Llama-3.1-8B | l_star_cyc | 6975 |                -0.139 |     -0.059 | -0.077 to -0.041   | <0.001     | yes              |
| Llama-3.1-8B | d_soft     | 6975 |                -0.198 |     -0.21  | -0.256 to -0.163   | <0.001     | no               |
| Qwen2.5-7B   | l_star_cyc | 6743 |                -0.055 |     -0.026 | -0.046 to -0.007   | 0.027      | yes              |
| Qwen2.5-7B   | d_soft     | 6743 |                -0.099 |     -0.171 | -0.202 to -0.141   | <0.001     | no               |
| Gemma-2-9B   | l_star_cyc | 7013 |                 0.037 |      0.012 | -0.008 to 0.032    | 0.313      | yes              |
| Gemma-2-9B   | d_soft     | 7013 |                -0.173 |     -0.211 | -0.252 to -0.170   | <0.001     | no               |

With pageviews, `d_soft` is significantly negative in all three models, as in the main analysis. On `l_star_cyc`, Llama stays significantly negative, Qwen becomes significantly negative (Holm p = 0.027), and Gemma is no longer significant (p = 0.313). All three `l_star_cyc` CIs stay inside +/-0.10.

### H2, state frequency

Logit lens. p-values are from the state-label permutation test, 1,000 permutations, Holm across the five metrics [5] (`results/gpu_stats/PRELIMINARY_state_permutation.csv`). The equivalence CI is from the regression (`results/gpu_stats/PRELIMINARY_regression.csv`, `term` = `z_state_logfreq`).

| model        | metric     |   beta (d per SD) | null 95% range    | p (permutation)   |   p (Holm) | 90% CI, beta_std   | inside +/-0.10   |
|:-------------|:-----------|------------------:|:------------------|:------------------|-----------:|:-------------------|:-----------------|
| Llama-3.1-8B | l_star_cyc |           -0.0032 | -0.0017 to 0.0016 | <0.001            |      0.005 | -0.055 to -0.025   | yes              |
| Llama-3.1-8B | d_soft     |           -0.0017 | -0.0017 to 0.0017 | 0.066             |      0.198 | -0.122 to 0.014    | no               |
| Qwen2.5-7B   | l_star_cyc |           -0.0014 | -0.0017 to 0.0017 | 0.134             |      0.268 | -0.034 to -0.002   | yes              |
| Qwen2.5-7B   | d_soft     |           -0.0007 | -0.0010 to 0.0010 | 0.166             |      0.268 | -0.072 to 0.003    | yes              |
| Gemma-2-9B   | l_star_cyc |            0.0031 | -0.0026 to 0.0028 | 0.025             |      0.075 | -0.002 to 0.081    | yes              |
| Gemma-2-9B   | d_soft     |           -0.0025 | -0.0017 to 0.0017 | 0.002             |      0.008 | -0.210 to -0.036   | no               |

On `l_star_cyc` only Llama is significant: negative, with a 90% CI inside +/-0.10. All three models are inside +/-0.10 and the Positive criterion is not met, so H2 on the primary metric is Null under [6]. On `d_soft`, only Gemma is significant after Holm (negative) and only Qwen is inside the bounds. That pattern is Inconclusive.

### Tuned lens readout

Same analyses on the tuned lens (`results/gpu_stats_tuned/PRELIMINARY_regression.csv` and `PRELIMINARY_state_permutation.csv`).

Entity frequency (H1), `freq_measure` = `raw`:

| model        | metric     |     n |   beta, layers per SD | 95% CI, layers   |   beta_std | 90% CI, beta_std   | p (Holm)   | inside +/-0.10   |
|:-------------|:-----------|------:|----------------------:|:-----------------|-----------:|:-------------------|:-----------|:-----------------|
| Llama-3.1-8B | l_star_cyc | 14313 |                -0.126 | -0.186 to -0.067 |     -0.05  | -0.070 to -0.031   | <0.001     | yes              |
| Llama-3.1-8B | d_soft     | 14313 |                -0.209 | -0.277 to -0.141 |     -0.203 | -0.258 to -0.147   | <0.001     | no               |
| Qwen2.5-7B   | l_star_cyc | 13837 |                 0.002 | -0.047 to 0.050  |      0.001 | -0.019 to 0.020    | 0.943      | yes              |
| Qwen2.5-7B   | d_soft     | 13837 |                -0.078 | -0.106 to -0.049 |     -0.147 | -0.193 to -0.102   | <0.001     | no               |
| Gemma-2-9B   | l_star_cyc | 14443 |                -0.147 | -0.243 to -0.051 |     -0.048 | -0.075 to -0.022   | 0.003      | yes              |
| Gemma-2-9B   | d_soft     | 14443 |                -0.144 | -0.188 to -0.100 |     -0.148 | -0.186 to -0.110   | <0.001     | no               |

On the tuned lens, `l_star_cyc` is significantly negative in Llama and Gemma and not significant in Qwen, with no model significant in the opposite direction. That is the Positive pattern in [6], with all three 90% CIs inside +/-0.10. The sign for Gemma differs from the logit lens, where it was significantly positive. `d_soft` is significantly negative in all three models, as on the logit lens. The tuned lens is a secondary readout [1], so these results do not change the H1 decision. They show that the `l_star_cyc` result in Gemma depends on the readout.

State frequency (H2), permutation test:

| model        | metric     |   beta (d per SD) | p (permutation)   |   p (Holm) |
|:-------------|:-----------|------------------:|:------------------|-----------:|
| Llama-3.1-8B | l_star_cyc |           -0.0037 | <0.001            |      0.005 |
| Llama-3.1-8B | d_soft     |           -0.0018 | 0.045             |      0.135 |
| Qwen2.5-7B   | l_star_cyc |           -0.0011 | 0.275             |      0.38  |
| Qwen2.5-7B   | d_soft     |           -0.0007 | 0.190             |      0.38  |
| Gemma-2-9B   | l_star_cyc |            0.0003 | 0.806             |      1     |
| Gemma-2-9B   | d_soft     |           -0.0008 | 0.150             |      0.492 |

On the tuned lens only Llama's `l_star_cyc` is significant after Holm. On the logit lens Gemma's `d_soft` was also significant after Holm (p = 0.008). On the tuned lens it is not (p = 0.492).

## 5. Lens versus patching (H3)

Spearman correlation between patching depth (`patch_l50`, the first layer where recovery >= 0.5) and lens depth on valid patched questions [5]. Bootstrap 95% CI, 2,000 resamples (`config/run.yaml` `stats.n_boot`; `results/gpu_extra/h3_patching_vs_lens.csv`). Depths are fractions of L. The registered test uses `d_soft`. `l_star_cyc` is shown because it is the primary metric.

| model        | lens metric         |   n |   Spearman | 95% CI (bootstrap)   |     p |   median patching depth (l/L) |   median lens depth (l/L) |
|:-------------|:--------------------|----:|-----------:|:---------------------|------:|------------------------------:|--------------------------:|
| Llama-3.1-8B | d_soft (registered) | 804 |     -0.029 | -0.107 to 0.041      | 0.407 |                         0.562 |                     0.622 |
| Llama-3.1-8B | l_star_cyc          | 791 |     -0.059 | -0.126 to 0.011      | 0.095 |                         0.562 |                     0.531 |
| Qwen2.5-7B   | d_soft (registered) | 711 |     -0.07  | -0.140 to 0.001      | 0.062 |                         0.75  |                     0.8   |
| Qwen2.5-7B   | l_star_cyc          | 699 |     -0.03  | -0.094 to 0.042      | 0.433 |                         0.75  |                     0.714 |
| Gemma-2-9B   | d_soft (registered) | 660 |      0.064 | -0.012 to 0.141      | 0.101 |                         0.619 |                     0.737 |
| Gemma-2-9B   | l_star_cyc          | 648 |      0.041 | -0.032 to 0.119      | 0.292 |                         0.619 |                     0.619 |

![patching](figures/patching.png)

*Median recovery by patched layer, valid questions (`paper/figures/patching.pdf`).*

No correlation is significant, and the CIs exclude correlations above about 0.14 in every model. H3 (a positive correlation) is not supported in any model. Median patching depth is earlier than median `d_soft` in all three models. `figures/patching.png` shows median recovery by layer.

## 6. Patching validity

Not pre-registered. Requested after the run.

A patched question is valid if the clean answer is correct and the corruption moves the logit difference by at least 1 logit [5]. Counts (`results/gpu_extra/patch_validity_breakdown.csv`):

| model        |   patched |   valid |   invalid |   clean answer wrong |   clean correct, effect < 1 logit |
|:-------------|----------:|--------:|----------:|---------------------:|----------------------------------:|
| Llama-3.1-8B |      1200 |     804 |       396 |                  284 |                               112 |
| Qwen2.5-7B   |      1200 |     711 |       489 |                  360 |                               129 |
| Gemma-2-9B   |      1200 |     660 |       540 |                  315 |                               225 |

The patching sample itself does not cover the analysis set evenly. By design (`run/patch.py`), it excludes Country Prediction and stems that name a state, because an entity swap cannot change those answers. It is stratified by attribute and frequency tier with equal quotas. Of the 1,200 questions, 783 (65%) are State Prediction, 350 (29%) Association and 67 (6%) General Awareness. In the 14,313 questions of Llama's frequency analysis (question-type table in section 3) the shares are 33% Country Prediction, 25% State Prediction, 22% Association and 21% General Awareness.

Share invalid (invalid / n) by level (`results/gpu_extra/patch_validity_breakdown.csv`):

| variable                      | level             | Llama-3.1-8B   | Qwen2.5-7B     | Gemma-2-9B     |
|:------------------------------|:------------------|:---------------|:---------------|:---------------|
| answer under rotation average | correct           | 0.16 (149/940) | 0.20 (177/876) | 0.31 (286/934) |
| answer under rotation average | wrong             | 0.95 (247/260) | 0.96 (312/324) | 0.95 (254/266) |
| tier                          | high              | 0.27 (160/602) | 0.36 (215/602) | 0.40 (239/602) |
| tier                          | low               | 0.39 (236/598) | 0.46 (274/598) | 0.50 (301/598) |
| question type                 | Association       | 0.38 (134/350) | 0.47 (166/350) | 0.56 (197/350) |
| question type                 | General Awareness | 0.37 (25/67)   | 0.27 (18/67)   | 0.51 (34/67)   |
| question type                 | State Prediction  | 0.30 (237/783) | 0.39 (305/783) | 0.39 (309/783) |

By attribute:

| attribute              | Llama-3.1-8B   | Qwen2.5-7B   | Gemma-2-9B   |
|:-----------------------|:---------------|:-------------|:-------------|
| Art                    | 0.35 (33/94)   | 0.47 (44/94) | 0.50 (47/94) |
| Costume                | 0.32 (30/94)   | 0.38 (36/94) | 0.43 (40/94) |
| Cuisine                | 0.37 (35/94)   | 0.41 (39/94) | 0.53 (50/94) |
| Cultural_Common_Sense  | 0.31 (29/94)   | 0.37 (35/94) | 0.41 (39/94) |
| Dance_and_Music        | 0.50 (47/94)   | 0.53 (50/94) | 0.64 (60/94) |
| Festivals              | 0.38 (35/93)   | 0.39 (36/93) | 0.44 (41/93) |
| History                | 0.27 (25/92)   | 0.27 (25/92) | 0.30 (28/92) |
| Language               | 0.26 (24/92)   | 0.35 (32/92) | 0.40 (37/92) |
| Medicine               | 0.46 (12/26)   | 0.50 (13/26) | 0.77 (20/26) |
| Nightlife              | 0.40 (6/15)    | 0.53 (8/15)  | 0.40 (6/15)  |
| Personalities          | 0.36 (33/92)   | 0.43 (40/92) | 0.49 (45/92) |
| Religion               | 0.27 (25/92)   | 0.43 (40/92) | 0.42 (39/92) |
| Rituals_and_Ceremonies | 0.37 (34/92)   | 0.49 (45/92) | 0.49 (45/92) |
| Sports                 | 0.27 (12/44)   | 0.52 (23/44) | 0.36 (16/44) |
| Tourism                | 0.17 (16/92)   | 0.25 (23/92) | 0.29 (27/92) |

By state (36 states, 6 to 57 questions each):

| model        | lowest invalid share     | highest                                               |   states with invalid share >= 0.5 |
|:-------------|:-------------------------|:------------------------------------------------------|-----------------------------------:|
| Llama-3.1-8B | 0.07 (Maharashtra, n=57) | 0.68 (Dadra_and_Nagar_Haveli_and_Daman_and_Diu, n=28) |                                  6 |
| Qwen2.5-7B   | 0.00 (Meghalaya, n=6)    | 0.89 (Dadra_and_Nagar_Haveli_and_Daman_and_Diu, n=28) |                                 11 |
| Gemma-2-9B   | 0.11 (Maharashtra, n=57) | 0.83 (Lakshadweep, n=12)                              |                                 17 |

Tests: a chi-square statistic of the invalid-by-level table, with the p-value from a permutation test (validity labels shuffled across questions, 10,000 permutations). The permutation p is used because many state cells are small. Holm correction is applied within each model and row set. Cramer's V is the effect size. With 36 states, chi-square has 35 degrees of freedom. Under no association its expected value is about 35, which alone gives a V of about 0.20 at these sample sizes. The state V values should be read against that baseline.

Among questions whose clean answer is correct, so that invalid means effect < 1 logit (`results/gpu_extra/patch_validity_tests.csv`, `subset` = `clean correct`):

| model        | variable                      |   n |   invalid |   chi-square |   df | p (permutation)   | p (Holm)   |   Cramer's V |
|:-------------|:------------------------------|----:|----------:|-------------:|-----:|:------------------|:-----------|-------------:|
| Llama-3.1-8B | state                         | 916 |       112 |         65.4 |   35 | 0.001             | 0.004      |         0.27 |
| Llama-3.1-8B | attribute                     | 916 |       112 |         20.4 |   14 | 0.121             | 0.133      |         0.15 |
| Llama-3.1-8B | question_type                 | 916 |       112 |         23.3 |    2 | <0.001            | <0.001     |         0.16 |
| Llama-3.1-8B | tier                          | 916 |       112 |          3.5 |    1 | 0.067             | 0.133      |         0.06 |
| Llama-3.1-8B | answer under rotation average | 916 |       112 |         21.5 |    1 | <0.001            | 0.001      |         0.15 |
| Qwen2.5-7B   | state                         | 840 |       129 |         79.4 |   35 | <0.001            | <0.001     |         0.31 |
| Qwen2.5-7B   | attribute                     | 840 |       129 |         16.7 |   14 | 0.271             | 0.543      |         0.14 |
| Qwen2.5-7B   | question_type                 | 840 |       129 |          5.8 |    2 | 0.052             | 0.157      |         0.08 |
| Qwen2.5-7B   | tier                          | 840 |       129 |          1   |    1 | 0.331             | 0.543      |         0.03 |
| Qwen2.5-7B   | answer under rotation average | 840 |       129 |          6.9 |    1 | 0.014             | 0.056      |         0.09 |
| Gemma-2-9B   | state                         | 885 |       225 |         82.7 |   35 | <0.001            | <0.001     |         0.31 |
| Gemma-2-9B   | attribute                     | 885 |       225 |         26.4 |   14 | 0.023             | 0.047      |         0.17 |
| Gemma-2-9B   | question_type                 | 885 |       225 |         32   |    2 | <0.001            | <0.001     |         0.19 |
| Gemma-2-9B   | tier                          | 885 |       225 |          3.3 |    1 | 0.079             | 0.079      |         0.06 |
| Gemma-2-9B   | answer under rotation average | 885 |       225 |         28.8 |    1 | <0.001            | <0.001     |         0.18 |

All 1,200 questions (`subset` = `all`). Here invalidity largely follows from the model being wrong, because a wrong clean answer is invalid by definition:

| model        | variable                      |    n |   invalid |   chi-square |   df | p (permutation)   | p (Holm)   |   Cramer's V |
|:-------------|:------------------------------|-----:|----------:|-------------:|-----:|:------------------|:-----------|-------------:|
| Llama-3.1-8B | state                         | 1200 |       396 |        113.8 |   35 | <0.001            | <0.001     |         0.31 |
| Llama-3.1-8B | attribute                     | 1200 |       396 |         33.4 |   14 | 0.002             | 0.005      |         0.17 |
| Llama-3.1-8B | question_type                 | 1200 |       396 |          7.6 |    2 | 0.020             | 0.020      |         0.08 |
| Llama-3.1-8B | tier                          | 1200 |       396 |         22.5 |    1 | <0.001            | <0.001     |         0.14 |
| Llama-3.1-8B | answer under rotation average | 1200 |       396 |        577.1 |    1 | <0.001            | <0.001     |         0.69 |
| Qwen2.5-7B   | state                         | 1200 |       489 |        135.6 |   35 | <0.001            | <0.001     |         0.34 |
| Qwen2.5-7B   | attribute                     | 1200 |       489 |         33.6 |   14 | 0.002             | 0.004      |         0.17 |
| Qwen2.5-7B   | question_type                 | 1200 |       489 |         12.9 |    2 | 0.002             | 0.004      |         0.1  |
| Qwen2.5-7B   | tier                          | 1200 |       489 |         12.7 |    1 | <0.001            | 0.001      |         0.1  |
| Qwen2.5-7B   | answer under rotation average | 1200 |       489 |        567.2 |    1 | <0.001            | <0.001     |         0.69 |
| Gemma-2-9B   | state                         | 1200 |       540 |        124.1 |   35 | <0.001            | <0.001     |         0.32 |
| Gemma-2-9B   | attribute                     | 1200 |       540 |         49.1 |   14 | <0.001            | <0.001     |         0.2  |
| Gemma-2-9B   | question_type                 | 1200 |       540 |         28.6 |    2 | <0.001            | <0.001     |         0.15 |
| Gemma-2-9B   | tier                          | 1200 |       540 |         13.7 |    1 | <0.001            | <0.001     |         0.11 |
| Gemma-2-9B   | answer under rotation average | 1200 |       540 |        352   |    1 | <0.001            | <0.001     |         0.54 |

Lens depth of valid against invalid questions, among questions correct under the rotation average. P(valid > invalid) is the Mann-Whitney probability that a valid question has the larger depth (`results/gpu_extra/patch_validity_lens_depth.csv`):

| model        | lens metric   |   n valid |   n invalid |   median valid (l/L) |   median invalid (l/L) |   P(valid > invalid) | Mann-Whitney p   |
|:-------------|:--------------|----------:|------------:|---------------------:|-----------------------:|---------------------:|:-----------------|
| Llama-3.1-8B | d_soft        |       791 |         149 |                0.622 |                  0.656 |                 0.3  | <0.001           |
| Llama-3.1-8B | l_star_cyc    |       791 |         149 |                0.531 |                  0.531 |                 0.35 | <0.001           |
| Qwen2.5-7B   | d_soft        |       699 |         177 |                0.801 |                  0.811 |                 0.36 | <0.001           |
| Qwen2.5-7B   | l_star_cyc    |       699 |         177 |                0.714 |                  0.714 |                 0.37 | <0.001           |
| Gemma-2-9B   | d_soft        |       648 |         286 |                0.737 |                  0.746 |                 0.41 | <0.001           |
| Gemma-2-9B   | l_star_cyc    |       648 |         286 |                0.619 |                  0.619 |                 0.45 | 0.006            |

### Is the valid subset biased?

Yes.

- The 95% to 96% invalid rate among questions the model gets wrong under the rotation average is mostly the definition of validity.
- Among questions with a correct clean answer, invalidity is associated with state in all three models (Holm p <= 0.004, V 0.27 to 0.31 against a no-association baseline near 0.20). It is associated with question type in Llama and Gemma, and with attribute in Gemma only.
- Frequency tier is not associated with invalidity once the clean answer is correct (Holm p 0.079 to 0.543).
- Valid questions have earlier lens depth than invalid ones in all three models. By `d_soft` the differences in medians are 0.03, 0.01 and 0.01 of L.

What this means for H3:

- The lens-versus-patching comparison covers a subset that leans toward earlier-crystallising questions and some states over others, inside a sample that already excludes Country Prediction.
- A restricted range of lens depth can push a Spearman correlation toward zero. The null H3 result describes the valid subset. It is weak evidence about lens-patching agreement on the full question set.

## 7. Limitations

- The primary metric has low split-half reliability (0.45 Qwen, 0.26 Gemma) and a negative half-split correlation in Llama. Low reliability pushes any association toward zero, so the equivalence results on `l_star_cyc` are weak evidence of no effect.
- `l_star_cyc` takes few distinct values. In Llama and Qwen the interquartile range is one layer, and every state has the same median. Breakdowns by state, attribute and question type on this metric have almost no room to vary.
- `d_soft` is more reliable in Llama (0.75) but not in Qwen (0.34) or Gemma (0.12). Its across-question spread is about one layer (SD 0.98, 0.59 and 0.86 layers; `results/gpu_stats/PRELIMINARY_descriptives.csv`).
- Several metrics have negative half-split correlations: `d_margin` and `l_star_cal_mean` in all three models, `l_star_cyc` in Llama. The halves are `cyc0+cyc2` against `cyc1+cyc3`, which place the gold answer at different letters. The cause has not been examined.
- Agreement between the original and permuted option orders is weak (Spearman 0.12 to 0.40), so single-order depth estimates depend heavily on option order.
- The mixed model never converged cleanly, so every reported estimate is OLS with state-clustered errors.
- Frequency effects are small in absolute terms: at most 0.21 layers per SD of frequency on `l_star_cyc` or `d_soft`, on either readout.
- The patching sample excludes Country Prediction and is not proportional to the analysis set. After validity filtering, the H3 sample differs from the patching sample by state, question type and lens depth (section 6).
- H3, the pageviews analysis and the attribute and question-type breakdowns were coded after the run (`analysis/robustness.py`), to the specification in [5] and [7]. The patching validity analysis is not in the plan.
- Batch size 64 differs from the configured per-model batch sizes. This affects rounding only and is not expected to move any reported number. It was not checked on these GPU outputs.

## 8. Open questions

1. H1 on `l_star_cyc` meets both the Null and the Opposite/mixed criteria in [6]. Which category do we report? Should `d_soft`, where all three models show a significant negative effect, be presented with equal weight? Changing the primary metric after seeing results would need a dated entry in Deviations.
2. Why are some half-split correlations negative (`d_margin`, `l_star_cal_mean`, and `l_star_cyc` in Llama)? Is that a letter-position artefact of the `cyc0+cyc2` against `cyc1+cyc3` split, and does it call the primary-metric decision into question?
3. Should the patching comparison be extended so its valid set is less selected, for example more questions per state or a sensitivity run at a lower `min_effect`? Either would be a deviation.
4. Should H3 also be reported on the tuned-lens depth, given that the tuned lens fits the final output much better at middle layers (section 1)?
5. Does `l_star_cyc`'s concentration on one or two layers make it unsuitable for per-question association tests, whatever its reliability?
