# Controlled Cross-Subject Evaluation of Lightweight Depth–Skeleton–Inertial Gated Fusion for Human Action Recognition on UTD-MHAD

Official code and reproducibility artifacts accompanying the manuscript:

> **Controlled cross-subject evaluation of lightweight depth–skeleton–inertial gated fusion for human action recognition on UTD-MHAD**  
> Entesar Hamed I. Eliwa¹,\* and Ahmed Omar²,\³,\*  
> ¹ Department of Mathematics and Statistics, College of Science, King Faisal University, Al-Ahsa 31982, Saudi Arabia (`eheliwa@kfu.edu.sa`)  
> ² Department of Computer Science, Faculty of Science, Minia University, El-Minia 61519, Egypt (`ahmed.omar@mu.edu.eg`)  
> ³ Artificial Intelligence Program, Faculty of Computers and Artificial Intelligence, Minia National University, El-Minia 61519, Egypt

## Overview

This repository provides the complete PyTorch training, ablation, cross-subject evaluation, statistical testing, perturbation-based reliance auditing, and benchmarking pipeline (`utd_mhad_multimodal_har_v7.ipynb`) together with the processed evaluation tables (`har_v7_results_bundle.zip`).

The pipeline adapts lightweight tri-modal encoding components (HOG depth descriptors with `AdaptiveAvgPool1d(92)`, Conv1D–LSTM skeleton and inertial branches, temporal attention pooling, and Tanh–Softmax gated fusion) to conduct a controlled, transparent empirical evaluation on the public **UTD-MHAD** benchmark.

## Repository Contents

- `utd_mhad_multimodal_har_v7.ipynb` — Complete end-to-end Kaggle/Jupyter notebook implementing:
  - Dataset completeness audit (861/864 valid triplets; discloses the 3 missing sequences: `a8_s1_t4`, `a23_s6_t4`, `a27_s8_t4`)
  - Keyframe resampling (`T = 32`), Otsu-segmented depth Shape + Motion HOG (`640` / `1,280` dims), hip-centering, spine-length scaling, 20-joint Kinect bone vectors (`19` anatomical edges + `1` zero root placeholder), and proportional IMU index alignment
  - Cumulative component ablation (`C0`–`C4`) and modality dropout sweep (`C5`, `p_drop ∈ {0.05, 0.10, 0.15, 0.25}`)
  - Leave-one-out (`LOO`) ablation around `C4` and consistent unimodal/bimodal/tri-modal ablation under unified hyperparameters
  - Post-hoc unimodal learning-rate sensitivity diagnostic (`lr ∈ {5.61e-5, 3e-4, 1e-3}`)
  - Full 8-fold leave-one-subject-out (`LOSO`) cross-validation (`6` train / `1` val / `1` test per seed; seeds `42, 43`)
  - Exact two-sided McNemar tests with Bonferroni and Holm–Bonferroni correction
  - Zero-out and cross-sample permutation reliance audits (first-seed 4-fold ensemble, `seed = 42`)
  - Preprocessing and CPU/GPU inference timing benchmarks
- `har_v7_results_bundle.zip` — Extracted CSV/JSON result tables and 300-DPI figures supporting all tables and figures in the manuscript.

## Dataset

This study uses **UTD-MHAD** (publicly available; no data files are redistributed here):
- Official page: <https://www.utdallas.edu/~kehtar/UTD-MHAD.html>
- Original citation: Chen, C., Jafari, R. & Kehtarnavaz, N. *UTD-MHAD: a multimodal dataset for human action recognition utilizing a depth camera and a wearable inertial sensor*. Proc. IEEE ICIP, 168–172 (2015).

Download and extract the `Depth`, `Skeleton`, and `Inertial` `.mat` archives into your local or Kaggle input directory, and set the dataset root path at the top of `utd_mhad_multimodal_har_v7.ipynb`.

## Key Results Summary

| Evaluation Setting | Protocol | Single-Model Acc (%) | Ensemble Acc (%) | Macro-F1 | Params (M) | FLOPs (M) |
|---|---|---|---|---|---|---|
| Baseline `C0` | Odd/Even (`n = 430`, 12 models) | 85.19 ± 4.20 | 92.33 | 0.9228 | — | — |
| Primary `C4` | Odd/Even (`n = 430`, 12 models) | 89.71 ± 2.06 | 96.05 | 0.9610 | 0.191 (single) | 8.428 (single) |
| Primary `C4` | 8-Fold LOSO (`n = 861`, 2 seeds/fold) | 94.37 (subj. SD 2.41) | 95.93 (subj. SD 2.31) | 0.9590 | 0.191 (single) | 8.428 (single) |

- **Measured CPU end-to-end latency (single `C4` model):** `31.08 ± 2.60 ms` preprocessing + `2.36 ms` inference = **`33.44 ms` (`29.9 sequences/s`)**.
- **GPU inference (NVIDIA Tesla T4, batch 1):** `1.95 ms` (`513.9 sequences/s`).
- **Exact single-model parameter breakdown:** `40,448` (Depth LSTM) + `56,512` (Skeleton Conv1D+LSTM) + `34,624` (Inertial Conv1D+LSTM) + `195` (3× Temporal Attention) + `37,635` (Gating MLP) + `21,531` (Recognition Head) = **`190,945` (`0.191 M`)**.

> **Methodological note:** Baseline RMSprop hyperparameters (`lr = 5.6115e-5`, `weight_decay = 1.0485e-4`, `hidden_size = 64`) were inherited from an earlier exploratory Optuna tuning run on the odd-subject development pool (`S1, S3, S5, S7`). Consequently, even test subjects (`S2, S4, S6, S8`) in odd/even hold-out are strictly disjoint from that pool, whereas 8-fold LOSO serves as a fixed-hyperparameter supplementary evaluation rather than fully nested CV.

## Verified Runtime Environment

All reported runs were executed on:
- OS: `Linux 6.18.55-x86_64`
- Python: `3.13.16`
- PyTorch: `2.11.0+cu130` (`CUDA 13.0`, `NVIDIA Tesla T4`)
- Key libraries: `numpy 2.1.3`, `pandas 2.3.3`, `scipy 1.16.3`, `opencv-python 4.14.0`, `scikit-learn 1.6.1`

## How to Reproduce

1. Attach the UTD-MHAD dataset (`Depth`, `Skeleton`, `Inertial`) in Kaggle or locally.
2. Open `utd_mhad_multimodal_har_v7.ipynb` and verify the input directory paths in Cell 2.
3. Run all cells sequentially. Note that the notebook sets `drop_last=(len(tr_idx) % batch_size == 1)` to prevent `BatchNorm1d` singleton-batch errors on `S2` in 8-fold LOSO.
4. All CSV tables, JSON diagnostics, and 300-DPI figures are saved automatically to the configured output directory.

## Ethics & License

This repository supports secondary computational analysis exclusively on the publicly available UTD-MHAD dataset; no new human-subject data were collected. Original dataset licensing and terms apply to UTD-MHAD itself.

## Citation

If you use this code or result tables, please cite our manuscript once published (and cite the original UTD-MHAD dataset paper [Chen et al., 2015]).
