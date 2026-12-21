# Phase 3 feature comparison

F0 reproduction: **reproduced_saved_B2**.

Frozen B2: 3,200 source paths, 1,616 normal training rows; 570 validation source paths, 855 trials. Same folds, C grid, original grayscale quality calibration and retake policy. No official evaluation scoring.

Results are exploratory development comparisons: B2 was chosen using earlier development results. No independent test claim or verified biometric subject independence. Validation ROC/trade-offs are descriptive; the SVM threshold remains zero.

Compare APCER and BPCER jointly with ACER, paired component intervals and resource costs. This report does not automatically declare a winner. Bootstrap: 1,000 paired component resamples, seed42, conditional on fitted models; excludes training-seed uncertainty.

Latency excludes disk I/O and physical acquisition delay; no warmup. Instrumentation adds small overhead versus Phase 2. Fresh-process peak RAM includes feature preparation, solver and plotting; model size includes configuration metadata. Kaggle mirror license remains Unknown (informational).

Completed configurations: F0, F1, F2, F3. See feature_metrics_comparison.csv, feature_resources_comparison.csv, feature_latency_comparison.csv, feature_auc_comparison.csv and per-configuration artifacts for exact values.
