# IPA Research Extension: Quality-Aware Selfie Retakes

Individual research contribution by **M Farhat Mehdi**, extending the joint IPA course project with **Shayan Humayun**: *Does one selfie retake improve phone-screen replay detection?*

The repository root preserves the teammate's existing implementation, project plan, presentations and outputs. This folder adds the completed research extension in isolation. Shared baseline utilities are included as dependencies with their existing attribution; their presence here does not claim sole authorship. New work covers dataset auditing and historical tracing, a corrected protocol, data scaling, feature and CNN comparisons, and image-quality-driven retake policies. This is a course research extension, not evidence of an independently validated production system or an official MIMER deliverable.

## Verified results

Values below come from saved experimental CSVs, rather than the earlier supplied reference values. [Verification evidence](documentation/RESULTS_VERIFICATION.json) records exact files, row selectors, full precision values and checks against saved class counts.

| Completed phase / configuration | Balanced accuracy | Retake rate |
| --- | ---: | ---: |
| 1: Corrected baseline, B / block_normal | 72.15% | 69.47% |
| 2: Dataset scaling, B2 | 76.24% | 70.88% |
| 3: Color LBP, F1 | 83.44% | 70.88% |
| 4: Lightweight CNN, primary seed 42 | 51.43% | 70.88% |
| 5–6: Intelligent retake, R4_B70 | 84.81% | 71.81% |
| 5–6: Reduced retakes, R4_B50 | 82.53% | 47.49% |

Corrected baseline to R4_B70 improves balanced accuracy by **12.66 percentage points**. R4_B50 reduces retakes by **23.39 percentage points** (about **33.00% relatively**) against the original Color LBP quality gate at 70.88%, with a **0.91-point** balanced-accuracy reduction. R4_B70 improves on Color LBP by **1.36 points**, while requesting slightly more retakes. The always-retake comparator R1 reaches **85.09%** at **100%** retakes; 84.81% is therefore not the highest accuracy among every comparator.

Scaling B0/B1/B2/B3 achieves 72.15% / 74.64% / 76.24% / 75.36% with one optional retake. Feature configurations F0/F1/F2/F3 achieve 76.24% / 83.44% / 64.52% / 72.23%; F2 is HOG and F3 combines grayscale LBP and HOG. CNN seeds 42/43/44 achieve 51.43% / 52.99% / 69.38%, respectively. These unfavorable CNN results are retained. Historical Experiment A and corrected B have different holdout populations and must not be interpreted as a controlled accuracy improvement between protocols; both are preserved in Phase 1 tables.

## Methodology and data

The experiments use the attached **LCC-FASD Kaggle mirror `faber24/lcc-fasd`**. The recorded mirror license is **Unknown**; dataset access does not establish redistribution permission. No facial images, per-person manifests, pixel hashes or trained weights are distributed here. See [artifact restrictions](documentation/ARTIFACT_REVIEW.md).

Phase 1 traces the historical selected data and fitted baselines, audits exact-pixel duplicates and filename identity information, and compares historical A with corrected B. Corrected grouping connects known filename IDs and exact duplicates transitively using training/development pools. It does not establish real biometric independence. Official evaluation images are inspected only as recorded in the audit; they are not scored or used to select the corrected training/development boundary.

Corrected B retains **800 training source paths**, **570 validation source paths**, **1,200 training trials** and **855 validation trials**. The common later validation set has **456 genuine** and **399 spoof trials** across normal light, dim light and mild blur. Phase 2 expands training through predefined nested levels; B2 uses **3,200 source paths** and **1,616 normal-condition classifier samples**. Pre-cropped inputs and simulated degradations/retakes support controlled comparisons rather than a prospective human recapture study.

Phase 3 compares grayscale spatial LBP, YCbCr Color LBP, HOG and concatenated LBP/HOG with training-fold scaling and component cross-validation. Phase 4 compares the frozen LBP references with a small CNN, no external pretraining or augmentation, predefined seeds, inner early stopping, fresh fold refits and training-only threshold calibration. CPU batch-one latency, memory, model size and training time are recorded; GPU training is separated from CPU benchmarking.

Phases 5–6 retain the Color LBP classifier and compare brightness, Laplacian sharpness, contrast, exposure fractions and Tenengrad quality measures. A predefined training-side policy search combines quality and classifier confidence with retake budgets. Policies are frozen before development evaluation. Conservative inconclusive accounting, class-specific errors, paired component uncertainty and computational reports accompany the accuracy/retake tradeoff.

Balanced accuracy is the mean class recall, or `100 − ACER` for binary decisions; `ACER = (APCER + BPCER) / 2`. Report class-specific APCER and BPCER alongside accuracy. Repeated development-set inspection and B2/F1 selection make these results exploratory. Paired component bootstrap intervals condition on fitted models and do not prove population or training-seed certainty.

## Contents and reproduction

```text
IPA_Research_Extension/
├── notebooks/                 # Five privacy-sanitized Kaggle notebooks
├── src/                       # Extension modules and shared baseline dependencies
├── tests/                     # Existing software regression tests
├── tools/                     # Notebook builders and software validators
├── documentation/             # Methodology, evidence, attribution and omissions
├── protocols/                 # Aggregate corrected protocol; private CSVs omitted
├── phase2/, phase3/, phase4/, phase56/  # Configurations and prior validation reports
├── results/
│   ├── phase1/                # Historical/corrected baseline and audit summary
│   ├── phase2/                # Scaling comparisons
│   ├── phase3/                # Feature comparisons
│   ├── phase4/                # CNN comparisons and training histories
│   └── phase56/               # Quality and retake policy comparisons
├── main.py
├── requirements.txt
└── .gitignore
```

[Reproduction instructions](documentation/REPRODUCING.md) explain dependencies, notebook settings and the private metadata overlay needed for exact reruns. Saved aggregate results can be inspected without dataset access or training. [Archive inventory](documentation/ARCHIVE_INVENTORY.json) records all eight located ZIPs, versions and hashes. Earlier `IPA_Results.zip` and `(1)` contain audit/environment exports but no completed metrics; completed Phase 1 results are in `(2)`. The two scaling ZIPs are byte-identical and retained under distinct archive-origin folders for traceability.

## Attribution, AI assistance and limitations

The original prototype and joint project context belong to the existing contributors. This extension records M Farhat Mehdi's individual experimental investigation and engineering work; [code provenance](documentation/CODE_PROVENANCE.json) distinguishes shared modules from newly added files. No new license is imposed over the teammate's work or dataset artifacts.

AI coding assistance supported implementation, notebook construction, documentation, debugging and publication preparation. Experimental numbers reported here come from saved outputs, with publication checks against those outputs; AI assistance is not independent scientific validation. The contributor remains responsible for review and interpretation.

Independent evaluation remains pending: an untouched authorized test set, verified subject/session separation, cross-dataset and device generalization, real paired human retakes, prospective security/usability testing, and independent reproduction. CPU measurements exclude camera, disk and human recapture delays and are environment-specific. Dataset rights remain unresolved. Prior software validation demonstrates the stated software checks, not independent confirmation of research claims. No further training or optimization was performed for publication.
