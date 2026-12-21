# IPA Phase 3: handcrafted feature comparison

Import `IPA_Kaggle_Feature_Comparison.ipynb`, attach the same `faber24/lcc-fasd` dataset,
select CPU, and Run All. Two threads are set before numerical imports; F0, F1, F2 and F3
run sequentially in fresh processes. Internet is unnecessary when dependencies are installed.
No baseline or scaling file is overwritten. No authorization gate is present. The Kaggle
mirror license remains **Unknown**, an informational research limitation.

The only usual path adjustment is `DATASET_ROOT`. To verify the historical reference,
attach/extract the completed Phase 2 results and set `PHASE2_RESULTS_DIR` to the run folder
(containing `B2/`) or directly to `B2/`. A single extracted B2 run under `/kaggle/input` or
the existing `/kaggle/working/ipa_data_scaling/runs` is discovered automatically. Multiple
runs are ambiguous and require an explicit path. ZIP files are not automatically extracted,
and serialized historical models are not loaded. This avoids executing untrusted pickle data.

Download `/kaggle/working/IPA_Feature_Comparison_Results.zip`. Keep the workspace/cache
as Kaggle outputs to recover completed configurations. A kernel reset that removes all outputs
also removes recovery state. Matching checkpoints are checksum-verified and skipped; an
interrupted individual solver fit restarts. Incomplete attempt directories remain available.

## Frozen data and preprocessing

The exact existing `phase2/manifests/B2_training_sources.csv` supplies 3,200 paths
(972 genuine, 2,228 spoof), 78 filename/duplicate components, and 1,616 normal initial
classifier samples. The original B0 trials are generated through the unchanged original
shared seed-42 stream. Extra B2 training trials use the unchanged Phase 2 `extra_pairs`
routine, including ordering, uncapped ceil(n/2) sampling, odd/singleton handling, degradation
RNG consumption and JPEG quality 95. Extra retake transformations consume RNG draws even
though retakes do not fit the classifier. No training sources or feature parameters are
selected using Phase 3 validation outcomes.

The holdout remains exactly 570 source paths and 855 original paired trials in the original
order, with all three conditions and both image roles preserved. Exported JPEG hashes record
the realized validation inputs. Only training/development raw sources are used; official
evaluation scoring is disabled. Filename identity and decoded-pixel components enforce
separation; this is **not verified biometric subject independence**.

All configurations preserve `pre_cropped=True`: no Haar, YuNet, central crop or detector
change. Original grayscale conversion and interpolation to 128x128 are used for F0/F2/F3
and for **all quality assessment**. F1 separately resizes the BGR image using the same
size/interpolation rule, then converts to YCbCr; its color input is never reconstructed
from grayscale. OpenCV stores YCrCb and channel indices [0,2,1] explicitly give Y,Cb,Cr.

## Fixed feature definitions

| Configuration | Descriptor | Dimensions | Normalization before StandardScaler |
|---|---|---:|---|
| F0 | Original 3x3 grayscale spatial LBP, P=8, R=1, nri_uniform | 531 | Original per-cell L1 histograms, unchanged |
| F1 | Original spatial LBP separately on Y, Cb, Cr | 1,593 | Original cell histograms; each channel vector L2-normalized; concatenate / sqrt(3) |
| F2 | HOG, 9 orientations, 8x8 cells, 2x2 blocks | 8,100 | L2-Hys per block; transform_sqrt=False |
| F3 | F0 concatenated with F2 | 8,631 | Each descriptor L2-normalized; concatenate / sqrt(2) |

HOG dimensionality is 15x15 overlapping blocks x 2x2 cells x 9 orientations = 8,100.
Zero vectors stay zero during L2 normalization. HOG uses the installed scikit-image
implementation; its version is recorded. Parameters are fixed before validation. These
feature normalizations use no fitted data statistics.

Every model inherits the original StandardScaler + class-balanced LinearSVC pipeline,
max_iter=5000 and random_state=42. C candidates remain [0.001,0.005,0.02,0.1,1.0]. The
original component GroupKFold procedure selects C by mean inner-fold ACER and refits on
all normal outer-training samples. StandardScaler is fitted inside each training fold and
then on outer training for the final model. Exported folds, pairing rows and calibration
must be identical across F0-F3. No validation statistic fits a scaler or selects C.

Brightness/sharpness thresholds use the original percentile formula on **all B2 training
initial conditions**, independently of the classifier's normal-only fitting. Grayscale mean
brightness and Laplacian variance remain unchanged. The initial quality check, at most one
retake, and use of the retake classification even if it remains poor are preserved. The
decision threshold remains the original zero SVM threshold.

## Reference verification

The local project supplied for implementation contains the Phase 2 manifests and software
validation report, but **no completed Phase 2 metric CSV, model or results ZIP**. Consequently
the following supplied values are recorded as user-reported, not verified historical results:
ACER before 31.66%; ACER after 23.76%; balanced accuracy after 76.24%; APCER after 34.59%;
BPCER after 12.94%; retake latency approximately 9.52 ms; model approximately 18.4 KB.
Source/sample/validation counts are independently confirmed from frozen metadata.

`phase3/REFERENCE_VERIFICATION.json` records this distinction. At runtime F0 is checked
against the supplied rounded classification rates (0.011 percentage-point tolerance) and,
where provided, the saved B2 condition-wise confusion counts. Available per-trial
predictions/retakes, CV membership, source pairing and calibration are also compared.
Saved latency and model size are reported separately: instrumentation, metadata and
hardware preclude byte-size or timing equality. Historical KB units were not specified.

If F0 disagrees, execution exports a discrepancy report and stops before F1-F3, so the
discrepancy can be investigated without interpreting changed features. The original
software remains untouched. Inspect source manifests, pair hashes, training features,
thresholds, C/folds, library versions and per-trial decisions. This is a scientific
reproduction check requested for Phase 3, not an authorization gate. If saved evidence
is unavailable but supplied rates match, all four configurations run with comparisons
labelled provisional; the notebook never claims saved B2 verification.

## Outputs and interpretation

Each model produces before/after and condition-wise APCER/BPCER/ACER/balanced accuracy,
confusion counts/plots, genuine/spoof retake rates, original trial decisions, full-precision
SVM scores, ROC/AUC and APCER/BPCER threshold trade-offs. ROC uses replay-positive scores;
BPCER is the ROC false-positive rate. Curves are descriptive research analyses and do not
change the deployed zero threshold. ROC points use full-precision scores rather than the
original compatibility CSV's four-decimal score columns.

Paired uncertainty uses the unchanged Phase 2 component-bootstrap function with F0 as
reference: 1,000 identical component resamples across configurations, seed 42, percentile
95% intervals for APCER/BPCER/ACER/balanced accuracy and differences against F0. Invalid
class-denominator draws are omitted and counted. Intervals condition on the fitted models;
they do not cover training-seed uncertainty or establish biometric population independence.

Outputs include `feature_metrics_comparison.csv`, `feature_resources_comparison.csv`,
`feature_latency_comparison.csv`, `feature_auc_comparison.csv`, component-bootstrap CSVs,
performance/security/resource plots, configuration manifests, models, run metadata,
`F0_reproduction_report.json`, `EXPERIMENT_REPORT.md`, logs and checksums. A ZIP is
published after each configuration and on handled failures. Raw images, paired JPEGs
and NumPy feature caches are excluded. Runtime reports contain measured values; no
real-data metrics, plots or trained artifacts are fabricated during local implementation.

Do not declare superiority based on ACER alone: inspect APCER, BPCER, their paired
intervals and computational costs jointly. B2 was selected using previous development
performance, so this is an exploratory development comparison, not an independent final
test. There is no automatic winner declaration or validation-based deployment calibration.

## CPU, memory, cache and timing

Images stream one at a time; feature matrices are float64 memory maps. The largest matrix
is 1,616x8,631 (about 106.4 MiB); CV/scaler/solver copies add RAM beyond that matrix.
Fresh processes release per-configuration memory. Verified cache receipts bind source
metadata, features and artifacts to hashes, code, environment and configuration. Existing
audit receipts may be reused; source verification falls back to incremental training/dev
byte hashes rather than decoding all images. No new full technical audit is introduced.
An existing Phase 2 pool receipt under `/kaggle/working/ipa_data_scaling/cache` is copied
and checked against the current root, pool fingerprint and file state; its source is not modified.
Feature/pair caches persist outside exported results and are reused on reruns. Restoring
an existing cache from a different root/version may invalidate it deliberately.

Heartbeats show elapsed time, process/worker RSS and available memory. Fresh-worker OS
high-water RSS is reported, including preparation, CV, evaluation and plotting. Feature
latency times the descriptor (including F1 color resize/conversion); classifier latency
includes StandardScaler, decision_function and predict; complete latency includes original
grayscale preprocessing, quality and selected-frame inference. Initial quality work is
included in retake processing. Timers exclude disk I/O and physical recapture delay, use
no warmup and add small instrumentation overhead versus Phase 2. Mean/median/p95 are
reported by method/condition. Training duration includes C search and final refit.

Unmeasured planning estimate: **45-150 minutes** on two Kaggle CPU threads, potentially
longer if high-dimensional LinearSVC convergence is slow. Feature caches shorten reruns;
actual hardware, storage and solver behavior determine duration. No real dataset training
is attempted locally. Tests use synthetic fixtures and small synthetic classifier fits.

## Local implementation validation

Run `python -B -m unittest discover -s tests -v`. Phase 3 tests verify dimensions,
original F0 feature/prediction/retake parity, color preservation, deterministic descriptors,
exact Phase 2 expanded training/calibration parity, identical component folds, scaler
training isolation, cache corruption handling, ROC orientation, reference mismatch handling,
checkpoint recovery, ZIP exclusion and notebook bundle execution. See
`phase3/SOFTWARE_VALIDATION.json` for the actual executed checks and limitations.

`phase3/PREEXISTING_FREEZE_SHA256.json` captures all 100 pre-existing files before
Phase 3 edits; the validation checks every recorded digest. Only separate Phase 3 files
are added. Actual model artifacts and measured comparison results are generated on Kaggle.
