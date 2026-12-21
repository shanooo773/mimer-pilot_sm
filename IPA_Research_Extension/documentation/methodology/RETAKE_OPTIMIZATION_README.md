# IPA Phases 5–6: quality assessment and intelligent retakes

Import `IPA_Kaggle_Retake_Optimization.ipynb`, attach the same `faber24/lcc-fasd`
dataset, select **CPU**, and Run All. Two CPU threads are enforced. No GPU, PyTorch,
CNN fitting or external data are required. The notebook is self-contained and restores
source into a separate workspace; every previous project file remains unchanged.

The normal configuration is only `DATASET_ROOT` if automatic discovery fails. Optional
`REFERENCE_RUNS` lists extracted Phase 3/4 run folders containing F1/ or D1/. Compatible
saved models and normal-feature caches are reused. Otherwise one exact Color LBP classifier
refit runs. ZIP files are not auto-extracted. Use only your own trusted historical model
artifacts: joblib serialization is not a safe format for arbitrary untrusted code.

Download `/kaggle/working/IPA_Retake_Optimization_Results.zip`. Preserve working outputs
to reuse caches, completed OOF folds and policy checkpoints. No raw or paired images or
NumPy feature arrays are exported. Mirror license remains **Unknown**, an informational
research limitation. There is no authorization gate. Official evaluation scoring is disabled.

## Preserved classifier and data

The classifier remains Phase 3 F1 / Phase 4 D1: original 3x3 spatial LBP independently
on Y,Cb,Cr, 1,593 dimensions, original channel normalization, StandardScaler and
class-balanced LinearSVC. C candidates remain .001,.005,.02,.1,1, with the original
training-only component GroupKFold selection and normal-only fitting. No CNN is changed,
optimized or trained. Classifier decision threshold stays zero through sklearn predict,
including its exact score-zero tie behavior.

Exactly 3,200 B2 source paths and 1,616 normal initial classifier samples are used.
The validation partition remains 570 sources / 855 paired trials. Training has 4,848
paired trials across normal, dim and blur for policy calibration, but only the 1,616
normal initial rows fit any classifier. Retake images never fit a classifier.

Original pairing, source orientation, seed42, simulated degradation, 90% normal retake
mechanism, JPEG95 roundtrip and `pre_cropped=True` are preserved. The generator retains
both prepared image roles while consuming exactly the original Phase 2/3 RNG draws.
Preprocessing is the original BGR-to-grayscale conversion before resize to 128x128; color
LBP separately retains original BGR→YCrCb processing and explicit Y,Cb,Cr channel order.
No detector, new training image, augmentation or classifier architecture change is introduced.

The same filename/decoded-pixel components separate training from validation. This is not
verified biometric subject independence. Frozen validation key order and prepared JPEG
hashes are exported. Original B2 source manifests and classifier sample rows are retained.

## Quality feature definitions fixed before evaluation

Every measurement uses the original 128x128 uint8 grayscale image.

| Feature | Definition | Bad direction |
|---|---|---|
| Brightness | Mean grayscale intensity | Low |
| Sharpness | Variance of OpenCV Laplacian, CV_64F | Low |
| Contrast | Population intensity standard deviation, ddof=0 | Low |
| Underexposure | Percentage of pixels <=20 | High |
| Overexposure | Percentage of pixels >=235 | High |
| Tenengrad | Mean squared Sobel gradient magnitude, Gx²+Gy², ksize3, CV_64F | Low |

Exposure cutoffs 20/235 and all definitions are fixed, not fitted using validation.
Tenengrad is the unthresholded squared-gradient variant. Brightness/Laplacian values
are exactly the original measurements. Expanded quality assessment adds four measurements.

For the expanded score, log1p is applied to Laplacian variance and Tenengrad. Training
normal initial captures fit a median and IQR per feature; a zero IQR falls back to
max(population standard deviation,1). Directional standardized badness is clipped at zero
and averaged over all six features. This is a fixed lightweight scoring rule, not a
new learned image classifier or a biometric-quality certification.

Twenty-one fixed probability knots (0,.05,…,1) fit approximate empirical CDFs of training
initial quality risk and absolute OOF SVM margin. Tied knots use the largest corresponding
CDF value; no jitter manufactures a target budget. Quality rank increases with badness;
uncertainty is one minus the absolute-margin rank. Shared normalization/CDF metadata is
small and explicitly included in standalone policy storage. All fits are training-side.

## Training-only OOF confidence and frozen selection

Three outer component GroupKFold models generate scores for **all training trial roles**,
including degraded and retake images. Each model fits only normal initial rows from the
other components. Its C is selected by the unchanged inner component GroupKFold procedure
inside that fitting pool. Thus held-out component labels cannot choose their classifier's
C or fit its StandardScaler. Each prepared image is scored once per required OOF model;
the same image may legitimately need different held-out models if transformed images
collide across components. Feature extraction remains deduplicated.

The fixed full-training classifier is reused or reproduced once. The three OOF models
are calibration tools and never replace the deployment classifier. At most 60 small SVM
fits occur cold (45 nested OOF candidate fits plus 15 final reference fits); a saved final
classifier avoids the latter. Fold caches skip repeated fitting after interruption.
This cost replaces retraining separately for 18 policies. No real-data training runs locally.

OOF absolute margins calibrate confidence. Their scale can shift when transferred to the
full-training model; this is a documented limitation, not a reason to recalibrate on the
855 development trials. Quality normalization fits only normal training initial captures;
quality/confidence rank distributions and candidate policy outcomes use training initial
OOF rows across the original three conditions.

There are **165 predefined inexpensive candidates**, frozen before development score
extraction, producing **18 final policies**:

- R0: never retake; initial prediction.
- R1: always retake; second prediction, even if worse. Reference only.
- R2: original strict brightness<threshold OR sharpness<threshold trigger. Original
  percentile quality thresholds use all outer-training initial conditions. A triggered
  second prediction is used even if the second quality is poor.
- R3: expanded quality-rank trigger; five operating points, target budgets 20/30/40/50/70%.
- R4: quality/confidence risk = alpha*quality_rank+(1-alpha)*uncertainty; alpha is .5 or
  .75. It evaluates initial classification confidence even when requesting a retake.
- R5: R4 risk plus explicit reliability checks. Initial reliability requires quality risk
  <= a training 90th/95th percentile and absolute margin >= a training 5th/10th percentile.
  An unreliable initial capture forces one retake. A reliable second image is used;
  otherwise a reliable initial image is retained. If neither qualifies, return manual review.

Threshold candidates target each budget with offsets -2,0,+2 percentage points. R3 has
15 candidates, R4 has 30, and R5 has 120 (two fusion weights x four reliability settings x
three trigger offsets x five budgets). R5 adjusts its threshold for forced unreliable
captures; if these already exceed a target, the target is explicitly unattainable. Ties
and distribution shift can also move rates. Actual training and development rates are
reported; budget targets are **not guarantees**.

For each kind/budget, consider candidates near the target (within 2 pp, or the closest
achievable distance). Prefer candidates whose training full-cohort APCER does not exceed
training R2 APCER. Within that guard, minimize ACER then BPCER with fixed tie breaks.
If no candidate meets the guard, choose minimum APCER and record guard failure; do not
claim maintained security. All candidates, achieved budgets and training Pareto flags
are exported. Development results never choose thresholds, weights, reliability settings
or a new winning configuration. `policy_freeze_record.json` binds the frozen JSON hash
and is checked throughout development policy evaluation.

## Inconclusive accounting and one-retake enforcement

Every policy may request at most one additional capture: captures_used is 1 or 2. R5
manual review can occur only after its allowed second capture fails and the initial is
also unreliable. It does not assume the second image improves quality or classification.

Primary columns APCER/BPCER/ACER/balanced accuracy use the **entire cohort**, counting
every inconclusive as an error for its true class:

- Conservative APCER = (accepted attacks + inconclusive attacks) / all attacks.
- Conservative BPCER = (rejected genuine + inconclusive genuine) / all genuine.
- ACER is their mean; balanced accuracy is 100-ACER.

These are conservative upper bounds, not a claim that a manually reviewed attack was
automatically accepted. Automated attack acceptance over the full attack cohort is
reported separately. Conditional decided-trial rates, decision coverage, inconclusive
rate and genuine/spoof inconclusive counts are also reported. A class with no decided
trials has undefined conditional error, recorded as missing, never zero. Difficult trials
are never silently discarded. Confusion tables are 2 true classes x 3 outcomes
(live/spoof/manual review), including all trials. Canonical trade-off plots use the full
conservative rates, so abstention cannot manufacture an apparent accuracy improvement.

## Caching, computational latency and RAM

Training/development caches are separate. Incremental decoding hashes the prepared pixels
and computes each unique image's six quality values and Color LBP vector once. Float64
feature matrices are disk-backed memory maps. No complete image dataset is loaded into
RAM. Reusable normal-feature vectors from compatible Phase 3/4 caches seed extraction
when still available. Existing verified source receipts avoid repeated hashing; otherwise
only training/development source bytes are checked against the frozen inventory, without
a new full decode audit. No evaluation images are scored.

The fixed classifier scores each unique development image once, batch one, two threads,
after 20 warm-up feature predictions. Every policy then operates on cached values. Cached
quality/feature work is not repeated per policy. CPU/library identity, code, input hashes,
model hashes and policy-freeze hashes bind caches/checkpoints.

**Latency is explicitly a computational path-cost estimate**, not a fresh end-to-end run
of 18 complete pipelines. Each capture's grayscale, six measurement, LBP extraction and
classifier times are measured once. Actual cached-policy dispatch is timed separately;
shared quality/rank transformation time is amortized. Estimated mean/median/P95 sum only
the operations required by each policy:

| Policy | Estimated computational path |
|---|---|
| R0 | Initial classification |
| R1 | Second classification |
| R2 | Initial original quality + selected-image classification |
| R3 | Initial expanded quality + selected-image classification |
| R4 | Initial expanded quality and classification + second classification if requested |
| R5 | Initial expanded quality and classification + second quality and classification if requested |

Classification includes original Color LBP and StandardScaler/SVM prediction. Original R2
decisions are reproduced exactly, but historical interface overhead is not presented as
identical timing. R4/R5 pay for the initial score even on retakes; R5 pays for second
verification even if it keeps the initial prediction or returns review. Acquisition,
disk I/O and human retake delays are excluded. A single measurement per image, shared-host
load and additive replay estimates limit latency conclusions; no independent end-to-end
speedup claim is made. Cached-policy dispatch uses the research implementation, not an
optimized deployment implementation.

RAM is the shared run's OS high-water RSS, including feature preparation, OOF fitting
and plotting; it is not an isolated per-policy peak. Resource CSVs make that scope explicit.
Model bytes and standalone policy bytes (including shared normalization metadata needed
to deploy that policy) are reported separately. Intermediate model/OOF artifacts are small;
raw images, paired image caches and `.npy` matrices are excluded from the ZIP.

## Evidence, outputs and interpretation

No compatible completed Phase 3 F1 / Phase 4 D1 export is present in the supplied local
project. Supplied BA 83.44%, APCER 17.54%, BPCER 15.57%, before ACER 29.87%, after ACER 16.56%,
retake 70.88% and approximately 52.43 KB remain supplied references, not fabricated evidence.
When available, saved models must pass completion checksums, environment/source/manifest
checks, source-pair/CV membership, original quality calibration and validation-image hashes.
New R0/R2 predictions and flags are compared against saved original predictions. Exact
model bytes and both numeric evidence and reproduction discrepancies are reported.

Outputs include frozen policies/normalization/search metadata, quality specifications,
training candidate metrics, component-held-out score/membership evidence, the fixed model,
policy/condition metrics, all per-trial decisions, 2x3 confusion counts, resource costs,
error-versus-retake/accuracy-versus-estimated-latency/environment/security graphs, descriptive
non-dominated operating points, paired bootstrap intervals and `EXPERIMENT_REPORT.md`.
Checkpointed policy folders survive interruption; verified complete runs skip fitting,
capture extraction, scoring and calibration. ZIPs publish after freezing and each policy,
plus on handled failures. Keep workspace caches as Kaggle outputs for recovery.

Bootstrap: 1,000 paired resamples of the same frozen validation components, seed42, relative
to R2; undefined denominator draws are omitted with valid counts. Intervals are conditional
on the fitted classifier/policies, not training-seed or biometric-population guarantees.
Non-dominance considers APCER, BPCER, actual retake rate, review rate and estimated latency.
It describes frozen development outcomes and never establishes independent final-test
performance. B2/F1 were already development-selected in previous phases.

Unmeasured Kaggle planning estimate: **10–40 minutes cold**, depending on source-cache
availability and nested SVM convergence; **1–5 minutes with useful caches**, and less for
a fully completed run. No actual Kaggle runtime, policy accuracy or security improvement
is fabricated during implementation. Tests use synthetic fixtures only. See
`phase56/SOFTWARE_VALIDATION.json` for executed tests and preservation evidence.
