# Phase 2: dataset utilization and training-data scaling

Import **IPA_Kaggle_Data_Scaling.ipynb**, attach `faber24/lcc-fasd`, choose Accelerator **None**,
and Run All. CPU/BLAS/OpenCV use two threads. No download, clone, authorization file, licensing
gate or official evaluation scoring is present. The mirror license remains **Unknown**, an
informational research limitation. Internet can remain disabled with the checked dependencies.

The earlier baseline notebook, code, protocol files, models and outputs are untouched.
`phase2/BASELINE_FREEZE_SHA256.json` records all 81 existing project files at Phase 2 entry,
excluding bytecode. Locally available files are frozen by checksums; completed Kaggle results
must remain saved as their existing outputs and are never written by this workflow.

## Exact source eligibility

These counts were calculated from the previously verified saved inventory, without reading
dataset images or training locally. The inventory artifact hash and frozen protocol fingerprint
were checked before planning. Kaggle checks its mounted source bytes or reuses a verified receipt.

| Source pool or exclusion | Genuine | Spoof | Total |
|---|---:|---:|---:|
| Official training + development | 1,628 | 9,619 | 11,247 |
| Excluded validation-connected components | 656 | 3,966 | 4,622 |
| Eligible training source paths | **972** | **5,653** | **6,625** |

All 52 validation components, their full-pool filename identities and transitive exact decoded-pixel
duplicates are excluded. Evaluation's 7,580 images do not form components, influence eligibility,
enter any fitted pipeline, calibrate thresholds, select C or receive scores. The frozen holdout
remains **570 sources / 855 paired trials**. The graph is formed using the existing filename-ID
and decoded-pixel connectivity rule; it does not establish biometric subject/session independence.

| Level | Unique source paths | Genuine | Spoof | Distinct decoded images | Components |
|---|---:|---:|---:|---:|---:|
| B0 | 800 | 452 | 348 | 800 | 78 |
| B1 | 1,600 | 800 | 800 | 1,600 | 78 |
| B2 | 3,200 | 972 | 2,228 | 3,198 | 78 |
| B3 | 6,625 | 972 | 5,653 | 6,610 | 78 |

There are 79 filename IDs in each training level because IDs 039/057 share a component.
This is **more frames within the same training components**, not more independent identities.
Fifteen naturally repeated decoded training images are retained within their components, just
as in the original baseline protocol. Counts distinguish unique paths from distinct pixels.
No files are duplicated or oversampled to fill a source target. Beyond B1 the genuine pool is
exhausted, so the increasing class imbalance is a documented scaling confound.

Selection is nested and deterministic with seed 42. It starts with all B0 paths, rotates across
seeded identity/class queues and favors the smaller source class. A newly represented identity/class
requires at least two paths. Targets are not selected using scores. Source manifests and exclusion
reasons are provided in `phase2/manifests/` and copied into every Kaggle result run.

## Preserved algorithm and necessary sampling changes

The user confirmed preservation of the completed Experiment B preprocessing: **pre_cropped=True**.
LCC-FASD crops therefore bypass Haar detection. Enabling Haar now would change preprocessing and
break the claimed B0 comparison. The existing grayscale normalization, 128x128 face size, 3x3
Block LBP (531 float64 features), StandardScaler, class-balanced LinearSVC, original C grid and
component GroupKFold selection remain unchanged. No new detector, quality metric or classifier
is introduced. The selected normal-only configuration was chosen in the preceding phase, so this
reused holdout remains an exploratory development comparison, not a new final independent test.

B0 training and all validation JPEGs are generated using the unchanged original preparation
function, original shared RNG stream, seed 42 and cap 3. Pair source/order metadata is checked
against the historical trace. The resulting JPEGs are checksummed and reused for every model;
expanded training never advances their RNG stream. A frozen validation-trial manifest records
the exact output-image hashes. B0 is refitted once in Phase 2; the existing trained baseline
model and its results are never overwritten.

Expanded levels keep all B0 trials exactly and append trials from only the additional paths.
The old cap (at most six source frames per identity/class) would defeat scaling, so additional
paths use the **original `_sample_distinct_pairs` helper with ceil(n/2) pairs per condition**.
For odd groups its circular indexing reuses one endpoint; a singleton addition uses an existing
distinct B0 source of the same filename ID and class as partner. These are source references,
not duplicated files or inflated unique-image counts. Every selected path appears in at least
one initial/retake role. Pair counts and unique classifier-initial source counts are reported.

The original low-light/noise/blur distributions, 90% normal retake assumption and JPEG quality
95 are preserved. Additional training transforms use seed 42 separately from frozen B0/holdout.
Expanded-level additional pair orientation and transform draws can change with selected sources;
only B0 trials and validation are guaranteed identical across levels. Thus the study includes
source amount, pair composition and class-mixture changes, not an isolated causal effect of count.

The classifier fits **normal initial frames only**, not every source path. Thresholds use all
outer-training initial conditions, with exactly the original percentile arithmetic, round-to-two-
decimal behavior and original quality metrics. Cached-quality calibration is tested against the
original image-based function. Validation never selects C, thresholds, source counts or settings.

## Runtime, caches and recovery

The configuration cell provides dataset/workspace/cache paths and a prior baseline audit-cache
path. Defaults are `/kaggle/working/ipa_data_scaling` and its `cache/` directory; the previous
baseline cache is `/kaggle/working/ipa_baseline/audit_cache`. Adjust a path only if your mount differs.

A valid previous audit or Phase 2 source receipt avoids rehashing the pool. Otherwise only the
11,247 training/development byte hashes are checked incrementally against the bundled verified
inventory; no full image audit or evaluation-image decoding is needed. Stat-based reuse cannot
detect deliberate same-size/same-mtime edits; individual added images are hashed before decoding.

Frozen baseline JPEGs live in the cache, separate from result exports. Feature caches contain a
memory-mapped float64 feature matrix, training-row keys, source-role traces and initial qualities.
They bind to source manifests, code, seed, preprocessing and package versions, and every cache
artifact is checksummed. B0 features/qualities are reused in all expanded caches. Images are decoded
and transformed incrementally; training feature arrays are written/read using NumPy memory maps.
The original scaler/SVM/CV may allocate its own working arrays. Each level runs in a fresh serial
CPU worker. Per-level OS high-water RSS includes feature preparation, training and evaluation.

Heartbeats show elapsed time, parent/worker RSS and available memory every 15 seconds. Source
hashing and feature creation also print progress counts. No expensive validation-feature cache
is substituted into timed inference: evaluation calls the original image-based prediction and
optional-retake methods, preserving their preprocessing/LBP latency scope. Disk reads are excluded,
there is no warmup, and original per-trial millisecond rounding is retained.

After each level, a checksum-protected completion marker, metrics, models, graphs and the result
ZIP are saved. Rerun Run All after interruption: matching completed levels are skipped; incomplete
attempts are retained and restarted. Solver/CV work within an interrupted level restarts. Recovery
requires surviving workspace/checkpoint files; save Kaggle notebook outputs between sessions.
Changed code, environment, source mount or manifests deliberately start a new run/cache context.

Budget **30-90 minutes** for a first complete two-thread run, depending heavily on source sizes,
Kaggle CPU/storage and SVM convergence. This is an unmeasured planning estimate, not a benchmark.
Verified feature-cache reuse and completed-level recovery reduce subsequent work. Actual per-phase
times, matrix bytes, memory and model sizes are saved rather than inferred from this estimate.

## Results

The notebook writes **`/kaggle/working/IPA_Data_Scaling_Results.zip`** after each level and on
handled errors. It excludes raw/paired images and feature-array caches. It contains:

- Source/exclusion manifests, exact eligibility report and frozen validation JPEG hashes.
- Each level's model, calibration, exact CV membership, original trial decisions and metrics.
- APCER/BPCER/ACER, balanced/ordinary accuracy, before/after retake, normal/dim/blur/overall,
  confusion CSVs/plots, class-specific retake rates, latency mean/median/p95 and resources.
- Source path counts, distinct pixels, actual fitted normal samples, unique fitting initial paths,
  pairing-use counts and identity-component counts.
- `data_scaling_comparison.csv`, learning curves against both actual used source paths and actual
  classifier sample counts, plus paired point differences and component bootstrap CSVs versus B0.
- Source/environment snapshots, logs, progress and completion checksums.

Uncertainty uses 1,000 cluster bootstrap draws of the same 52 validation components, seed 42,
with identical resampling weights across levels/methods/conditions. All correlated trials within
a sampled component travel together. Percentile 95% intervals and paired differences versus B0
are conditional on fitted models; they do not quantify training-seed or dataset-population uncertainty.
Undefined class-denominator draws are omitted and their valid-draw count is reported. These
exploratory intervals are not a corrected multiple-testing claim or evidence of biometric independence.

No Phase 2 model, accuracy result or learning-curve performance value is fabricated locally.
Those artifacts are produced by the notebook on Kaggle. The precomputed manifests contain only
verified source metadata, planned sizes and exclusions.

## Software validation

`tests/test_data_scaling.py` uses nonbiometric synthetic images and classifier test doubles.
It checks metadata counts/nesting/exclusions, exact original JPEG/validation reconstruction,
feature/cache/calibration parity, training-only CV, paired uncertainty and checkpoint recovery.
Existing baseline tests continue to verify the frozen implementation. See
`phase2/SOFTWARE_VALIDATION.json` for the executed results and file-preservation check.

```powershell
python -B tools/build_data_scaling_notebook.py
python -B -m unittest discover -s tests -v
```
