# IPA paired A/B baseline reproduction

Entry point: `IPA_Kaggle_Baseline.ipynb`. It bundles original code, new orchestration,
historical reference metric CSVs and approved frozen source metadata. No clone or dataset
download is needed. Use the attached `faber24/lcc-fasd` dataset and CPU execution.
Both A/B flags default to True; FINAL_EVALUATION and FORCE_FULL_AUDIT default to False;
CPU_THREADS defaults to 2. Run All executes all six configurations after the existing technical checks.
There are no mandatory licensing flags, permission fields or authorization files.

## Exact Kaggle steps

1. Import the regenerated notebook into Kaggle. Keep `faber24/lcc-fasd` attached and choose
   **Accelerator: None**. The notebook omits `metadata.kaggle.dataSources`; it does not explicitly
   clear attachments. Internet can stay disabled when dependencies are installed.
2. Confirm `DATASET_ROOT` is `/kaggle/input/datasets/faber24/lcc-fasd/LCC_FASD`.
3. Reuse `audit_cache/` from previous Kaggle outputs if available. Set `AUDIT_CACHE_DIR` to
   its location. Verified caches from the preceding notebook remain compatible; removing the gate
   does not require another full image decode. Leave FORCE_FULL_AUDIT=False.
4. Run All with A=True and B=True. No authorization setup step is required. Keep
   FINAL_EVALUATION=False; official evaluation scoring remains disabled.
5. Download `/kaggle/working/IPA_Results.zip`. It is updated after each completed configuration
   and on handled training errors. If interrupted, inspect worker.log and Run All again to resume.
   Save the notebook version with outputs; do not download scratch images.

| Requested run | RUN_EXPERIMENT_A | RUN_EXPERIMENT_B | Configurations |
|---|---|---|---:|
| Verify/export only | False | False | 0 |
| A: historical comparison | True | False | 3 |
| B: corrected grouping | False | True | 3 |
| Both (default) | True | True | 6 |

Each enabled experiment runs block_all, block_normal and image_all sequentially in fresh workers.
Matching reruns reuse a run directory and skip checksum-verified completed configurations.
Changed source/environment/settings create a new run. Set RESUME_COMPLETED=False for a fresh
run deliberately. Existing completed models and historical outputs are never overwritten.

Output root: `/kaggle/working/ipa_baseline/runs/<unique-run>/`.
Download ZIP: **`/kaggle/working/IPA_Results.zip`** (atomically refreshed after each configuration).
Windows defaults to `<project>/kaggle_runs`; set DATASET_ROOT to an already available dataset.
All inputs stay read-only. Historical outputs are untouched.

## CPU memory, progress and crash recovery

The original preparation function streams a few source images at a time into temporary paired
JPEGs on disk. Workers validate/read paired images individually, retaining metadata and a preallocated
float64 training-feature matrix: at most 1,200 x 531 x 8 bytes (about 4.9 MiB), plus labels and
the original scaler/SVM/CV workspace. The entire 18,827-image dataset is never loaded into RAM.
Arrays are released after fitting; each worker exits before the next begins. This retains the
original feature values, sample order, classifier, C grid and simulated retakes.

Every 15 seconds, a parent heartbeat displays stage, elapsed seconds, parent RSS, worker RSS,
and available memory. Worker logs report feature counts and phase changes. The CSV
`execution_progress.csv` contains sampled memory; `resources.json` retains OS peak RSS for
each fresh worker. Resource monitoring runs outside the original per-trial inference timers.

After a successful worker, `completed.json` checksums its model, metrics, decisions, calibration,
configuration and other artifacts. Aggregates and the download ZIP are saved immediately. Rerun
Run All after a crash: `active_run.json` selects only matching source/environment/settings, and
artifact checksums determine which configurations can be skipped. Damaged or unfinished attempts
are retained under `incomplete_attempts/`; only their configurations restart. Preparation repeats
deterministically for pending work, without refitting completed models. An all-complete rerun does
not prepare images or train. Scratch is removed on handled failures; a hard kernel termination may
leave scratch directories, which remain excluded from ZIPs. CV fitting within one interrupted
configuration restarts; there is no claim of resuming inside a solver or CV fold.

Kernel restart recovery assumes `/kaggle/working` survives. A new Kaggle session may discard
unsaved working files, so save notebook outputs/download the ZIP. To resume from saved output,
restore the run tree under WORKSPACE/runs and its `active_run.json` pointer (adjust the run_dir
path if necessary), plus the saved audit cache. Matching environment/mount paths
are required. The results ZIP contains the complete run tree contents and resume signature;
when restoring just that ZIP into a run directory, construct active_run.json with that run_dir
and the signature from resume_signature.json. No image files need to be restored.

## Execution-time estimate

Planning estimate only, not a measured Kaggle benchmark: budget **10-30 minutes** for all six
configurations on two CPU threads with a valid audit cache. A first full audit may add **5-20
minutes**, depending on storage throughput, image resolution and CPU allocation. SVM convergence,
Kaggle load and package versions can extend this range. Completed-worker wall times provide a
rough remaining-time estimate; actual calibration, features, fitting, inference, preparation,
memory and model sizes are recorded. No real-data training was run during local software validation.

## Separate technical and licensing records

The user reports 18,827/18,827 images decoded with zero failures on Kaggle. This is technical
accessibility evidence, not licensing evidence or a substitute for a reusable per-file inventory.
The original conference paper, section 2.3 (PDF page 3), identifies scientific research as an
intended use: <https://csit.am/2019/proceedings/PRIP/PRIP3.pdf#page=3>.
The recorded Kaggle metadata check reports an Unknown mirror license:
<https://www.kaggle.com/api/v1/datasets/view/faber24/lcc-fasd>.
Source: <https://www.kaggle.com/datasets/faber24/lcc-fasd>.
Publication: <https://doi.org/10.1109/CSITechnol.2019.8895208>.
The mirror license remains **Unknown**. This is an informational research limitation, written
into `licensing_limitation.json` in each run and retained in the ZIP. The notebook does not claim
that the dataset is openly licensed. It performs no licensing investigation and requires no
confirmation flag, evidence field or authorization.json. Historical authorization records already
in the repository are retained as historical documentation and are not loaded or bundled as inputs.

## Reusing the integrity audit

`FORCE_FULL_AUDIT=False` is the default. A valid cache contains `dataset_inventory.csv`,
`integrity_report.json` and `audit_cache.json`. The cache manifest binds successful full decoding
to the dataset root, exact file paths, sizes, modification times, expected counts, audit behavior and
OpenCV version, and checksums the cached reports. Reuse performs directory/stat checks, not
full image decoding or hashing. A missing, stale or damaged cache triggers one fresh full audit.
Known audit signatures from the preceding notebook are also accepted because the actual audit
functions and file-state checks are unchanged. Unrelated runner edits no longer invalidate caches.
Errors are never cached as successful. Selected source bytes are still rehashed before preparation;
the frozen partitions, inventory fingerprint and protocol checks always run.

Retain the workspace cache in Kaggle outputs between sessions. `IPA_Results.zip` also contains
the cache manifest and both audit artifacts at its root. Extract
those three audit files into a separate directory and point AUDIT_CACHE_DIR there to reuse them.
A read-only attached cache works on a valid hit; on a miss the new evidence is retained in the run
even if that cache cannot be updated. Changed mount paths deliberately invalidate the cache.
Older exports without audit_cache.json cannot establish a matching file state; audit once to
create it. Aggregate counts in a chat message cannot safely be promoted to a cache.

Stat checks cannot detect changes that deliberately preserve size and mtime. Set
`FORCE_FULL_AUDIT=True` when a fresh whole-dataset content check is needed. The cache avoids
repeating routine audits; it does not claim official provenance or cryptographic immutability.

## Frozen protocols

`protocols/lcc_baseline_v1_sources.csv` fixes all 1,370 original paths, source hashes/dimensions,
filename IDs, components and both partitions. The JSON specification hashes that selection,
historical holdout keys and the full training/development inventory. A changed dataset/selection
stops the run rather than increasing utilization or silently resampling. These are pseudonymous
metadata, not face images or embeddings. Dataset identities are not biometrically verified.

| Experiment | Source paths train/validation | Filename IDs train/validation | Paired trials train/validation |
|---|---:|---:|---:|
| A historical | 788/582 | 78/53 | 1182/873 |
| B corrected | 800/570 | 79/52 | 1200/855 |

B puts IDs `[linked-ID-A]` and `[linked-ID-B]` together in training. There are 130 connected components,
78 training and 52 validation. It moves only ID 057: 12 sources / 18 pairs. A retains the original
partition for explicit historical comparison. The selected sources are exact-pixel unique; the
full-pool duplicate evidence links IDs 039/057 even though those duplicated files were not selected.
Forty-two selected sources have official evaluation copies, so evaluation is not a clean independent
benchmark. Evaluation is never included in A/B components, fitting, calibration or model selection.

Both experiments use the original `prepare_lcc_fasd` function once per attempt with pending work,
with seed 42 and three trials. The same 2,055 pairs / 4,110 JPEGs are shared by all pending
configurations then deleted on success or handled failure.
The original source collection, sorted selection, random draws, degradation and JPEG quality 95 are
unchanged. Historical holdout keys are checked before fitting. Transform-role reconstruction is
supported by original-code fixture tests; exact historical JPEG bytes across environments are unproven.

| Configuration | Original reference | Features | Fit conditions | C selection |
|---|---|---|---|---|
| block_all | outputs/lcc_fasd | block LBP, 531 | all | Original GroupKFold grid |
| block_normal | outputs/lcc_fasd_clean_train | block LBP, 531 | normal_light | Original GroupKFold grid |
| image_all | outputs/lcc_fasd_image | image LBP, 59 | all | Fixed default C=1 |

All use the existing 128x128 grayscale normalization, StandardScaler, class-balanced LinearSVC
and quality/retake code. The original `fit_cv` implementation receives filename IDs for A and
component IDs for B. Inner folds are checked and exported. The image configuration has no C search.
The original calibration function reads outer-training initial frames only, using all training
conditions even when classifier fitting is normal-only. Validation does not select C or thresholds.
No new features, classifier, quality rule, retake algorithm or additional source utilization is added.

## Reporting and interpretation

Each configuration runs in a new CPU subprocess. Its directory contains:

- `metrics_summary.csv`: original rounded historical format.
- `metrics_detailed.csv`: APCER, BPCER, ACER, ordinary/balanced accuracy, overall/genuine/spoof
  retake rates, mean/median/p95 original inference latency, and exact confusion counts.
- `trial_decisions.csv`, confusion-matrix CSV/PNG and original comparison graph.
- `inner_cv_membership.csv` for C-search runs, or an explicit fixed-C note.
- `calibration.json`: thresholds and training/validation subject lists.
- `replay_svm.joblib`, `resources.json`, `configuration.json` and `worker.log`.
- A only: `historical_comparison.csv`, including historical metric/count/timing differences.

At the run root, `experiments_comparison.csv`, `resources_comparison.csv`, comparison plots and
`EXPERIMENT_REPORT.md` summarize completed runs. `paired_partition.csv` retains portable generated
image names after scratch deletion. The ZIP includes exact source/protocol snapshots and checksums,
but no raw faces or paired JPEGs. Inventory metadata includes source IDs/hashes; handle under data terms.

Metrics use live=0, replay=1: APCER=FN/(FN+TP), BPCER=FP/(TN+FP), ACER=(APCER+BPCER)/2,
balanced accuracy=100-ACER when expressed as percentages. Confusion rows/columns are live/replay.
Both classes are required. Results include normal_light, dim_light, mild_blur and overall, before and
after retake. Trial outcomes are correlated because source frames are reused across conditions.
The assumed 90% improved retake rate is simulated behavior, not observed user behavior.

**A and B validate on different samples (873 versus 855 pairs). Their differences cannot be attributed
solely to leakage correction.** Training membership, calibration thresholds, CV folds and selected C
can also change. These are development comparisons, not newly pristine final tests or proven
subject-independent estimates. Historical command lines/full environment are unavailable; the three
settings follow the approved reconstruction and metric discrepancies are reported, not concealed.

Training duration includes original C search plus final scaler/SVM fitting. Calibration, feature
extraction and evaluation wall durations are separate. CPU process time for fitting is also saved.
Inference latency reuses original CPU wall measurements, excludes image file reads, has no warmup,
and runs baseline before retake. Per-trial values retain the original 0.001 ms rounding.

Peak memory is OS high-water RSS for each fresh worker, including imports, native allocations,
features, fitting, evaluation and per-worker plotting. Windows uses PeakWorkingSetSize; Linux uses
getrusage converted from KiB to bytes. Shared parent preparation memory/time is reported separately;
worker peaks are not a simultaneous sum over the whole notebook. Model size is actual saved joblib bytes.
Hardware/library differences prevent controlled speed comparisons against historical timing values.

## Maintenance and validation

The notebook checks dependencies without upgrading automatically. `psutil` is required in addition
to the original packages for resource reporting; original requirements.txt is preserved.

```powershell
python tools/build_kaggle_notebook.py
python -B -m unittest discover -s tests -v
```

New orchestration is in `src/paired_baseline.py`; original `main.py`, preparation, feature, classifier
and evaluation modules remain unchanged. Local validation uses nonbiometric fixtures and test doubles,
not LCC-FASD model fitting. Full image-level reproduction runs in Kaggle using the verified
inventory cache and the existing frozen protocol checks. Licensing remains informational.
Historical tracing remains available via `tools/investigate_historical_sources.py` for audit ZIPs.
