# IPA Phase 4: lightweight CNN comparison

Import `IPA_Kaggle_CNN_Comparison.ipynb`, attach the existing `faber24/lcc-fasd` dataset,
select a CUDA GPU accelerator, and Run All. Prefer an available T4 GPU; this small model
uses one GPU, even in a two-GPU session. All evaluation inference is on **CPU, two threads,
batch one**. GPU selection is described in [Kaggle's documentation](https://www.kaggle.com/docs/notebooks)
and the [official Kaggle CLI accelerator list](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md).
CPU fallback is automatic when CUDA is unavailable or `ALLOW_CUDA=False`.

Usual configuration changes are limited to `DATASET_ROOT` if auto-discovery fails, and
optional `PHASE3_RESULTS_DIR` pointing to an extracted Phase 3 run containing F0/ and F1/.
A unique saved run under `/kaggle/input` or `/kaggle/working/ipa_feature_comparison/runs`
is auto-discovered. Multiple saved runs require an explicit path; ZIPs are not automatically
extracted. Do not point this setting to unrelated/untrusted pickle models.

`CNN_SEEDS=None` runs primary seed42 plus predefined seeds43/44 with CUDA, and primary
seed42 only with CPU. Set `[42]` to reduce GPU work or `[42,43,44]` to include all fixed
seeds on CPU. Seed42 is always primary. Extra seeds are variability analyses, never chosen
by development performance. All source pairing and component splits remain seed42-based.

Download `/kaggle/working/IPA_CNN_Comparison_Results.zip`. Keep Kaggle working outputs
for checkpoint recovery. A matching rerun reuses completed model configurations and
resumes incomplete CNN stages from their last complete epoch. Resetting/deleting the
workspace removes recovery state. No existing notebook, source, historical model, manifest
or result is overwritten. Mirror licensing remains Unknown, informational only. There is
no mandatory permission code gate. Official evaluation scoring remains disabled.

## Models and architecture

D0 is the original grayscale spatial LBP531 + StandardScaler + LinearSVC, with exactly
the Phase 3 F0 algorithm. D1 is Phase 3 YCbCr spatial LBP1593 + the same classifier,
including the existing per-channel normalization. D2 is a custom CNN trained from scratch.
It is **not an official MiniFASNet implementation**. No pretrained weights or external
biometric data are downloaded or used.

The CNN uses depthwise separable convolutions inspired by the general lightweight design
in [MobileNets (Howard et al., 2017)](https://arxiv.org/abs/1704.04861). This citation does
not claim equivalence to MobileNet or a published PAD architecture.

| Stage | Output C x H x W | Operation |
|---|---|---|
| Input | 3 x 128 x 128 | RGB float32 /255; no augmentation or fitted normalization |
| Stem | 16 x 64 x 64 | Conv3x3 stride2, BN, ReLU6 |
| DS1 | 24 x 32 x 32 | DW3x3 stride2 + BN/ReLU6; PW1x1 + BN/ReLU6 |
| DS2 | 32 x 16 x 16 | DW3x3 stride2 + BN/ReLU6; PW1x1 + BN/ReLU6 |
| DS3 | 48 x 8 x 8 | DW3x3 stride2 + BN/ReLU6; PW1x1 + BN/ReLU6 |
| DS4 | 64 x 8 x 8 | DW3x3 stride1 + BN/ReLU6; PW1x1 + BN/ReLU6 |
| DS5 | 96 x 4 x 4 | DW3x3 stride2 + BN/ReLU6; PW1x1 + BN/ReLU6 |
| Pool | 96 x 1 x 1 | Global average pooling |
| Head | 2 | Linear96→2, live=0/replay=1 |

Convolutions have no bias; the head has bias. Total trainable parameters: **15,114**.
Estimated convolution/linear MACs: **3,010,752** per image, approximately **6,021,504 FLOPs**
using two FLOPs per MAC. These estimates exclude BN, activation, pooling, softmax and image
preprocessing. `phase4/CNN_ARCHITECTURE.json` records every leaf layer, input/output shape,
parameter count and MAC count. This is an analytical estimate, not measured CPU latency.

## Frozen fairness protocol

Exactly 3,200 B2 training source paths and 1,616 normal initial training samples are used.
The same 570 validation source paths generate exactly 855 frozen trials, in the original
order with original conditions, role assignments, degradation RNG and JPEG95 processing.
No new training data or augmentation is introduced. `pre_cropped=True` remains: no face
detector or central crop changes. Original 128x128 grayscale preprocessing and quality
measurements are used for every model's retake decision. CNN color preprocessing separately
resizes the same decoded initial images with the original interpolation rule and converts
BGR→RGB, CHW, /255. D0/D1 grayscale/color descriptors are computed from the original
prepared decoded images, not from the CNN resized tensors; this preserves rounding parity.

Existing filename/decoded-pixel components exclude validation-connected images from
training. All component memberships and training source/pair rows are exported. This does
not establish verified biometric subject independence. No official evaluation images are
scored. The prior development selection of B2 and F1 means these remain exploratory
development comparisons, not independent final-test estimates.

Brightness and sharpness thresholds are calibrated using the unchanged original formula
on all three B2 **training initial** conditions. The classifier uses normal initial samples
only. No new quality metric, confidence retake, extra attempt or model fusion is added.
The same low-brightness/Laplacian-variance policy selects at most one retake; a poor retake
is still classified exactly as before.

## Training, early stopping and calibration

Fixed CNN settings: AdamW, learning rate .001, weight decay .0001, batch 32, maximum 50
epochs, patience 8, full float32, no scheduler, no augmentation. Class-weighted cross-entropy
uses weights n/(2*n_class) computed from the current fitting subset only. No architecture,
learning rate, epoch or threshold is chosen using the frozen 855 development trials.

1. Use GroupKFold3 on the normal training component IDs for OOF calibration folds.
2. Inside each OOF fitting pool, use a deterministic component GroupShuffleSplit with
   approximately 20% of components for early stopping. Split seed is42+fold; the first
   two-class split among 20 deterministic candidates is used. The OOF calibration components
   are excluded from both early stopping and fitting.
3. Train a fresh CNN on the inner fitting subset. Select the best epoch by inner weighted
   cross-entropy, stopping after 8 unimproved epochs or 50. Export inner loss/ACER curves.
4. Reinitialize and refit on the complete OOF fitting pool for exactly that chosen epoch
   count, then predict its held-out OOF calibration rows. Thus even early-stop selection
   cannot use the OOF calibration labels.
5. Aggregate exactly one OOF probability per normal training row. Select the threshold
   minimizing OOF ACER, breaking ties by closeness to .5 and then lower threshold. Replay
   is probability >= threshold. Export all calibration candidates and OOF rows.
6. Set final epochs to the median of the three fold best epochs. Reinitialize and refit
   on **all 1,616 normal training rows**, using all-training class counts, for that fixed
   count. Transfer the OOF threshold to the final model. No development calibration follows.

Each seed therefore requires three selection fits, three fold refits and one final refit.
Fold training seeds are base_seed+1000*fold; the final refit uses the base seed. The fold
partitions are identical across seeds. OOF calibration is training-only, but probability
calibration can shift when transferring the threshold to a full-data refit; report this
limitation rather than recalibrating on development.

PyTorch deterministic algorithms, fixed Python/NumPy/Torch seeds and disabled cuDNN
benchmarking are recorded. See [PyTorch reproducibility guidance](https://github.com/pytorch/pytorch/blob/main/docs/source/notes/randomness.md).
Identical results across different PyTorch versions, devices or hardware are not promised.
Checkpoints use state dictionaries and explicit `weights_only=True` loading; see
[PyTorch serialization documentation](https://docs.pytorch.org/docs/stable/notes/serialization).

## Verified reuse and reference evidence

The supplied local project contains no saved Phase 3 F0/F1 run artifacts. Your supplied
F1 values—BA 83.44%, APCER 17.54%, BPCER 15.57%, before ACER 29.87%, after ACER 16.56%,
approximately 22.69 ms and 52.43 KB—remain **supplied reference values**, not fabricated saved
evidence. Their status is recorded in `phase4/REFERENCE_VERIFICATION.json`.

Where a Phase 3 export is available, reuse requires its completion checksums, numerical
environment, frozen manifests, historical implementation source hashes, pair rows, CV
memberships, quality thresholds and validation image hashes/order to match. Only then is
the user's saved F0/F1 model loaded. Otherwise the runner reports the reason and performs
the exact reproducible Phase 3 training-only C search/refit. No older incompatible model
from a different partition is silently substituted.

Saved predictions are retained and checked against the new CPU predictions. Historical
latency is never reused for performance comparisons. `F1_reference_verification.json`
compares supplied classification rates with measured D1 rates and states whether saved
Phase 3 artifacts were verified. Historical model sizes use unspecified KB units; new
reports provide exact bytes. Differing historical evidence is reported, not invented.

## CPU benchmarking and outputs

All three models run on the **same Kaggle CPU**, two Torch/OpenCV/BLAS threads and batch
one. Each model receives 20 warm-up calls per method, using the same first 20 validation
trials in order. Warm-up timings are discarded; the original evaluation loop then measures
all 855 trials. Input disk reads are outside timers. A CNN's GPU training speed is never
presented as CPU inference superiority.

Preparation time includes descriptor extraction or CNN RGB resizing/tensor conversion.
Core inference includes scaler+SVM decision/predict or CNN forward+softmax+threshold.
Complete processing also includes grayscale resizing, original quality checks and the
selected-frame processing. A retake includes initial quality assessment and final image
classification. Camera acquisition and human recapture delays are excluded. Mean, median
and 95th-percentile timings are exported by condition/method/scope. Cache state, fixed model
order and shared-host load can still affect timings; these are software benchmarks.

Reports cover APCER/BPCER/ACER/BA, ROC-AUC, normal/dim/blur and overall results, before/after
retake, confusion counts, genuine/spoof retake rates, ROC and normal-deviate DET plots,
training loss/inner ACER curves, serialized final model sizes, CPU RAM and GPU training
memory. Fresh-worker peak CPU RAM includes training, model loading, plotting and evaluation; parent cache construction is sampled separately. It is not an
inference-only RAM estimate. Reused SVMs report zero new fitting time and retain available
historical fitting duration separately. SVM trainable neural parameter counts are not applicable.

Paired component bootstrap uses 1,000 identical component resamples, seed42, relative to D1.
It covers APCER/BPCER/ACER/BA and paired differences, with valid replicate counts. These
are conditional on fitted models, not training-seed/population guarantees. Separate fixed
seed variability is reported without selecting a best seed. Security and usability errors
are interpreted jointly; there is no automatic winner selected solely by balanced accuracy.

Outputs include classification/resource/latency/AUC comparison CSVs, paired predictions,
bootstrap intervals, seed variability, per-model plots, epoch histories, component selection
plans, OOF calibration tables, final models/checkpoints, exact architecture/environment/
training records, source snapshots, checksums and `EXPERIMENT_REPORT.md` with measured tables.

## Cache, recovery and estimates

Images are streamed. Normal RGB uint8 data and exact float64 D0/D1 features are memory
mapped; minibatches alone move to the GPU. Cache manifests verify all artifact hashes and
bind to source, environment and configuration. Existing source audit/receipt evidence is
reused when file state matches; no repeated full decode audit is introduced. Raw images,
paired image caches and `.npy` tensors remain outside the result run and ZIP.

Each CNN stage keeps two rotating epoch checkpoint slots with an atomic checksum pointer.
Model/optimizer, best weights, patience counters, histories and Python/NumPy/Torch/CUDA/
DataLoader RNG state are recovered. Stage contexts bind split/settings/seed/code/environment.
Completed stages and completed configurations skip fitting. A mid-epoch interruption
restarts that epoch from the previous complete state. Intermediate ZIPs are published
every 5 epochs and after each configuration, with export on handled failures. Small model/
optimizer checkpoint tensors are included; large data/feature tensors are excluded.

Unmeasured planning estimates: **30–120 minutes for primary seed42 on GPU**, **1.5–5 hours
for all three GPU seeds**, and **2–10 hours for CPU-only seed42**. Storage, solver work,
actual early stopping and hardware can change these substantially. CUDA supports the CNN
training only; choose `[42]` first when runtime limits are tight. None of these estimates
is a measured Kaggle result.

## Software validation

Tests use synthetic images and tiny synthetic CNN fits, not the real dataset. They check
architecture dimensions/counts/MACs, original feature and RGB preprocessing parity, component
separation, training-only early stopping/OOF calibration, exact interrupted-vs-uninterrupted
epoch recovery, retake parity, warmed CPU timing, safe model reuse/fallback, completion
checksums, ZIP contents and self-contained notebook execution. Actual results are recorded
in `phase4/SOFTWARE_VALIDATION.json`. All pre-existing files are hash-frozen in
`phase4/PREEXISTING_FREEZE_SHA256.json`. Use a separate PyTorch environment to run
`python -B -m unittest discover -s tests -v`; existing requirements files are preserved.
