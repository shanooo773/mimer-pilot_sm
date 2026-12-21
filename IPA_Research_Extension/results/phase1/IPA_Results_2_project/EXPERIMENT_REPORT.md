# Paired baseline experiments

A and B validate on different samples (873 versus 855 paired trials). Differences cannot be attributed solely to leakage correction: training membership, calibration, CV folds and selected C can also differ. Neither split is a newly pristine independent test or verified subject-independent split.

Both protocols preserve the approved 1,370 source paths. A retains 788/582 sources; B uses 800/570. B binds [linked-ID-A] and [linked-ID-B] into one component, including inner CV. Calibration reads only each outer training partition.

Source preparation, JPEG encoding, face normalization, LBP, StandardScaler, class-balanced LinearSVC and retake logic are unchanged. Simulated retakes and correlated frames do not establish real user benefit or verified subject independence.

metrics_summary.csv preserves the historical rounded format; metrics_detailed.csv recomputes rates and confusion counts from the same original decisions. Balanced accuracy = 100 - ACER. Retake rates are reported overall and by class. Confusion matrices use live/replay row and column order.

Resource measurements use fresh CPU workers. Training duration includes C search and final fit; other phases are separate. Peak memory is whole-worker high-water RSS, including native libraries and plotting. Latency is original CPU wall inference time excluding disk reads; hardware and library differences prevent direct speed claims against historical timings.

Historical command lines and full original environment were not recorded; the three configurations follow the approved reconstruction. Historical metric differences are exported without an accuracy pass/fail claim. Official evaluation is never fitted or scored.
