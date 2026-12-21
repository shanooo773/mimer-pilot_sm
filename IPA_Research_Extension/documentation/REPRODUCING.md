# Reproducing the completed work

Run commands from `IPA_Research_Extension`, so `src` imports resolve to this isolated contribution. Read saved `results/phase*/.../requirements-resolved.txt` and `environment.json` for the exact recorded run environments. The common requirements are in `requirements.txt`; notebook dependency checks list optional phase-specific packages. CNN execution additionally needs the recorded PyTorch environment. Use a separate virtual environment and do not upgrade dependencies automatically.

For result inspection without training:

```sh
python tools/verify_saved_results.py
```

The five Kaggle notebooks correspond to baseline, scaling, features, CNN and retake optimization. Select CPU/two threads for the SVM and policy phases; the CNN notebook supports GPU training and CPU benchmarking. Configure dataset and output paths in the notebook configuration cell. Read the matching original phase README in `documentation/methodology/` for exact protocol, dependencies, outputs and timing scope. Those historical documents retain their original relative-path examples; resolve project paths from this contribution root. Their earlier statements that reference outputs were unavailable describe the time they were written; the publication verification now checks the downloaded completed exports.

## Private inputs required for exact experiment replay

The publication copies deliberately remove per-person CSVs and private provenance snapshots from notebook source bundles. They are not self-contained dataset distributions. Original unsanitized notebooks, ZIPs and private metadata remain in the local extracted project, unchanged. Only authorized users with the dataset and private metadata can reproduce the exact frozen split.

1. Obtain lawful access to the same LCC-FASD mirror and resolve applicable usage terms independently. Do not upload the dataset or private manifests to this repository.
2. Consult `NOTEBOOK_PRIVATE_REQUIREMENTS.json` for the exact project-relative private files required by each notebook. Reconstruct a **private overlay folder** from your authorized original project/archived notebook bundle, preserving those relative paths. Some historical snapshots are metadata needed for exact source hashes; the list deliberately retains them privately too.
3. Set `IPA_PRIVATE_METADATA_ROOT` to that folder before executing the restoration cell. In Kaggle, use an access-controlled attached input; locally, use a folder outside the Git checkout. Set `os.environ['IPA_PRIVATE_METADATA_ROOT']` in the configuration cell if needed.
4. Run the appropriate notebook. Its original runner still validates frozen metadata and internal hashes. Publication-copy source hashes describe the sanitized bundle; original run/source hashes remain in the private originals. No claim is made that the publication copies are byte-identical historical executables.
5. Keep any newly generated models, manifests, source inventories, per-trial scores and result ZIPs private pending a separate publication review. Notebook export functions produce research archives that are **not automatically safe to publish**.

Notebook builders in `tools/` preserve the original development workflow and require the same private original layout. They may embed private manifests if run; do not commit regenerated notebooks without repeating the sanitization and decoded-bundle review. The shared `main.py` is the original prototype runner, not the entry point for all later experiments.

## Software checks

The existing regression suite uses synthetic fixtures and some tiny classifier/CNN fits. When desired, run `python -m unittest discover -s tests -v` in the appropriate dependency environment. It was **not rerun for this publication**, honoring the no-further-training instruction. Preserved `SOFTWARE_VALIDATION.json` files record earlier checks (including 103 tests in the Phase 5–6 report). Publication checks are separate: syntax compilation, notebook parsing and decoded-bundle review, saved result arithmetic, privacy/size checks, and Git scope verification. None trains a model.
