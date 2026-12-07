# Oxford-IIIT Pet: zero-shot vs trained

The local research plan is in `data/experiments.md`; the assignment requirements are in
`assignment.md`. Shared code covers dataset management, evaluation and logging.
Model loading, transforms, prompts, training, embeddings and plots stay in each
experiment's notebooks.

## Experiment notebooks

- [Experiment 01: zero-shot model benchmark](experiments/01_zero_shot_benchmark/experiment.ipynb)
  compares five frozen, pinned checkpoints and exports reusable image embeddings.
- [Experiment 02: prompt engineering](experiments/02_prompt_engineering/experiment.ipynb)
  compares five prompt strategies on those embeddings and selects prompts using
  validation macro F1 only.
- [Experiment 03: supervised architecture benchmark](experiments/03_supervised_architecture_benchmark/03-comparison.ipynb).
- [Experiment 04: impact of pretraining](experiments/04_impact_of_pretraining/04-comparison.ipynb).
- [Experiment 05: label efficiency](experiments/05_label_efficiency/experiment.ipynb)
  compares frozen ResNet-34, EfficientNet-B0 and SigLIP B/16 linear probes at
  seven training-label budgets with three matched, nested subset seeds.

Experiment 01 has been executed on an NVIDIA GeForce RTX 5070 Laptop GPU.
The validation-selected SigLIP B/16 achieved **94.44% test accuracy** and
**94.41% macro F1** with the predefined species-aware prompt. See its executed
notebook and [complete model comparison](experiments/01_zero_shot_benchmark/results/model_comparison.csv).
The notebook includes repeated latency measurements, paired bootstrap intervals,
confusion matrices, attention-pooling maps, and a visual review of 50 sampled errors.
The review is explicitly LLM-assisted, not independently verified human annotation.

Experiment 02 is also executed: **25 validation** and **14 unique test** prompt
configurations. Ensembles won validation selection for four models; SigLIP retained
the predefined species-aware prompt and remains the overall winner. Added breed
descriptions reduced validation accuracy against species-aware prompts in all five
models. The [held-out prompt table](experiments/02_prompt_engineering/results/test_comparison.csv)
and [paired intervals](experiments/02_prompt_engineering/results/paired_accuracy_intervals.csv)
show that ensemble gains over species context are small (0.14–0.49 percentage
points), with most intervals including zero. All species-aware cached predictions
and logits exactly match Experiment 01. Selection uses 736 distinct validation
labels; no target training examples are used to fit weights.

Experiment 05 is executed: **252 validation fits** and **63 held-out evaluations**
across ResNet-34, EfficientNet-B0 and SigLIP B/16. At all 2,944 training labels,
test accuracies are **91.61%, 92.70% and 94.11%**, respectively. None of the
tested label budgets exceeds the validation-selected zero-shot SigLIP baseline
(94.44%) in mean accuracy. The full-data SigLIP difference is −0.33 percentage
points, with a paired 95% bootstrap interval of [−1.06, +0.38]. Its zero-shot
advantage is therefore an observed difference with uncertainty, not a demonstrated
superiority over the full-data probe. EfficientNet-B0 leads the one-shot probes.
See the [learning curves](experiments/05_label_efficiency/results/learning_curve_summary.csv),
[baseline-specific crossovers](experiments/05_label_efficiency/results/crossovers.csv)
and the executed notebook's conclusion and 50-error LLM-assisted visual review.
All probe selections also use the shared 736 validation labels. The three full-data
seed runs intentionally use identical data and a deterministic solver.

Model weights and feature caches stay ignored under `artifacts/`; the run configs,
metrics, predictions, figures and notebook outputs are tracked. A fresh clone
must regenerate the ignored caches by running Experiment 01 first.
Experiments 01–05 are implemented here. Experiment 05 needs Experiment 01's
SigLIP validation/test feature caches and baseline predictions; it does not need
Experiments 03, 04 or 06. Its CNN weights and RGB preprocessing are explicit,
and classifier regularization is chosen using validation macro F1 before test.
Its source-lineage fingerprints recognize renamed Experiment 01 runs without
changing the recorded protocol or measurements. New work uses the current
shared logging API; historical Experiment 05 run records remain unchanged.

To reproduce in the locked environment, register the kernel as below, then run:

```bash
uv run --extra notebook python scripts/execute_notebook.py experiments/01_zero_shot_benchmark/experiment.ipynb
uv run --extra notebook python scripts/execute_notebook.py experiments/02_prompt_engineering/experiment.ipynb
uv run --extra notebook python scripts/execute_notebook.py experiments/05_label_efficiency/experiment.ipynb
```

The runner saves outputs after each cell and preserves failure outputs. Execution
registries name exact completed runs so interrupted work can reuse them, retaining
original measurements. With caches absent, Experiment 01 performs new inference.
Validation decisions are saved before held-out evaluation; test scores must never
be used to revise models or prompts.

## Setup and notebook imports

From the repository root, install the isolated environment and editable package:

```powershell
uv sync --extra test --extra notebook
uv run --extra notebook python -m ipykernel install --user --name pet-research --display-name "Pet research"
```

Select that kernel in Jupyter. The editable installation makes `from src...`
work in nested experiment directories, without absolute paths or `sys.path`
changes. `uv.lock` fixes dependency versions. The `notebook` extra supplies
PyTorch, the kernel, execution tools and all five models' libraries.
For a specific CUDA build, install the appropriate PyTorch build in this same
environment. Without uv: `python -m pip install -e ".[test,notebook]"`.

## Shared infrastructure

`src/dataset.py` loads `timm/oxford-iiit-pet` at revision
`089695c834a7deb60505b7cc506672db1c31a6aa`, reuses the Hugging Face cache, and
preserves its original 37 breed indices and `label_cat_dog` species names. The
[dataset card](https://huggingface.co/datasets/timm/oxford-iiit-pet/blob/089695c834a7deb60505b7cc506672db1c31a6aa/README.md)
documents the schema; the implementation also checks the actual loaded data.

```python
from src.dataset import (
    load_dataset, generate_splits, load_splits, PetDataset,
    get_class_names, get_class_mapping, create_few_shot_subset,
)

official = load_dataset()  # First call downloads data; subsequent calls reuse it.
splits = generate_splits(official)  # Once only; existing definitions are validated.
splits = load_splits(official)      # Normal notebook use.
class_names = get_class_names()    # Score column i always corresponds to this list[i].
class_mapping = get_class_mapping()  # {index: {name, species}}

# Define image_transform in this notebook using the selected model's requirements.
train = PetDataset(official, "train", transform=image_transform)
validation = PetDataset(official, "validation", transform=image_transform)
test = PetDataset(official, "test", transform=image_transform)
few_shot = create_few_shot_subset(train, images_per_class=5, seed=42)
# images_per_class=None selects all available training images.

from torch.utils.data import DataLoader
loader = DataLoader(few_shot, batch_size=32, shuffle=True)
# Each batch contains image, label and sample_id.
```

Splits use stratified sampling of the **official training set**, seed 42, with
20% reserved for validation: **2,944 / 736 / 3,669** images. All 37 breeds are
present in each split. The test indices retain the entire official test split
and its original order. The committed JSON files contain original split indices,
stable identifiers (`timm/oxford-iiit-pet/<image_id>`), revision, seed, class counts
and a shared SHA-256 split identifier. `classes.json` preserves breed ordering and
species. Validation checks metadata and exact deterministic membership, including
cross-split ID uniqueness and complete official-training coverage.

Existing files are never silently regenerated. Incomplete, changed or incompatible
definitions raise an error. A deliberate alternative protocol requires a separate
`data_dir`, passed consistently to all dataset functions. Default paths are
resolved relative to this editable package, independent of notebook location.
Few-shot subsets accept only the training dataset, have exactly k images per
breed, and are nested for identical seeds and input datasets. Notebook authors
must also seed model initialization, shuffling and training themselves.

Use **validation only** for prompt, model, hyperparameter and checkpoint choices.
Use test only to evaluate finalized configurations and conduct the required error
analysis. Record validation labels used for selection separately from training
labels used for fitting. Creating a test DataLoader does not authorize tuning on it.

`src/evaluation.py` accepts sequences, NumPy arrays and PyTorch tensors:

```python
from src.evaluation import evaluate_predictions, get_confusion_matrix, aggregate_results

# y_true, y_pred and scores come from notebook inference in the same sample order.
metrics = evaluate_predictions(y_true, y_pred, scores=scores)
normalized_cm = get_confusion_matrix(y_true, y_pred, normalize="true")
# Group identical configurations first; only seeds should differ.
summary = aggregate_results(seed_results)
```

The result contains accuracy, macro precision/recall/F1, optional top-5 accuracy,
per-class precision/recall/F1/support, and a 37-by-37 confusion matrix (true rows,
predicted columns). All rates are fractions in [0, 1]. Every breed contributes to
macro metrics, including absent breeds with zero precision/recall/F1
(`zero_division=0`). Consequently, perfect predictions on a subset missing breeds
have accuracy 1 but can have macro metrics below 1. Top-5 is `None` without scores;
finite logits, probabilities and similarities are ranked directly. Exact ties
favor higher class indices. Score columns must follow `class_names`.

`get_per_class_metrics`, `get_confusion_matrix` and `calculate_top_k_accuracy` are
also available individually. `num_classes` defaults to 37; override it only for
synthetic checks or a separate task. Aggregation returns mean, population standard
deviation (`ddof=0`), minimum, maximum and measured `num_runs` for each scalar
metric. Null values are excluded and counted explicitly. It never groups runs;
it rejects differing known configuration fields, and callers must group any
additional notebook-specific settings themselves.

`src/experiment_logging.py` writes to paths supplied by the notebook. A compact
validation-evaluation example, after notebook inference, is:

```python
from pathlib import Path
from src.dataset import DATASET_REVISION
from src.experiment_logging import (
    logged_run, measure_operation, save_metrics, save_predictions,
    save_training_history, save_run_metadata,
)

# Relative to this experiment notebook's working directory.
output_dir = Path("results")
loader = DataLoader(validation, batch_size=32, shuffle=False)
config = {
    "experiment_id": "01", "model_name": model_name, "phase": "eval",
    "checkpoint_id": checkpoint_id, "initialization": "pretrained",
    "training_mode": "zero_shot", "seed": 42,
    "dataset_revision": DATASET_REVISION,
    "dataset_split_id": splits["train"]["split_id"],
    "num_train_samples": 0, "num_validation_samples": len(validation),
    "prompt_config": prompt_config, "device": str(device),
    "hyperparameters": {"batch_size": 32},
    # Include preprocessing, library versions, hardware and other relevant settings.
}

with logged_run(output_dir, config) as run:
    with measure_operation(device) as inference:
        # infer_in_notebook is a notebook-defined function, not a shared helper.
        y_true, y_pred, scores, sample_ids = infer_in_notebook(loader)
    metrics = evaluate_predictions(y_true, y_pred, scores)
    save_metrics({
        **config, **metrics, "split": "validation",
        "training_time_sec": None, "feature_extraction_time_sec": None,
        "inference_time_sec": inference["duration_sec"],
        "peak_vram_mb": inference["peak_vram_mb"],
        "num_inference_samples": len(y_true), "status": "completed",
    }, run / "validation_metrics.json")
    save_predictions([
        {"model_name": model_name, "phase": "eval", "sample_id": sample_id, "split": "validation",
         "true_label": int(truth), "predicted_label": int(prediction),
         "class_scores": row_scores, "score_type": "similarity"}
        for sample_id, truth, prediction, row_scores in zip(sample_ids, y_true, y_pred, scores)
    ], run / "validation_predictions.parquet")
```

Set `score_type` to the actual notebook output: `logits`, `probabilities`, or
`similarity`. No conversion or calibration is performed. `confidence` is optional
and reserved for probability values. Probability score vectors must be normalized;
raw similarities and logits must retain their own score type.

Directories use only the model name and phase, such as `alexnet_train` and
`alexnet_eval`. Held-out test evaluations use `alexnet_test`. Configurations require
`model_name` and `phase` (`train`, `eval` or `test`).
There are no generated execution identifiers, timestamps or random suffixes in
directory names. Each directory contains `config.json` and `started.json`; the context
adds `completed.json` or `failed.json` and re-raises errors, including interrupts.
A killed kernel leaves the started record for later reconciliation. For runs
spanning separate cells, use `create_run(output_dir, config)` and save explicit
completion/failure metadata with `save_run_metadata`. Existing directories raise
by default. Pass `overwrite=True` to `create_run` or `logged_run` to explicitly
replace the contents of the same model/phase directory, including stale status
and epoch files. The AlexNet notebook uses this option for repeat execution.
Use a separate human-named output directory when retaining another configuration
or seed. Do not run the same model/phase concurrently in the same output directory.
Individual export functions refuse to overwrite existing files. Save training histories
once at completion, or use distinct epoch/shard filenames for incremental saves.

Output conventions:

- Configurations and metadata: JSON, including flexible experiment-specific fields.
- Epoch history: `save_training_history(history, path)` writes CSV (also supports
  JSON/Parquet), with common loss/accuracy/F1/LR/time columns and extra columns.
  Zero-shot runs need no history file.
- Final metrics: `save_metrics(records, path)` writes JSON/CSV/Parquet with one
  record per model, phase and evaluated split. JSON preserves nested per-class metrics and
  confusion matrices; CSV encodes nested fields as JSON strings. Use distinct
  files per split in each run. Combining files across runs is notebook work.
- Individual predictions: `save_predictions(records, path)` writes Parquet
  (recommended), JSON or CSV. Required columns are model name, phase, sample ID, split, true
  label and predicted label; all 37 scores, their type and other fields are optional.
  Parquet preserves native score lists.
- Unavailable values: JSON/Parquet nulls or empty CSV cells. Measurements are never
  fabricated. Scalar result fields and extra experiment-specific columns survive
  export. Table inputs may be records or pandas DataFrames.

Supported training modes are `zero_shot`, `linear_probe`, `partial_fine_tuning`,
`full_fine_tuning`, and `from_scratch`.

Measure training, feature extraction and inference in **separate**
`measure_operation(device)` contexts. CPU uses `perf_counter` and reports null GPU
memory. CUDA synchronizes at both boundaries and resets peak allocated-memory
statistics before starting. Peak memory is absolute allocated MiB, including
resident model tensors, not reserved memory; the historical column name is
`peak_vram_mb`. Warm up separately, use matching hardware/batch sizes, and do not
nest CUDA measurements or run concurrent measured operations on the same device.
Cached feature extraction is counted once, separately from classifier training.

Each experiment owns its `experiment.ipynb`, `logs/`, `results/`, `figures/` and
`artifacts/`. Store checkpoints and cached embeddings in that experiment's
`artifacts/`; these and downloaded data/environments/caches are ignored by Git.
Experiments 01 and 02 use the same readable model/phase naming: validation outputs
end in `_eval`, held-out outputs in `_test`. Experiment 02 adds the prompt name,
for example `results/clip_b32_ensemble_test/`. Cross-model summaries use
`summary_eval/` and `summary_test/`. Earlier sessions and failures are retained
with `_previous_1`, `_previous_2`, or `_failed` suffixes. Notebook writers use
`logged_run(..., directory_name="clip_b32_ensemble_test")` for prompt-specific
folders while preserving the actual `model_name` in configurations.
Split definitions, configs, metrics, logs and figures remain trackable. The
existing ignore rule for `experiments.md` has been preserved.

## Verification

```powershell
uv run --extra test python -m pytest -q
# Once the pinned dataset is cached, opt into the real-data check (no download):
$env:PET_RUN_INTEGRATION = "1"
uv run --extra test python -m pytest -q -m integration
```

Tests use synthetic evaluation/logging records and a synthetic dataset with the
official schema and sizes. Real-data checks are opt-in. PyTorch interoperability
and actual CUDA tests skip when their dependencies/hardware are unavailable;
CUDA synchronization/reset ordering also has a dependency-free mock test.
No model weights are downloaded and no experiments are trained by these tests.
