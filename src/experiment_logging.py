"""Small, exclusive-create JSON/CSV/Parquet exports and operation measurements."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import shutil
import time
from typing import Any, Iterator

import numpy as np
import pandas as pd

TRAINING_MODES = {
    "zero_shot", "linear_probe", "partial_fine_tuning", "full_fine_tuning", "from_scratch"
}
HISTORY_COLUMNS = [
    "model_name", "phase", "epoch", "train_loss", "val_loss", "train_accuracy", "val_accuracy",
    "train_macro_f1", "val_macro_f1", "learning_rate", "epoch_time_sec",
]
METRIC_COLUMNS = [
    "model_name", "phase", "experiment_id", "checkpoint_id", "initialization", "training_mode",
    "seed", "split", "dataset_revision", "dataset_split_id", "num_train_samples",
    "num_validation_samples", "accuracy", "macro_precision", "macro_recall", "macro_f1",
    "top5_accuracy", "training_time_sec", "feature_extraction_time_sec", "inference_time_sec",
    "num_inference_samples", "peak_vram_mb", "total_parameters", "trainable_parameters", "status",
]


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "detach"):
        return _plain(value.detach().cpu().tolist())
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return _plain(value.item())
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, float):
        if math.isnan(value):
            return None
        if not math.isfinite(value):
            raise ValueError("Infinite values cannot be exported.")
    return value


def save_run_config(config: Mapping[str, Any], path: str | Path) -> None:
    """Save flexible JSON configuration without replacing any existing file."""
    value = _plain(config)
    if value.get("training_mode") is not None and value["training_mode"] not in TRAINING_MODES:
        raise ValueError(f"training_mode must be one of {sorted(TRAINING_MODES)}.")
    encoded = json.dumps(value, indent=2, allow_nan=False) + "\n"
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        stream.write(encoded)


def save_run_metadata(metadata: Mapping[str, Any], path: str | Path) -> None:
    """Save arbitrary run metadata as exclusive-create JSON."""
    save_run_config(metadata, path)


def create_run(
    output_dir: str | Path, config: Mapping[str, Any], *, overwrite: bool = False,
    directory_name: str | None = None,
) -> Path:
    """Create <model_name>_<phase> and save its config and started status.

    phase must be train, eval or test. No identifiers or suffixes are generated.
    Existing directories raise unless overwrite=True explicitly replaces their
    contents. Do not run the same model/phase concurrently in one output_dir.
    directory_name optionally supplies a readable prompt-specific name while
    preserving the actual model_name in saved metadata.
    """
    model = config.get("model_name")
    phase = config.get("phase")
    if not isinstance(model, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", model):
        raise ValueError("model_name must be a nonempty name using letters, digits, underscores, dots or hyphens.")
    if phase not in ("train", "eval", "test"):
        raise ValueError("phase must be train, eval or test.")
    if config.get("training_mode") is not None and config["training_mode"] not in TRAINING_MODES:
        raise ValueError("Unknown training_mode.")
    json.dumps(_plain(config), allow_nan=False)
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    name = directory_name if directory_name is not None else f"{model.lower()}_{phase}"
    if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name):
        raise ValueError("directory_name must be a plain name using letters, digits, underscores, dots or hyphens.")
    run = root / name
    if run.is_symlink() or run.resolve().parent != root:
        raise ValueError("The model/phase directory must be directly inside output_dir.")
    if run.exists() and overwrite:
        shutil.rmtree(run)
    run.mkdir(exist_ok=False)
    save_run_metadata({"model_name": model, "phase": phase, "status": "started", "time_utc": _utc()},
                      run / "started.json")
    save_run_config(config, run / "config.json")
    return run


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def logged_run(
    output_dir: str | Path, config: Mapping[str, Any], *, overwrite: bool = False,
    directory_name: str | None = None,
) -> Iterator[Path]:
    """Log a named model/phase, recording errors including KeyboardInterrupt.

    Exceptions are recorded and re-raised. No artificial epoch history is created.
    Use one context around the notebook run, or create_run plus explicit metadata
    when execution spans several separately executed cells.
    """
    run = create_run(output_dir, config, overwrite=overwrite, directory_name=directory_name)
    try:
        yield run
    except BaseException as exc:
        save_run_metadata({"model_name": config["model_name"], "phase": config["phase"],
                           "status": "failed", "time_utc": _utc(),
                           "error_type": type(exc).__name__, "error": str(exc)}, run / "failed.json")
        raise
    else:
        save_run_metadata({"model_name": config["model_name"], "phase": config["phase"],
                           "status": "completed", "time_utc": _utc()}, run / "completed.json")


def _records(value: Any) -> list[dict]:
    if isinstance(value, pd.DataFrame):
        value = value.to_dict(orient="records")
    elif isinstance(value, Mapping):
        value = [value]
    value = _plain(value)
    if not isinstance(value, list) or not value or any(not isinstance(r, dict) for r in value):
        raise ValueError("Expected a nonempty record, list of records or DataFrame.")
    return value


def _required(records: list[dict], fields: tuple[str, ...]) -> None:
    for record in records:
        if any(record.get(field) is None or record.get(field) == "" for field in fields):
            raise ValueError(f"Each record requires {fields}.")


def _table(records: list[dict], path: str | Path, columns: list[str]) -> None:
    target = Path(path)
    suffix = target.suffix.lower()
    if suffix not in (".json", ".csv", ".parquet"):
        raise ValueError("Output extension must be .json, .csv or .parquet.")
    records = [{**dict.fromkeys(columns), **record} for record in records]
    # Serialize/construct before reserving the path; failed writes still leave an
    # exclusive file, so they cannot silently be replaced by a subsequent run.
    encoded = json.dumps(records, indent=2, allow_nan=False) if suffix == ".json" else None
    if suffix == ".csv":
        records = [{k: json.dumps(v, allow_nan=False) if isinstance(v, (dict, list)) else v
                    for k, v in row.items()} for row in records]
    frame = pd.DataFrame.from_records(records)
    target.parent.mkdir(parents=True, exist_ok=True)
    if suffix == ".json":
        with target.open("x", encoding="utf-8") as stream:
            stream.write(encoded + "\n")
    elif suffix == ".csv":
        with target.open("x", encoding="utf-8", newline="") as stream:
            frame.to_csv(stream, index=False, na_rep="")
    else:
        with target.open("xb") as stream:
            frame.to_parquet(stream, index=False, engine="pyarrow")


def save_training_history(history: Any, path: str | Path) -> None:
    """Export epoch records plus optional columns; non-applicable columns are null."""
    records = _records(history)
    _required(records, ("model_name", "phase", "epoch"))
    seen = set()
    for row in records:
        if isinstance(row["epoch"], bool) or not isinstance(row["epoch"], int) or row["epoch"] < 0:
            raise ValueError("epoch must be a nonnegative integer.")
        if row["phase"] != "train":
            raise ValueError("Training history requires phase='train'.")
        key = (row["model_name"], row["epoch"])
        if key in seen:
            raise ValueError("Duplicate model/epoch in training history.")
        seen.add(key)
    _table(records, path, HISTORY_COLUMNS)


def save_metrics(metrics: Any, path: str | Path) -> None:
    """Export one record per model/phase/split; JSON preserves nested evaluation data."""
    records = _records(metrics)
    _required(records, ("model_name", "phase", "split"))
    seen = set()
    for row in records:
        if row["split"] not in ("train", "validation", "test"):
            raise ValueError("split must be train, validation or test.")
        if row.get("training_mode") is not None and row["training_mode"] not in TRAINING_MODES:
            raise ValueError("Unknown training_mode.")
        if row["phase"] not in ("train", "eval", "test"):
            raise ValueError("phase must be train, eval or test.")
        key = (row["model_name"], row["phase"], row["split"])
        if key in seen:
            raise ValueError("Duplicate result for the same model, phase and evaluated split.")
        seen.add(key)
    _table(records, path, METRIC_COLUMNS)


def save_predictions(predictions: Any, path: str | Path, *, num_classes: int = 37) -> None:
    """Export image-level records, preferably Parquet with native list class_scores.

    Scores must have an explicit score_type: logits, probabilities or similarity.
    The confidence field is reserved for probabilities and is never derived here.
    """
    if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes < 2:
        raise ValueError("num_classes must be an integer >= 2.")
    records = _records(predictions)
    fields = ("model_name", "phase", "sample_id", "split", "true_label", "predicted_label")
    _required(records, fields)
    seen = set()
    for row in records:
        if row["split"] not in ("train", "validation", "test"):
            raise ValueError("split must be train, validation or test.")
        if row["phase"] not in ("train", "eval", "test"):
            raise ValueError("phase must be train, eval or test.")
        for field in ("model_name", "sample_id"):
            if not isinstance(row[field], str):
                raise ValueError(f"{field} must be a string.")
        for field in ("true_label", "predicted_label"):
            if isinstance(row[field], bool) or not isinstance(row[field], int) or not 0 <= row[field] < num_classes:
                raise ValueError(f"{field} must be a valid integer class index.")
        key = (row["model_name"], row["phase"], row["split"], row["sample_id"])
        if key in seen:
            raise ValueError("Duplicate sample prediction within a model/phase/split.")
        seen.add(key)
        score_type = row.get("score_type")
        if score_type is not None and score_type not in ("logits", "probabilities", "similarity"):
            raise ValueError("score_type must be logits, probabilities or similarity.")
        if row.get("class_scores") is not None:
            scores = np.asarray(row["class_scores"])
            if score_type is None:
                raise ValueError("class_scores require an explicit score_type.")
            if scores.shape != (num_classes,) or scores.dtype.kind not in "iuf" or not np.isfinite(scores).all():
                raise ValueError(f"class_scores must contain {num_classes} finite numeric values.")
            if score_type == "probabilities" and (
                np.any((scores < 0) | (scores > 1)) or not np.isclose(scores.sum(), 1, atol=1e-5)
            ):
                raise ValueError("Probability scores must lie in [0, 1] and sum to 1.")
        if row.get("confidence") is not None:
            confidence = row["confidence"]
            if score_type != "probabilities" or isinstance(confidence, bool) or not isinstance(
                confidence, (int, float)
            ) or not 0 <= confidence <= 1:
                raise ValueError("confidence requires score_type='probabilities' and a value in [0, 1].")
    _table(records, path, list(fields))


@contextmanager
def measure_operation(device: Any = "cpu") -> Iterator[dict[str, float | None]]:
    """Measure one operation with perf_counter and optional CUDA allocated-memory peak.

    CUDA is synchronized before/after and peak stats reset at entry. Peak memory
    is absolute allocated MiB (bytes / 1024**2), including resident model tensors,
    not reserved memory or total process VRAM. CPU memory is None. Torch is only
    imported for CUDA measurements. Use separate, non-nested contexts for feature
    extraction, training and inference; nested CUDA contexts would reset the peak.
    Results are populated even if the body raises. Warm-up is the caller's job.
    """
    name = str(device)
    cuda = None
    if name == "cuda" or name.startswith("cuda:"):
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("CUDA measurements require PyTorch.") from exc
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable; use device='cpu'.")
        cuda = torch.cuda
        cuda.synchronize(device)
        cuda.reset_peak_memory_stats(device)
    elif name != "cpu":
        raise ValueError("device must be cpu, cuda or cuda:<index>.")
    measurement = {"duration_sec": None, "peak_vram_mb": None}
    start = time.perf_counter()
    try:
        yield measurement
    finally:
        if cuda is not None:
            cuda.synchronize(device)
        measurement["duration_sec"] = time.perf_counter() - start
        if cuda is not None:
            measurement["peak_vram_mb"] = cuda.max_memory_allocated(device) / 1024**2
