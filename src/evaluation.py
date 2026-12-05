"""Model-independent metrics in [0, 1], always using the complete class axis."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

NUM_CLASSES = 37
METRIC_NAMES = ("accuracy", "macro_precision", "macro_recall", "macro_f1", "top5_accuracy")


def _array(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _labels(value: Any, num_classes: int, name: str) -> np.ndarray:
    if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes < 2:
        raise ValueError("num_classes must be an integer >= 2.")
    array = _array(value)
    if array.ndim != 1 or array.size == 0 or array.dtype.kind not in "iu":
        raise ValueError(f"{name} must be a nonempty 1D array of integer class indices.")
    if np.any((array < 0) | (array >= num_classes)):
        raise ValueError(f"{name} must contain indices in [0, {num_classes}).")
    return array


def _pair(y_true: Any, y_pred: Any, num_classes: int) -> tuple[np.ndarray, np.ndarray]:
    truth = _labels(y_true, num_classes, "y_true")
    prediction = _labels(y_pred, num_classes, "y_pred")
    if len(truth) != len(prediction):
        raise ValueError("y_true and y_pred must have equal lengths.")
    return truth, prediction


def calculate_top_k_accuracy(
    y_true: Any, scores: Any, k: int = 5, *, num_classes: int = NUM_CLASSES
) -> float:
    """Rank finite logits, probabilities or similarities; ties favor higher indices.

    Uses all classes when k exceeds num_classes (e.g. a small synthetic task).
    Does not normalize scores or infer probabilities.
    """
    truth = _labels(y_true, num_classes, "y_true")
    values = _array(scores)
    if values.shape != (len(truth), num_classes) or values.dtype.kind not in "iuf":
        raise ValueError(f"scores must have numeric shape ({len(truth)}, {num_classes}).")
    if not np.isfinite(values).all():
        raise ValueError("scores must be finite.")
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer.")
    top = np.argsort(values, axis=1, kind="stable")[:, -min(k, num_classes):]
    return float(np.mean(np.any(top == truth[:, None], axis=1)))


def get_per_class_metrics(
    y_true: Any, y_pred: Any, *, num_classes: int = NUM_CLASSES
) -> dict[str, list]:
    """Return precision, recall, F1 and support in class-index order; zero_division=0."""
    truth, prediction = _pair(y_true, y_pred, num_classes)
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, prediction, labels=np.arange(num_classes), zero_division=0
    )
    return {"class_indices": list(range(num_classes)), "precision": precision.tolist(),
            "recall": recall.tolist(), "f1": f1.tolist(), "support": support.tolist()}


def get_confusion_matrix(
    y_true: Any, y_pred: Any, normalize: str | None = None, *, num_classes: int = NUM_CLASSES
) -> np.ndarray:
    """Rows are true classes, columns predictions; normalize is None/true/pred/all."""
    truth, prediction = _pair(y_true, y_pred, num_classes)
    if normalize not in (None, "true", "pred", "all"):
        raise ValueError("normalize must be None, 'true', 'pred' or 'all'.")
    return confusion_matrix(truth, prediction, labels=np.arange(num_classes), normalize=normalize)


def evaluate_predictions(
    y_true: Any, y_pred: Any, scores: Any = None, *, num_classes: int = NUM_CLASSES
) -> dict[str, Any]:
    """Calculate scalar metrics plus per-class metrics and the full confusion matrix.

    Absent classes contribute zero to macro metrics, consistently across subsets.
    top5_accuracy is None when no scores are supplied. Predictions remain the
    caller's decisions; scores need not have matching argmax (e.g. calibrated rules).
    """
    truth, prediction = _pair(y_true, y_pred, num_classes)
    per_class = get_per_class_metrics(truth, prediction, num_classes=num_classes)
    return {
        "accuracy": float(accuracy_score(truth, prediction)),
        "macro_precision": float(np.mean(per_class["precision"])),
        "macro_recall": float(np.mean(per_class["recall"])),
        "macro_f1": float(np.mean(per_class["f1"])),
        "top5_accuracy": None if scores is None else calculate_top_k_accuracy(
            truth, scores, num_classes=num_classes
        ),
        "per_class": per_class,
        "confusion_matrix": get_confusion_matrix(truth, prediction, num_classes=num_classes).tolist(),
    }


def aggregate_results(
    results: Sequence[Mapping[str, Any]], metric_names: Sequence[str] = METRIC_NAMES
) -> dict[str, dict[str, float | int | None]]:
    """Aggregate explicitly grouped seed runs, using population std (ddof=0).

    None values are excluded and num_runs counts measured values for each metric.
    Missing keys and nonfinite values are errors. Never group runs automatically.
    Configuration fields, when present, must agree; callers must also ensure any
    notebook-specific settings agree before supplying a group.
    """
    if not results:
        raise ValueError("At least one run is required.")
    configuration_fields = {
        "experiment_id", "model_name", "phase", "checkpoint_id", "initialization", "training_mode",
        "dataset_revision", "split_id", "dataset_split_id", "split", "num_train_samples",
        "num_validation_samples", "hyperparameters", "prompt_config", "images_per_class",
        "unfrozen_layers", "epochs", "batch_size",
    }
    for field in configuration_fields:
        if any(field in r for r in results):
            if any(field not in r for r in results) or any(r[field] != results[0][field] for r in results):
                raise ValueError(f"Cannot aggregate different configurations: {field}.")
    aggregated = {}
    for name in metric_names:
        if any(name not in result for result in results):
            raise ValueError(f"Missing metric: {name}.")
        values = [result[name] for result in results if result[name] is not None]
        if any(isinstance(v, (bool, str)) or np.ndim(v) != 0 for v in values):
            raise ValueError(f"{name} must contain numeric scalar values or None.")
        values = np.asarray(values, dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{name} must contain finite values.")
        aggregated[name] = {
            "mean": float(values.mean()) if values.size else None,
            "std": float(values.std(ddof=0)) if values.size else None,
            "min": float(values.min()) if values.size else None,
            "max": float(values.max()) if values.size else None,
            "num_runs": int(values.size),
        }
    return aggregated
