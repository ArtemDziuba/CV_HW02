import json
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.experiment_logging import (
    create_run, create_run_id, logged_run, measure_operation, save_metrics,
    save_predictions, save_run_config, save_run_metadata, save_training_history,
)


def test_config_round_trip_and_exclusive_write(tmp_path):
    path = tmp_path / "nested" / "config.json"
    config = {"experiment_id": "01", "training_mode": "zero_shot", "seed": np.int64(42),
              "prompt_config": {"templates": ["A photo"]}, "device": "cpu",
              "custom": np.array([1, 2]), "unavailable": None}
    save_run_config(config, path)
    read = json.loads(path.read_text())
    assert read["custom"] == [1, 2] and read["seed"] == 42
    assert read["unavailable"] is None
    assert read["prompt_config"] == config["prompt_config"]
    with pytest.raises(FileExistsError):
        save_run_config({"different": True}, path)
    assert json.loads(path.read_text()) == read
    save_run_metadata({"status": "failed", "error": "example"}, tmp_path / "metadata.json")
    with pytest.raises(ValueError, match="training_mode"):
        save_run_config({"training_mode": "unknown"}, tmp_path / "bad.json")


def test_run_reservation_and_failure_lifecycle(tmp_path):
    assert len({create_run_id() for _ in range(100)}) == 100
    run = create_run(tmp_path, {"seed": 42}, run_id="reserved")
    assert json.loads((run / "config.json").read_text())["run_id"] == "reserved"
    assert json.loads((run / "started.json").read_text())["status"] == "started"
    with pytest.raises(FileExistsError):
        create_run(tmp_path, {}, run_id="reserved")
    for bad in ("../other", "", "..", "a/b", "C:\\other"):
        with pytest.raises(ValueError):
            create_run(tmp_path, {}, run_id=bad)
    with logged_run(tmp_path, {"training_mode": "zero_shot"}) as completed:
        assert (completed / "config.json").is_file()
    assert (completed / "completed.json").exists()
    assert not (completed / "history.csv").exists()
    with pytest.raises(KeyboardInterrupt):
        with logged_run(tmp_path, {}, run_id="interrupted"):
            raise KeyboardInterrupt("stop")
    failed = json.loads((tmp_path / "interrupted" / "failed.json").read_text())
    assert failed["status"] == "failed" and failed["error_type"] == "KeyboardInterrupt"


@pytest.mark.parametrize("extension", ["json", "csv", "parquet"])
def test_metrics_round_trip_and_no_overwrite(tmp_path, extension):
    record = {"run_id": "a", "experiment_id": "05", "split": "validation", "accuracy": 0.7,
              "training_mode": "linear_probe", "images_per_class": 5,
              "seed": 42, "status": "completed", "extra": "preserved"}
    path = tmp_path / "results" / f"metrics.{extension}"
    save_metrics(record, path)
    if extension == "json":
        read = json.loads(path.read_text())[0]
        assert read["peak_vram_mb"] is None
    else:
        frame = pd.read_csv(path) if extension == "csv" else pd.read_parquet(path)
        assert frame["peak_vram_mb"].isna().all()
        read = frame.iloc[0].to_dict()
    assert read["accuracy"] == 0.7 and read["extra"] == "preserved"
    assert read["images_per_class"] == 5
    with pytest.raises(FileExistsError):
        save_metrics(record, path)
    with pytest.raises(ValueError, match="Duplicate result"):
        save_metrics([record, record], tmp_path / f"bad.{extension}")


def test_training_history(tmp_path):
    history = [{"run_id": "a", "epoch": 1, "train_loss": 0.6, "gradient_norm": 3},
               {"run_id": "a", "epoch": 2, "val_loss": 0.4, "gradient_norm": 2}]
    path = tmp_path / "logs" / "history.csv"
    save_training_history(history, path)
    frame = pd.read_csv(path)
    assert frame["gradient_norm"].tolist() == [3, 2]
    assert pd.isna(frame.iloc[1]["train_loss"])
    with pytest.raises(ValueError, match="Duplicate"):
        save_training_history([history[0]] * 2, tmp_path / "bad.csv")


def _prediction(**extra):
    return {"run_id": "a", "sample_id": "pet/image_1", "split": "test", "true_label": 0,
            "predicted_label": 1, "class_scores": np.arange(37), "score_type": "similarity", **extra}


def test_prediction_parquet_and_extra_fields(tmp_path):
    prediction = _prediction(prompt_type="species_aware")
    path = tmp_path / "predictions" / "test.parquet"
    save_predictions([prediction], path)
    record = pd.read_parquet(path).iloc[0]
    assert record["sample_id"] == "pet/image_1"
    assert record["prompt_type"] == "species_aware"
    assert record["score_type"] == "similarity"
    np.testing.assert_array_equal(record["class_scores"], np.arange(37))
    with pytest.raises(FileExistsError):
        save_predictions([prediction], path)
    simple = _prediction(class_scores=None, score_type=None)
    save_predictions(pd.DataFrame([simple]), tmp_path / "simple.parquet")


@pytest.mark.parametrize("extra", [
    {"score_type": None}, {"score_type": "unknown"}, {"class_scores": [1, 2]},
    {"class_scores": [float("nan")] * 37}, {"true_label": -1}, {"predicted_label": 37},
    {"true_label": 0.0}, {"confidence": 0.8}, {"score_type": "probabilities"},
    {"split": "unknown"}, {"sample_id": ""},
])
def test_invalid_predictions(tmp_path, extra):
    with pytest.raises(ValueError):
        save_predictions([_prediction(**extra)], tmp_path / "bad.parquet")
    assert not (tmp_path / "bad.parquet").exists()


def test_probability_predictions(tmp_path):
    save_predictions([_prediction(class_scores=[1 / 37] * 37, score_type="probabilities", confidence=1 / 37)],
                     tmp_path / "probabilities.parquet")


def test_cpu_measurements_and_exception():
    with measure_operation() as result:
        sum(range(1000))
    assert result["duration_sec"] >= 0
    assert result["peak_vram_mb"] is None
    with pytest.raises(RuntimeError, match="example"):
        with measure_operation("cpu") as failed:
            raise RuntimeError("example")
    assert failed["duration_sec"] >= 0
    with pytest.raises(ValueError, match="device"):
        with measure_operation("other"):
            pass


def test_cuda_boundary_order_with_mock(monkeypatch):
    calls = []
    cuda = SimpleNamespace(
        is_available=lambda: True,
        synchronize=lambda device: calls.append(("sync", device)),
        reset_peak_memory_stats=lambda device: calls.append(("reset", device)),
        max_memory_allocated=lambda device: 7 * 1024**2,
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    with measure_operation("cuda:1") as result:
        calls.append(("body", "cuda:1"))
    assert [call[0] for call in calls] == ["sync", "reset", "body", "sync"]
    assert result["peak_vram_mb"] == 7


def test_actual_cuda_when_available():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA hardware unavailable")
    with measure_operation("cuda") as result:
        allocation = torch.zeros(1024, device="cuda")
    assert result["duration_sec"] >= 0
    assert result["peak_vram_mb"] >= allocation.numel() * allocation.element_size() / 1024**2
