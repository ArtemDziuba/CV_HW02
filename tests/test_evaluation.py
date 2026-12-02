import numpy as np
import pytest

from src.evaluation import (
    aggregate_results, calculate_top_k_accuracy, evaluate_predictions,
    get_confusion_matrix, get_per_class_metrics,
)


def test_perfect_predictions():
    labels = np.arange(37)
    result = evaluate_predictions(labels, labels, np.eye(37))
    for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "top5_accuracy"):
        assert result[key] == 1
    np.testing.assert_array_equal(result["confusion_matrix"], np.eye(37))
    assert result["per_class"]["support"] == [1] * 37


def test_incorrect_and_missing_classes():
    result = evaluate_predictions([0, 0, 1, 1], [0, 1, 0, 0], num_classes=3)
    assert result["accuracy"] == 0.25
    assert result["macro_precision"] == pytest.approx(1 / 9)
    assert result["macro_recall"] == pytest.approx(1 / 6)
    assert result["macro_f1"] == pytest.approx(0.4 / 3)
    assert result["top5_accuracy"] is None
    assert result["per_class"]["support"] == [2, 2, 0]
    assert result["per_class"]["precision"][2] == 0
    assert np.asarray(result["confusion_matrix"]).shape == (3, 3)
    assert evaluate_predictions([0, 1], [1, 0], num_classes=2)["macro_f1"] == 0


def test_top_k_logits_similarity_and_ties():
    scores = np.array([[10, 9, 8, 7, 6, -1], [-4, -3, -2, -1, 0, 10]])
    assert calculate_top_k_accuracy([0, 0], scores, k=1, num_classes=6) == 0.5
    assert calculate_top_k_accuracy([0, 0], scores, k=5, num_classes=6) == 0.5
    assert calculate_top_k_accuracy([0, 0], scores, k=6, num_classes=6) == 1
    assert calculate_top_k_accuracy([0, 0], scores + 100, k=5, num_classes=6) == 0.5
    assert calculate_top_k_accuracy([2], [[0, 0, 0]], k=1, num_classes=3) == 1
    assert calculate_top_k_accuracy([0], [[0, 0, 0]], k=5, num_classes=3) == 1


@pytest.mark.parametrize("truth,prediction", [
    ([], []), ([[0]], [0]), ([0], [0, 1]), ([-1], [0]), ([37], [0]),
    ([0.0], [0]), ([True], [0]), (["0"], [0]), ([0], [None]),
])
def test_invalid_labels(truth, prediction):
    with pytest.raises(ValueError):
        evaluate_predictions(truth, prediction)


@pytest.mark.parametrize("scores", [[[0, 1]], [1], [[0] * 36], [[float("nan")] * 37], [["x"] * 37]])
def test_invalid_scores(scores):
    with pytest.raises(ValueError, match="scores"):
        calculate_top_k_accuracy([0], scores)


def test_normalized_confusion_matrix():
    matrix = get_confusion_matrix([0, 0, 1], [0, 1, 1], normalize="true")
    assert matrix.shape == (37, 37)
    np.testing.assert_allclose(matrix[:2, :2], [[0.5, 0.5], [0, 1]])
    assert np.isfinite(matrix).all()
    with pytest.raises(ValueError, match="normalize"):
        get_confusion_matrix([0], [0], normalize="other")


def test_aggregation_population_std_and_configuration_guard():
    results = [{"accuracy": 0.5, "model_name": "a"}, {"accuracy": 1, "model_name": "a"}]
    result = aggregate_results(results, ["accuracy"])["accuracy"]
    assert result == {"mean": 0.75, "std": 0.25, "min": 0.5, "max": 1, "num_runs": 2}
    assert aggregate_results([{"x": None}], ["x"])["x"]["num_runs"] == 0
    assert aggregate_results([{"x": 1}], ["x"])["x"]["std"] == 0
    results[1]["model_name"] = "b"
    with pytest.raises(ValueError, match="configurations"):
        aggregate_results(results, ["accuracy"])
    for bad in ([], [{"accuracy": float("nan")}], [{"accuracy": [1]}], [{}]):
        with pytest.raises(ValueError):
            aggregate_results(bad, ["accuracy"])


def test_tensor_inputs_when_installed():
    torch = pytest.importorskip("torch")
    result = evaluate_predictions(torch.arange(37), torch.arange(37), torch.eye(37))
    assert result["accuracy"] == result["macro_f1"] == result["top5_accuracy"] == 1
