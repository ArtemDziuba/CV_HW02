"""CPU tensor/statistic tests only; no dataset, downloads or diagnostic sweeps."""
import math
import random
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('torchvision')
from torch import nn
from src.adaptation_diagnostics import (
    ClipTroubleshooter, RATE_CASES, detailed_step, embedding_statistics, evaluation_modes,
    gradient_statistics, optimizer_groups, parameter_snapshot, prediction_statistics,
    preserve_rng_state, tensor_statistics, update_statistics,
)


def test_rate_matrix_and_one_epoch_schedule():
    assert {(row['head_lr'], row['encoder_lr']) for row in RATE_CASES.values()} == {
        (1e-4, 1e-4), (1e-4, 1e-5), (1e-5, 1e-4), (1e-5, 1e-5)}
    steps = [step for step in range(1, 93) if detailed_step(step, 92)]
    assert steps == [1, 2, 3, 4, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 92]


def test_rng_preservation_does_not_touch_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    with preserve_rng_state():
        expected = (random.random(), np.random.rand(), torch.rand(4))
    with preserve_rng_state():
        random.random()
        np.random.rand(20)
        torch.rand(20)
    actual = (random.random(), np.random.rand(), torch.rand(4))
    assert expected[:2] == actual[:2]
    assert torch.equal(expected[2], actual[2])


def test_modes_are_restored_exactly():
    model = nn.Sequential(nn.Linear(2, 2), nn.Dropout(.5))
    model.train()
    model[0].eval()
    with evaluation_modes(model):
        assert not any(module.training for module in model.modules())
    assert model.training and not model[0].training and model[1].training


def test_optimizer_groups_cover_model_and_remain_disjoint():
    model = nn.Module()
    model.encoder = nn.Linear(2, 2)
    model.head = nn.Linear(2, 37)
    groups = optimizer_groups(model, 1e-4, 1e-5)
    assert [row['name'] for row in groups] == ['head', 'encoder']
    assert [row['lr'] for row in groups] == [1e-4, 1e-5]
    assert not {id(p) for p in groups[0]['params']} & {id(p) for p in groups[1]['params']}
    model.extra = nn.Parameter(torch.ones(1))
    with pytest.raises(ValueError, match='cover'):
        optimizer_groups(model, 1e-4, 1e-5)


def test_update_statistics_use_actual_parameter_delta_and_cpu_copies():
    parameter = nn.Parameter(torch.tensor([3., 4.]))
    named, regions = {'weight': parameter}, {'encoder': ['weight']}
    before = parameter_snapshot(named)
    with torch.no_grad():
        parameter.add_(torch.tensor([.3, .4]))
    assert torch.equal(before['weight'], torch.tensor([3., 4.]))
    result = update_statistics(named, regions, before)
    assert result['weight_norm_before_encoder'] == pytest.approx(5.)
    assert result['update_norm_encoder'] == pytest.approx(.5, abs=1e-6)
    assert result['update_relative_encoder'] == pytest.approx(.1, abs=1e-6)


def test_gradient_norm_and_nonfinite_flags_are_exportable():
    parameter = nn.Parameter(torch.zeros(2))
    parameter.grad = torch.tensor([3., 4.])
    named, regions = {'weight': parameter}, {'head': ['weight']}
    assert gradient_statistics(named, regions)['gradient_norm_head'] == 5.
    parameter.grad[0] = float('inf')
    result = gradient_statistics(named, regions)
    assert not result['gradient_finite_head'] and result['gradient_norm_head'] is None
    assert not tensor_statistics(torch.tensor([float('nan')]), 'features')['features_finite']


def test_prediction_collapse_and_feature_drift_statistics():
    logits = torch.tensor([[0., 3.], [1., 4.], [2., 5.]])
    result = prediction_statistics(logits)
    assert result['predicted_class_histogram'] == [0, 3]
    assert result['dominant_class_fraction'] == 1. and result['predicted_class_count'] == 1
    uniform = prediction_statistics(torch.zeros(3, 37))
    assert uniform['mean_prediction_entropy'] == pytest.approx(math.log(37), abs=1e-5)
    features = torch.tensor([[1., 0.], [0., 1.]])
    result = embedding_statistics(features, features)
    assert result['embedding_cosine_to_initial'] == pytest.approx(1.)
    assert result['embedding_relative_l2_to_initial'] == 0.
    collapsed = embedding_statistics(torch.ones(3, 2))
    assert collapsed['embedding_between_image_variance'] == 0.
    assert collapsed['embedding_pairwise_cosine_mean'] == pytest.approx(1.)


@pytest.mark.parametrize('use_fixed_head', [False, True])
def test_validation_combines_prediction_and_embedding_statistics(monkeypatch, use_fixed_head):
    """Exercise the exact validation path that failed before the first optimizer step."""
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    diagnostic = ClipTroubleshooter.__new__(ClipTroubleshooter)
    diagnostic.base = SimpleNamespace(device=torch.device('cpu'))
    model = nn.Module()
    model.encoder = nn.Identity()
    model.head = nn.Linear(4, 37)
    model.train()
    fixed_head = nn.Linear(4, 37).eval() if use_fixed_head else None
    images = torch.tensor([[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]])
    batch = {'image': images, 'label': torch.tensor([0, 1, 2]), 'sample_id': ['one', 'two', 'three']}
    rng_before = torch.get_rng_state().clone()
    metrics, features, payload = diagnostic.evaluate_validation(
        model, [batch], fixed_head, initial_features=images)
    assert metrics['predictions_finite'] and metrics['embedding_finite']
    assert metrics['embedding_cosine_to_initial'] == pytest.approx(1.)
    assert metrics['embedding_relative_l2_to_initial'] == 0.
    assert sum(metrics['predicted_class_histogram']) == 3
    assert len(metrics['confusion_matrix']) == 37
    assert math.isfinite(metrics['loss'])
    assert ('fixed_readout_macro_f1' in metrics) == use_fixed_head
    assert torch.equal(features, images)
    assert payload[0] == batch['sample_id'] and payload[3].shape == (3, 37)
    assert model.training and model.head.training
    assert torch.equal(torch.get_rng_state(), rng_before)
