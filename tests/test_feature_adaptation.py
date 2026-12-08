"""Policy checks use tiny CPU modules; no experiment training or image inference."""
import copy

import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('torchvision')
from torch import nn

from src.feature_adaptation import (
    AdaptationExperiment, STRATEGIES, configure_trainability, set_training_mode,
)


class TinyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4), nn.Dropout(.5))
        self.last_block = nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4), nn.Dropout(.5))
        self.projection = nn.Parameter(torch.ones(4, 4))
        self.head = nn.Linear(4, 37)


@pytest.mark.parametrize('strategy', STRATEGIES)
def test_freezing_partitions_parameters_and_module_state(strategy):
    model = TinyClassifier()
    policy = ['last_block', 'projection']
    counts = configure_trainability(model, strategy, 'head', policy)
    set_training_mode(model, strategy, 'head', policy)
    assert model.head.training
    assert all(parameter.requires_grad for parameter in model.head.parameters())
    assert model.features[1].training == (strategy == 'full_fine_tuning')
    assert model.features[2].training == (strategy == 'full_fine_tuning')
    assert model.last_block[1].training == (strategy != 'linear_probe')
    assert model.last_block[2].training == (strategy != 'linear_probe')
    assert model.projection.requires_grad == (strategy != 'linear_probe')
    assert counts['total_parameters'] == counts['trainable_parameters'] + counts['frozen_parameters']
    if strategy == 'linear_probe':
        assert counts['trainable_parameters'] == 5 * 37
        assert counts['trainable_backbone_parameters'] == 0
        assert counts['trainable_parameter_names'] == ['head.weight', 'head.bias']
    elif strategy == 'partial_fine_tuning':
        assert 5 * 37 < counts['trainable_parameters'] < counts['total_parameters']
    else:
        assert counts['trainable_parameters'] == counts['total_parameters']


def test_validation_to_training_restores_only_allowed_module_modes():
    model = TinyClassifier()
    configure_trainability(model, 'partial_fine_tuning', 'head', ['last_block'])
    model.eval()
    before = model.features[1].running_mean.clone()
    set_training_mode(model, 'partial_fine_tuning', 'head', ['last_block'])
    assert not model.features[1].training
    assert not model.features[2].training
    assert model.last_block[1].training
    assert torch.equal(before, model.features[1].running_mean)


def test_changing_strategy_does_not_leave_old_trainable_parameters_enabled():
    model = TinyClassifier()
    configure_trainability(model, 'full_fine_tuning', 'head', ['last_block'])
    configure_trainability(model, 'linear_probe', 'head', ['last_block'])
    assert {name for name, parameter in model.named_parameters() if parameter.requires_grad} == {'head.weight', 'head.bias'}


def test_linear_probe_does_not_train_earlier_classifier_layers():
    model = nn.Module()
    model.features = nn.Linear(4, 4)
    model.classifier = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Dropout(.5), nn.Linear(4, 37))
    counts = configure_trainability(model, 'linear_probe', 'classifier.3', ['features'])
    set_training_mode(model, 'linear_probe', 'classifier.3', ['features'])
    assert counts['trainable_parameters'] == 5 * 37
    assert not model.classifier[0].weight.requires_grad
    assert not model.classifier[2].training


def test_invalid_or_missing_policies_fail_explicitly():
    model = TinyClassifier()
    with pytest.raises(ValueError, match='Unknown'):
        configure_trainability(model, 'unknown', 'head', [])
    with pytest.raises(AttributeError):
        configure_trainability(model, 'partial_fine_tuning', 'head', ['missing_stage'])


def test_shared_split_and_epoch_budget_are_enforced(tmp_path):
    splits = {name: {'indices': list(range(size)), 'split_id': 'fixed'}
              for name, size in [('train', 2944), ('validation', 736), ('test', 3669)]}
    runner = AdaptationExperiment(tmp_path, None, splits, [str(i) for i in range(37)], device='cpu')
    assert runner.settings['epochs'] == 10
    with pytest.raises(ValueError, match='10-epoch'):
        AdaptationExperiment(tmp_path, None, splits, list(range(37)), device='cpu', settings={'epochs': 40})
    changed = copy.deepcopy(splits)
    changed['test']['split_id'] = 'different'
    with pytest.raises(ValueError, match='one fixed split'):
        AdaptationExperiment(tmp_path, None, changed, list(range(37)), device='cpu')


def make_cpu_runner(tmp_path, **kwargs):
    splits = {name: {'indices': list(range(size)), 'split_id': 'fixed'}
              for name, size in [('train', 2944), ('validation', 736), ('test', 3669)]}
    return AdaptationExperiment(tmp_path, None, splits, [str(i) for i in range(37)], device='cpu', **kwargs)


@pytest.mark.parametrize('strategy', STRATEGIES)
def test_separate_rates_cover_only_trainable_parameters(tmp_path, strategy):
    runner = make_cpu_runner(tmp_path, head_learning_rate=1e-4, encoder_learning_rate=1e-5, run_suffix='lr1e-5')
    model = TinyClassifier()
    configure_trainability(model, strategy, 'head', ['last_block', 'projection'])
    optimizer = runner.build_optimizer(model, 'head')
    groups = {group['name']: group for group in optimizer.param_groups}
    assert groups['head']['lr'] == 1e-4
    assert {id(p) for p in groups['head']['params']} == {id(p) for p in model.head.parameters()}
    members = [parameter for group in optimizer.param_groups for parameter in group['params']]
    assert len({id(parameter) for parameter in members}) == len(members)
    assert {id(parameter) for parameter in members} == {id(p) for p in model.parameters() if p.requires_grad}
    if strategy == 'linear_probe':
        assert list(groups) == ['head']
    else:
        assert groups['encoder']['lr'] == 1e-5


def test_original_optimizer_and_names_remain_unchanged(tmp_path):
    runner = make_cpu_runner(tmp_path)
    model = TinyClassifier()
    optimizer = runner.build_optimizer(model, 'head')
    assert len(optimizer.param_groups) == 1 and optimizer.param_groups[0]['lr'] == 1e-4
    assert not runner._split_rates()
    assert runner._run_name('clip_b16', 'linear_probe', 'train') == 'clip_b16_linear_probe_train'
    assert runner._snapshot_name('clip_b16', 'linear_probe', 'best') == 'clip_b16_linear_probe_best.pt'


def test_variant_paths_cannot_overwrite_original_snapshots(tmp_path):
    runner = make_cpu_runner(tmp_path, head_learning_rate=1e-4, encoder_learning_rate=1e-5,
                             run_suffix='lr1e-5', overwrite=True)
    original = runner.checkpoints / 'swin_t_full_fine_tuning_train'
    original.mkdir(parents=True)
    sentinel = original / 'original.pt'
    sentinel.write_bytes(b'original checkpoint')
    directory = runner._checkpoint_directory('swin_t', 'full_fine_tuning')
    assert directory.name == 'swin_t_full_fine_tuning_train_lr1e-5'
    assert directory != original and sentinel.read_bytes() == b'original checkpoint'
    assert runner._snapshot_name('swin_t', 'full_fine_tuning', 'best').endswith('_lr1e-5.pt')
    assert runner._run_name('swin_t', 'full_fine_tuning', 'test').endswith('_test_lr1e-5')


def test_split_rate_config_records_frozen_encoder_control(tmp_path, monkeypatch):
    runner = make_cpu_runner(tmp_path, head_learning_rate=1e-4, encoder_learning_rate=1e-5, run_suffix='lr1e-5')
    monkeypatch.setattr(runner, 'runtime', lambda: {})
    metadata = {'initialization': 'pretrained', 'checkpoint_id': 'pinned', 'preprocessing': {}}
    linear = runner.config('clip_b16', 'linear_probe', metadata)
    full = runner.config('clip_b16', 'full_fine_tuning', metadata)
    assert linear['hyperparameters']['learning_rate'] is None
    assert linear['hyperparameters']['head_learning_rate'] == 1e-4
    assert linear['hyperparameters']['encoder_learning_rate'] == 1e-5
    assert linear['effective_encoder_learning_rate'] is None
    assert [group['name'] for group in linear['optimizer_parameter_groups']] == ['head']
    assert full['effective_encoder_learning_rate'] == 1e-5
    assert [group['name'] for group in full['optimizer_parameter_groups']] == ['head', 'encoder']


@pytest.mark.parametrize('kwargs', [
    {'run_suffix': '../original'}, {'run_suffix': 'a/b'},
    {'encoder_learning_rate': 0}, {'encoder_learning_rate': float('nan')},
    {'head_learning_rate': -1},
])
def test_invalid_variant_names_and_rates_fail_before_running(tmp_path, kwargs):
    with pytest.raises(ValueError):
        make_cpu_runner(tmp_path, **kwargs)
