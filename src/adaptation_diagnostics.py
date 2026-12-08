"""One-epoch CLIP-B/16 learning-rate diagnostics, invoked only by its notebook.

All diagnostic outputs stay under Experiment 06/logs/troubleshooting_logs.
No experiment, model, download or dataset load happens on module import.
"""
from __future__ import annotations

from contextlib import contextmanager
import gc
import math
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

from .dataset import PetDataset
from .evaluation import evaluate_predictions
from .experiment_logging import (
    logged_run, measure_operation, save_metrics, save_run_metadata, save_training_history,
)
from .feature_adaptation import (
    AdaptationExperiment, atomic_checkpoint, build_classifier, configure_trainability,
    export_predictions, model_metadata, read_json, seed_everything,
)

RATE_CASES = {
    'baseline': {'head_lr': 1e-4, 'encoder_lr': 1e-4},
    'lower_encoder': {'head_lr': 1e-4, 'encoder_lr': 1e-5},
    'lower_head': {'head_lr': 1e-5, 'encoder_lr': 1e-4},
    'lower_both': {'head_lr': 1e-5, 'encoder_lr': 1e-5},
}


@contextmanager
def preserve_rng_state():
    """Extra diagnostics must not change augmentation/dropout RNG streams."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


@contextmanager
def evaluation_modes(*models):
    """Restore exact per-module modes, including mixed frozen/training modes."""
    modes = [(module, module.training) for model in models if model is not None for module in model.modules()]
    try:
        for model in models:
            if model is not None:
                model.eval()
        yield
    finally:
        for module, training in modes:
            module.training = training


def detailed_step(step: int, total_steps: int, interval: int = 10) -> bool:
    return step <= 5 or step % interval == 0 or step == total_steps


def optimizer_groups(model, head_lr, encoder_lr):
    head = list(model.head.parameters())
    encoder = list(model.encoder.parameters())
    if not head or not encoder:
        raise ValueError('The diagnostic classifier must have nonempty head and encoder groups.')
    ids = [id(parameter) for parameter in head + encoder]
    if len(ids) != len(set(ids)) or set(ids) != {id(parameter) for parameter in model.parameters()}:
        raise ValueError('Optimizer groups must be disjoint and cover the entire classifier.')
    if not all(parameter.requires_grad for parameter in head + encoder):
        raise ValueError('These diagnostics require full fine-tuning, without frozen parameters.')
    return [{'name': 'head', 'params': head, 'lr': head_lr},
            {'name': 'encoder', 'params': encoder, 'lr': encoder_lr}]


def parameter_regions(model):
    prefixes = {
        'head': ('head.',), 'encoder': ('encoder.',),
        'patch_embedding': ('encoder.conv1.', 'encoder.class_embedding', 'encoder.positional_embedding'),
        'input_norm': ('encoder.ln_pre.',),
        'first_block': ('encoder.transformer.resblocks.0.',),
        'last_block': ('encoder.transformer.resblocks.11.',),
        'output_norm': ('encoder.ln_post.',), 'projection': ('encoder.proj',),
    }
    named = dict(model.named_parameters())
    regions = {region: [name for name in named if name.startswith(starts)] for region, starts in prefixes.items()}
    if any(not names for names in regions.values()):
        raise ValueError('CLIP-B/16 parameter layout differs from the diagnostic region definitions.')
    return named, regions


@torch.no_grad()
def gradient_statistics(named, regions):
    result = {}
    for region, names in regions.items():
        gradients = [named[name].grad.detach() for name in names if named[name].grad is not None]
        finite = all(bool(torch.isfinite(gradient).all().item()) for gradient in gradients)
        norm = float(torch.linalg.vector_norm(torch.stack([gradient.float().norm() for gradient in gradients])).item()) if gradients else 0.0
        result[f'gradient_finite_{region}'] = finite and math.isfinite(norm)
        result[f'gradient_norm_{region}'] = norm if finite and math.isfinite(norm) else None
        result[f'gradient_tensors_{region}'] = len(gradients)
    return result


@torch.no_grad()
def parameter_snapshot(named):
    # CPU copies avoid keeping an additional complete encoder on the GPU.
    return {name: parameter.detach().to(device='cpu', copy=True) for name, parameter in named.items()}


@torch.no_grad()
def update_statistics(named, regions, before):
    weight_squared, delta_squared, finite = {}, {}, {}
    for name, parameter in named.items():
        previous = before[name]
        current = parameter.detach().cpu()
        finite[name] = bool(torch.isfinite(current).all()) and bool(torch.isfinite(previous).all())
        if finite[name]:
            weight_squared[name] = float(previous.double().square().sum())
            delta_squared[name] = float((current.double() - previous.double()).square().sum())
    result = {}
    for region, names in regions.items():
        valid = all(finite[name] for name in names)
        weight_norm = math.sqrt(sum(weight_squared[name] for name in names)) if valid else None
        update_norm = math.sqrt(sum(delta_squared[name] for name in names)) if valid else None
        result[f'parameters_finite_{region}'] = valid
        result[f'weight_norm_before_{region}'] = weight_norm
        result[f'update_norm_{region}'] = update_norm
        result[f'update_relative_{region}'] = update_norm / max(weight_norm, 1e-12) if valid else None
    return result


@torch.no_grad()
def tensor_statistics(value, prefix):
    value = value.detach().float()
    finite = bool(torch.isfinite(value).all())
    result = {f'{prefix}_finite': finite, f'{prefix}_nonfinite_count': int((~torch.isfinite(value)).sum().item())}
    for label in ('mean', 'std', 'min', 'max'):
        result[f'{prefix}_{label}'] = None
    if finite:
        result.update({f'{prefix}_mean': float(value.mean()), f'{prefix}_std': float(value.std(unbiased=False)),
                       f'{prefix}_min': float(value.min()), f'{prefix}_max': float(value.max())})
    return result


@torch.no_grad()
def prediction_statistics(logits, labels=None):
    logits = logits.detach().float()
    if not bool(torch.isfinite(logits).all()):
        return {'predictions_finite': False}
    probabilities = logits.softmax(dim=1)
    prediction = logits.argmax(dim=1)
    histogram = torch.bincount(prediction, minlength=logits.shape[1]).cpu().tolist()
    result = {
        'predictions_finite': True, 'predicted_class_histogram': histogram,
        'predicted_class_count': sum(count > 0 for count in histogram),
        'dominant_class': int(np.argmax(histogram)), 'dominant_class_fraction': max(histogram) / len(prediction),
        'mean_confidence': float(probabilities.max(dim=1).values.mean()),
        'mean_prediction_entropy': float(-(probabilities * probabilities.clamp_min(1e-12).log()).sum(dim=1).mean()),
    }
    if labels is not None:
        result['batch_accuracy'] = float((prediction == labels.to(prediction.device)).float().mean())
    return result


@torch.no_grad()
def embedding_statistics(features, reference=None):
    features = features.detach().float().cpu()
    result = tensor_statistics(features, 'embedding')
    if not result['embedding_finite']:
        return result
    norms = features.norm(dim=1)
    normalized = torch.nn.functional.normalize(features, dim=1)
    gram = normalized @ normalized.T
    count = len(features)
    result.update({'embedding_norm_mean': float(norms.mean()), 'embedding_norm_std': float(norms.std(unbiased=False)),
                   'embedding_between_image_variance': float(features.var(dim=0, unbiased=False).mean()),
                   'embedding_pairwise_cosine_mean': float((gram.sum() - gram.diag().sum()) / (count * (count - 1))) if count > 1 else None})
    if reference is not None:
        if reference.shape != features.shape:
            raise ValueError('Fixed probe feature shape changed.')
        initial = reference.detach().float().cpu()
        result['embedding_cosine_to_initial'] = float((normalized * torch.nn.functional.normalize(initial, dim=1)).sum(dim=1).mean())
        result['embedding_relative_l2_to_initial'] = float((features - initial).norm() / initial.norm().clamp_min(1e-12))
    return result


class ClipTroubleshooter:
    def __init__(self, root, dataset, splits, class_names, *, device='cuda', seed=42,
                 overwrite=False, probe_per_class=2, diagnostic_interval=10,
                 use_fixed_probe_head=True, save_final_checkpoint=True):
        self.base = AdaptationExperiment(root, dataset, splits, class_names, device=device, seed=seed,
                                          overwrite=False, reuse_experiment03=False)
        self.logs = self.base.directory / 'logs/troubleshooting_logs'
        self.overwrite = overwrite
        self.probe_per_class, self.interval = probe_per_class, diagnostic_interval
        self.use_fixed_head, self.save_final = use_fixed_probe_head, save_final_checkpoint
        if probe_per_class < 1 or diagnostic_interval < 1:
            raise ValueError('Probe size and diagnostic interval must be positive.')

    def sync(self):
        if self.base.device.type == 'cuda':
            torch.cuda.synchronize(self.base.device)

    def probe_loader(self, transform):
        dataset = PetDataset(self.base.dataset, 'validation', transform=transform, data_dir=self.base.data_dir)
        labels = np.asarray(dataset.source['label'][:])[np.asarray(dataset.indices)]
        generator = np.random.default_rng(self.base.seed)
        positions = []
        for label in range(37):
            choices = np.flatnonzero(labels == label)
            if len(choices) < self.probe_per_class:
                raise ValueError('Not enough validation samples for a balanced fixed probe.')
            positions.extend(generator.choice(choices, size=self.probe_per_class, replace=False).tolist())
        loader = DataLoader(Subset(dataset, positions), batch_size=self.base.settings['batch_size'],
                            shuffle=False, num_workers=0, pin_memory=self.base.device.type == 'cuda',
                            generator=torch.Generator().manual_seed(self.base.seed + 1))
        return loader, [self.base.splits['validation']['sample_ids'][position] for position in positions]

    def fixed_probe_head(self, config):
        if not self.use_fixed_head:
            return None, {'enabled': False}
        directory = self.base.directory / 'logs/clip_b16_linear_probe_train'
        if not (directory / 'completed.json').is_file():
            raise FileNotFoundError('A completed CLIP-B/16 linear-probe run is required for the fixed readout. '
                                    'Set USE_FIXED_PROBE_HEAD=False to omit that optional diagnostic.')
        source_config = read_json(directory / 'config.json')
        summary = read_json(directory / 'training_summary.json')
        for field in ('checkpoint_id', 'dataset_revision', 'dataset_split_id', 'class_names', 'preprocessing', 'seed'):
            if source_config.get(field) != config.get(field):
                raise ValueError(f'Fixed readout differs in {field}.')
        if source_config['training_mode'] != 'linear_probe':
            raise ValueError('The diagnostic readout must come from a frozen-encoder linear probe.')
        path = self.base.root / summary['best_checkpoint']
        checkpoint = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        if checkpoint['config'] != source_config or checkpoint['epoch'] != summary['best_epoch']:
            raise ValueError('Fixed readout checkpoint and metadata disagree.')
        head = nn.Linear(512, 37)
        head.load_state_dict({name: checkpoint['model_state_dict'][f'head.{name}'] for name in ('weight', 'bias')})
        del checkpoint
        head = head.to(self.base.device).eval().requires_grad_(False)
        return head, {'enabled': True, 'checkpoint': self.base.relative(path),
                      'expected_full_validation_macro_f1': summary['best_validation_macro_f1'],
                      'meaning': 'Fixed readout measures representation drift; reduced compatibility alone '
                                 'does not prove that all class information has been destroyed.'}

    @torch.inference_mode()
    def evaluate_validation(self, model, loader, fixed_head=None, initial_features=None):
        labels, ids, features, scores, readout_scores = [], [], [], [], []
        with preserve_rng_state(), evaluation_modes(model, fixed_head):
            for batch in loader:
                image = batch['image'].to(self.base.device, non_blocking=True)
                encoded = model.encoder(image)
                logits = model.head(encoded)
                if not bool(torch.isfinite(encoded).all()) or not bool(torch.isfinite(logits).all()):
                    raise FloatingPointError('Nonfinite features/logits during a validation diagnostic.')
                features.append(encoded.cpu())
                scores.append(logits.cpu())
                if fixed_head is not None:
                    readout_scores.append(fixed_head(encoded).cpu())
                labels.extend(batch['label'].tolist())
                ids.extend(batch['sample_id'])
        features, scores = torch.cat(features), torch.cat(scores)
        result = evaluate_predictions(labels, scores.argmax(dim=1).tolist(), scores.numpy())
        result['loss'] = float(nn.functional.cross_entropy(scores, torch.tensor(labels)))
        result.update(prediction_statistics(scores))
        result.update(embedding_statistics(features, initial_features))
        if readout_scores:
            fixed_scores = torch.cat(readout_scores)
            fixed_metrics = evaluate_predictions(labels, fixed_scores.argmax(dim=1).tolist(), fixed_scores.numpy())
            result['fixed_readout_macro_f1'] = fixed_metrics['macro_f1']
            result['fixed_readout_accuracy'] = fixed_metrics['accuracy']
        return result, features, (ids, labels, scores.argmax(dim=1).tolist(), scores.numpy())

    def run_case(self, case_name):
        if case_name not in RATE_CASES:
            raise ValueError(f'Choose a case from {list(RATE_CASES)}.')
        rates = RATE_CASES[case_name]
        metadata, train_transform, val_transform = model_metadata('clip_b16', self.base.cache)
        config = self.base.config('clip_b16', 'full_fine_tuning', metadata)
        config.update({
            'diagnostic_case': case_name, 'epochs': 1,
            'hyperparameters': {**config['hyperparameters'], 'epochs': 1, 'learning_rate': None, **rates},
            'optimizer_parameter_groups': [{'name': 'head', 'lr': rates['head_lr']},
                                           {'name': 'encoder', 'lr': rates['encoder_lr']}],
            'probe_per_class': self.probe_per_class, 'detailed_interval': self.interval,
            'training_batch_logging': 'Every batch; actual update snapshots on the first five, every interval, and final step.',
            'full_validation_steps': '0 and the final step; intermediate diagnostics use a fixed balanced validation probe.',
            'warmup_steps': 0, 'gradient_clipping': False, 'lr_scheduler': None,
            'rng_policy': 'All diagnostic validation passes and readout construction preserve training RNG state.',
            'measurement_convention': 'Instrumented diagnostic epoch includes probes, CPU parameter snapshots and logging; '
                                      'not comparable with the primary experiment training benchmark.',
            'feature_cache': False, 'probe_reference_usage': 'Initial embeddings are diagnostic references only, '
                'never inputs to training or reused prediction/evaluation features.',
            'test_data_used': False,
        })
        model = optimizer = fixed_head = before = None
        records, probe_rows = [], []
        try:
            with logged_run(self.logs, config, directory_name=f'clip_b16_{case_name}_train',
                            overwrite=self.overwrite) as directory:
                seed_everything(self.base.seed)
                model = build_classifier('clip_b16', metadata, 37, pretrained=True, cache_dir=self.base.cache)
                counts = configure_trainability(model, 'full_fine_tuning', 'head', metadata['partial_paths'])
                initial_head = {name: value.detach().cpu().clone() for name, value in model.head.state_dict().items()}
                original_path = self.base.checkpoints / 'clip_b16_full_fine_tuning_train/clip_b16_full_fine_tuning_initial_head.pt'
                matches_original = None
                if original_path.is_file():
                    original = torch.load(original_path, map_location='cpu', weights_only=True)['head_state_dict']
                    matches_original = all(torch.equal(initial_head[name], original[name]) for name in initial_head)
                    if not matches_original:
                        raise ValueError('The diagnostic head initialization differs from the original full-tuning run.')
                model = model.to(self.base.device)
                with preserve_rng_state():
                    optimizer = torch.optim.Adam(optimizer_groups(model, **rates), weight_decay=self.base.settings['weight_decay'])
                named, regions = parameter_regions(model)
                with preserve_rng_state():
                    fixed_head, fixed_head_metadata = self.fixed_probe_head(config)
                    probe_loader, probe_ids = self.probe_loader(val_transform)
                    train_loader = self.base.loader('train', train_transform, shuffle=True)
                    full_val_loader = self.base.loader('validation', val_transform)
                total_steps = len(train_loader)
                save_run_metadata({**counts, 'parameter_regions': regions}, directory / 'parameters.json')
                save_run_metadata({'sample_ids': probe_ids, 'split': 'validation', 'classes': 37,
                                   'per_class': self.probe_per_class, 'fixed_readout': fixed_head_metadata,
                                   'initial_head_matches_original_full_run': matches_original,
                                   'total_training_steps': total_steps}, directory / 'probe_definition.json')
                (directory / 'snapshots').mkdir(exist_ok=True)
                atomic_checkpoint({'head_state_dict': initial_head, 'seed': self.base.seed},
                                  directory / 'snapshots/initial_head.pt')
                initial_probe, reference_features, _ = self.evaluate_validation(model, probe_loader, fixed_head)
                initial_probe.update(step=0, scope='balanced_validation_probe')
                probe_rows.append(initial_probe)
                save_run_metadata(initial_probe, directory / 'probes/step_000.json')
                np.savez_compressed(directory / 'probes/initial_reference_features.npz',
                                    features=reference_features.numpy(), sample_ids=np.asarray(probe_ids))
                initial_full, _, initial_payload = self.evaluate_validation(model, full_val_loader, fixed_head)
                save_run_metadata({**initial_full, 'step': 0, 'scope': 'full_validation'},
                                  directory / 'validation/step_000_metrics.json')
                export_predictions(initial_payload, directory / 'validation/step_000_predictions.parquet',
                                   'clip_b16', 'eval', 'validation')
                del initial_payload
                model.train()
                train_labels, train_scores = [], []
                train_loss_sum = 0.0
                self.sync()
                with measure_operation(self.base.device) as measurement:
                    for step, batch in enumerate(tqdm(train_loader, desc=f'CLIP-B/16 {case_name}: epoch 1/1'), start=1):
                        self.sync()
                        started = time.perf_counter()
                        images = batch['image'].to(self.base.device, non_blocking=True)
                        labels = batch['label'].to(self.base.device, non_blocking=True)
                        optimizer.zero_grad(set_to_none=True)
                        features = model.encoder(images)
                        logits = model.head(features)
                        loss = nn.functional.cross_entropy(logits, labels)
                        row = {'model_name': 'clip_b16', 'phase': 'train', 'case': case_name, 'epoch': 1,
                               'step': step, 'sample_ids': list(batch['sample_id']),
                               'head_lr': optimizer.param_groups[0]['lr'], 'encoder_lr': optimizer.param_groups[1]['lr'],
                               **embedding_statistics(features), **tensor_statistics(logits, 'logit')}
                        if not row['embedding_finite'] or not row['logit_finite'] or not bool(torch.isfinite(loss)):
                            save_run_metadata({**row, 'failure_point': 'forward/loss'}, directory / f'steps/step_{step:03d}.json')
                            raise FloatingPointError(f'Nonfinite forward/loss at step {step}.')
                        row.update(loss=float(loss.detach()), **prediction_statistics(logits, labels))
                        loss.backward()
                        row.update(gradient_statistics(named, regions))
                        if not row['gradient_finite_head'] or not row['gradient_finite_encoder']:
                            save_run_metadata({**row, 'failure_point': 'backward'}, directory / f'steps/step_{step:03d}.json')
                            raise FloatingPointError(f'Nonfinite gradients at step {step}.')
                        detailed = detailed_step(step, total_steps, self.interval)
                        before = parameter_snapshot(named) if detailed else None
                        self.sync()
                        optimizer_started = time.perf_counter()
                        optimizer.step()
                        self.sync()
                        row['optimizer_step_wall_sec'] = time.perf_counter() - optimizer_started
                        if before is not None:
                            row.update(update_statistics(named, regions, before))
                            before = None
                        row['batch_instrumented_wall_sec'] = time.perf_counter() - started
                        save_run_metadata(row, directory / f'steps/step_{step:03d}.json')
                        records.append(row)
                        if detailed and (not row['parameters_finite_head'] or not row['parameters_finite_encoder']):
                            raise FloatingPointError(f'Nonfinite parameters after optimizer step {step}.')
                        train_loss_sum += float(loss.detach()) * len(labels)
                        train_labels.extend(batch['label'].tolist())
                        train_scores.append(logits.detach().cpu().numpy())
                        # Release saved tensors before running additional validation passes.
                        del images, labels, features, logits, loss
                        if detailed:
                            probe, _, payload = self.evaluate_validation(model, probe_loader, fixed_head, reference_features)
                            if payload[0] != probe_ids:
                                raise ValueError('The fixed validation probe order changed.')
                            probe.update(step=step, scope='balanced_validation_probe')
                            probe_rows.append(probe)
                            save_run_metadata(probe, directory / f'probes/step_{step:03d}.json')
                            export_predictions(payload, directory / f'probes/step_{step:03d}_predictions.parquet',
                                               'clip_b16', 'eval', 'validation')
                    final_full, _, final_payload = self.evaluate_validation(model, full_val_loader, fixed_head)
                save_run_metadata({**final_full, 'step': total_steps, 'scope': 'full_validation'},
                                  directory / f'validation/step_{total_steps:03d}_metrics.json')
                export_predictions(final_payload, directory / f'validation/step_{total_steps:03d}_predictions.parquet',
                                   'clip_b16', 'eval', 'validation')
                scores = np.concatenate(train_scores)
                train_metrics = evaluate_predictions(train_labels, scores.argmax(axis=1).tolist(), scores)
                train_metrics['loss'] = train_loss_sum / len(train_labels)
                if len(train_labels) != 2944:
                    raise ValueError('Expected exactly one full training epoch over 2,944 images.')
                pd.DataFrame(records).to_csv(directory / 'steps.csv', index=False)
                scalar_probes = [{key: value for key, value in row.items() if not isinstance(value, (dict, list))}
                                 for row in probe_rows]
                pd.DataFrame(scalar_probes).to_csv(directory / 'probes.csv', index=False)
                history = {'model_name': 'clip_b16', 'phase': 'train', 'epoch': 1, 'case': case_name,
                           'train_loss': train_metrics['loss'], 'val_loss': final_full['loss'],
                           'train_accuracy': train_metrics['accuracy'], 'val_accuracy': final_full['accuracy'],
                           'train_macro_f1': train_metrics['macro_f1'], 'val_macro_f1': final_full['macro_f1'],
                           'learning_rate': None, **rates, 'epoch_time_sec': measurement['duration_sec']}
                save_training_history([history], directory / 'history.csv')
                save_run_metadata({'train': train_metrics, 'validation': final_full, 'initial_validation': initial_full},
                                  directory / 'epoch_001_metrics.json')
                result = {**config, **final_full, 'split': 'validation', 'status': 'completed',
                          'training_time_sec': None, 'diagnostic_epoch_time_sec': measurement['duration_sec'],
                          'peak_vram_mb': measurement['peak_vram_mb'], 'num_inference_samples': 736,
                          'total_parameters': counts['total_parameters'], 'trainable_parameters': counts['trainable_parameters'],
                          'completed_epochs': 1, 'training_steps': total_steps,
                          'initial_validation_macro_f1': initial_full['macro_f1'],
                          'initial_fixed_readout_macro_f1': initial_full.get('fixed_readout_macro_f1'),
                          'initial_head_matches_original_full_run': matches_original,
                          'diagnostic_timing_is_not_a_training_benchmark': True}
                save_metrics(result, directory / 'metrics.json')
                save_metrics({key: value for key, value in result.items() if key not in ('per_class', 'confusion_matrix')},
                             directory / 'metrics.csv')
                if self.save_final:
                    atomic_checkpoint({'model_name': 'clip_b16', 'phase': 'train', 'epoch': 1, 'config': config,
                                       'validation_macro_f1': final_full['macro_f1'],
                                       'model_state_dict': {key: value.detach().cpu() for key, value in model.state_dict().items()}},
                                      directory / 'snapshots/clip_b16_epoch_001.pt')
                print(f"{case_name}: validation F1={final_full['macro_f1']:.2%}; "
                      f"dominant predicted class share={final_full['dominant_class_fraction']:.2%}")
            return result
        finally:
            model = optimizer = fixed_head = before = named = None
            images = labels = features = logits = loss = None
            gc.collect()
            if self.base.device.type == 'cuda':
                torch.cuda.empty_cache()
