"""Experiment 06: named, reproducible image-only adaptation runs.

Importing this module never downloads data, builds models or starts experiments.
Torch/torchvision are notebook dependencies; OpenCLIP is imported only for VLMs.
"""
from __future__ import annotations

import copy
import gc
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import random
import re
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
import torchvision
from torchvision import models, transforms
from tqdm.auto import tqdm

from .dataset import DATASET_ID, DATASET_REVISION, PetDataset
from .evaluation import evaluate_predictions
from .experiment_logging import (
    logged_run, measure_operation, save_metrics, save_predictions,
    save_run_metadata, save_training_history,
)

STRATEGIES = ('linear_probe', 'partial_fine_tuning', 'full_fine_tuning')
STRATEGY_LABELS = {'linear_probe': 'Linear probe', 'partial_fine_tuning': 'Partial fine-tuning',
                   'full_fine_tuning': 'Full fine-tuning'}
DEFAULT_SETTINGS = {'epochs': 10, 'batch_size': 32, 'learning_rate': 1e-4,
                    'weight_decay': 1e-4, 'num_workers': 0,
                    'optimizer': 'Adam', 'loss': 'CrossEntropyLoss'}
# The terminal linear head is identical to Experiment 03. Earlier AlexNet/MobileNet
# classifier layers belong to the pretrained feature extractor, not the new head.
TV_SPECS = {
    'alexnet': ('AlexNet', 'AlexNet_Weights.IMAGENET1K_V1', 'classifier.6', ['features.10']),
    'resnet34': ('ResNet-34', 'ResNet34_Weights.IMAGENET1K_V1', 'fc', ['layer4']),
    'resnet50': ('ResNet-50', 'ResNet50_Weights.IMAGENET1K_V2', 'fc', ['layer4']),
    'efficientnet_b0': ('EfficientNet-B0', 'EfficientNet_B0_Weights.IMAGENET1K_V1',
                       'classifier.1', ['features.7', 'features.8']),
    'mobilenet_v3_large': ('MobileNetV3-Large', 'MobileNet_V3_Large_Weights.IMAGENET1K_V2',
                          'classifier.3', ['features.13', 'features.14', 'features.15',
                                           'features.16', 'classifier.0']),
    'convnext_tiny': ('ConvNeXt-Tiny', 'ConvNeXt_Tiny_Weights.IMAGENET1K_V1',
                      'classifier.2', ['features.6', 'features.7', 'classifier.0']),
    'swin_t': ('Swin-T', 'Swin_T_Weights.IMAGENET1K_V1', 'head', ['features.6', 'features.7', 'norm']),
}
VLM_SPECS = {
    'clip_b32': ('CLIP ViT-B/32', 'timm/vit_base_patch32_clip_224.openai',
                 'a6f597a30f7b82c51704746581f9a4e41421e878'),
    'clip_b16': ('CLIP ViT-B/16', 'timm/vit_base_patch16_clip_224.openai',
                 '977e3dd0ec55ab8da155f2fbeb6b5f54948b6e3d'),
    'openclip_b32': ('OpenCLIP ViT-B/32', 'laion/CLIP-ViT-B-32-laion2B-s34B-b79K',
                     '1a25a446712ba5ee05982a381eed697ef9b435cf'),
    'siglip_b16': ('SigLIP ViT-B/16', 'timm/ViT-B-16-SigLIP',
                   '41f575766f40e752fdd1383e9565b7f02388c1c4'),
    'mobileclip_s1': ('MobileCLIP-S1', 'apple/MobileCLIP-S1-OpenCLIP',
                     '59d35241939f6942255489b83c9068e48ebf57f8'),
}
VLM_PARTIAL = {
    'clip_b32': ['encoder.transformer.resblocks.11', 'encoder.ln_post', 'encoder.proj'],
    'clip_b16': ['encoder.transformer.resblocks.11', 'encoder.ln_post', 'encoder.proj'],
    'openclip_b32': ['encoder.transformer.resblocks.11', 'encoder.ln_post', 'encoder.proj'],
    'siglip_b16': ['encoder.trunk.blocks.11', 'encoder.trunk.norm', 'encoder.trunk.attn_pool'],
    'mobileclip_s1': ['encoder.trunk.stages.3', 'encoder.trunk.final_conv',
                       'encoder.trunk.head', 'encoder.head'],
}
MODEL_NAMES = {**{name: spec[0] for name, spec in TV_SPECS.items()},
               **{name: spec[0] for name, spec in VLM_SPECS.items()}}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def rgb_image(image):
    return image.convert('RGB')


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_member(model: nn.Module, path: str):
    value = model
    for component in path.split('.'):
        value = getattr(value, component)
    if not isinstance(value, (nn.Module, nn.Parameter)):
        raise TypeError(f'{path} is not a module or parameter.')
    return value


def configure_trainability(model: nn.Module, strategy: str, head_path: str,
                           partial_paths: list[str]) -> dict:
    """Freeze parameters explicitly and report exact trainable tensor names."""
    if strategy not in STRATEGIES:
        raise ValueError(f'Unknown adaptation strategy: {strategy}')
    model.requires_grad_(False)
    paths = [head_path] if strategy == 'linear_probe' else [head_path, *partial_paths]
    if strategy == 'full_fine_tuning':
        model.requires_grad_(True)
        paths = []
    else:
        for path in paths:
            resolve_member(model, path).requires_grad_(True)
    head = resolve_member(model, head_path)
    head_ids = {id(parameter) for parameter in head.parameters()}
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    if trainable == 0 or (strategy != 'full_fine_tuning' and trainable == total):
        raise ValueError('The requested freezing policy did not produce the expected parameter partition.')
    return {
        'total_parameters': total, 'trainable_parameters': trainable,
        'frozen_parameters': total - trainable,
        'head_parameters': sum(parameter.numel() for parameter in head.parameters()),
        'backbone_parameters': total - sum(parameter.numel() for parameter in head.parameters()),
        'trainable_backbone_parameters': sum(parameter.numel() for parameter in model.parameters()
                                             if parameter.requires_grad and id(parameter) not in head_ids),
        'unfrozen_modules_or_parameters': ['<entire image classifier>'] if not paths else paths,
        'trainable_parameter_names': [name for name, parameter in model.named_parameters() if parameter.requires_grad],
        'frozen_module_policy': 'eval mode, including frozen BatchNorm running statistics and dropout',
    }


def set_training_mode(model: nn.Module, strategy: str, head_path: str,
                      partial_paths: list[str]) -> None:
    """requires_grad=False alone does not freeze BatchNorm state/dropout behaviour."""
    if strategy == 'full_fine_tuning':
        model.train()
        return
    if strategy not in STRATEGIES:
        raise ValueError(f'Unknown adaptation strategy: {strategy}')
    model.eval()
    for path in [head_path, *(partial_paths if strategy == 'partial_fine_tuning' else [])]:
        member = resolve_member(model, path)
        if isinstance(member, nn.Module):
            member.train()


class ImageClassifier(nn.Module):
    """Pretrained VLM projected image embedding plus an ordinary linear head.

    Text towers, logit scale/bias and text prototypes are absent. Raw projected
    embeddings are used consistently in all three strategies; no cosine classifier.
    """
    def __init__(self, encoder: nn.Module, dimension: int, num_classes: int):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(dimension, num_classes)

    def forward(self, images):
        features = self.encoder(images)
        if not isinstance(features, torch.Tensor) or features.ndim != 2:
            raise ValueError('The image encoder must return a pooled [batch, embedding_dimension] tensor.')
        return self.head(features)


def build_classifier(name: str, metadata: dict, num_classes: int, *, pretrained: bool,
                      cache_dir: Path) -> nn.Module:
    """Only called explicitly by training/test cells. Tests need no downloads."""
    if name in TV_SPECS:
        enum, value = TV_SPECS[name][1].split('.')
        weights = getattr(getattr(models, enum), value) if pretrained else None
        model = getattr(models, name)(weights=weights)
        path = metadata['head_path']
        original_head = resolve_member(model, path)
        parent, _, attribute = path.rpartition('.')
        target = model.get_submodule(parent) if parent else model
        setattr(target, attribute, nn.Linear(original_head.in_features, num_classes))
        return model
    from open_clip.model import _build_vision_tower
    architecture = copy.deepcopy(metadata['architecture']['model_cfg'])
    vision_cfg = architecture['vision_cfg']
    # All initialization, including evaluation construction, is strictly offline
    # unless the explicit pretrained weight-loading branch below is requested.
    vision_cfg['timm_model_pretrained'] = False
    vision_cfg['output_tokens'] = False
    visual = _build_vision_tower(architecture['embed_dim'], vision_cfg,
                                 quick_gelu=architecture.get('quick_gelu', False))
    if pretrained:
        from huggingface_hub import hf_hub_download
        from safetensors import safe_open
        _, repo, revision = VLM_SPECS[name]
        path = hf_hub_download(repo, 'open_clip_model.safetensors', revision=revision,
                                cache_dir=cache_dir / 'hub')
        with safe_open(path, framework='pt', device='cpu') as checkpoint:
            state = {key.removeprefix('visual.'): checkpoint.get_tensor(key)
                     for key in checkpoint.keys() if key.startswith('visual.')}
        if not state:
            raise ValueError('Pinned checkpoint has no visual.* image-encoder tensors.')
        visual.load_state_dict(state, strict=True)
        del state
    return ImageClassifier(visual, architecture['embed_dim'], num_classes)


def model_metadata(name: str, cache_dir: Path) -> tuple[dict, Any, Any]:
    """Resolve preprocessing, architecture and explicit partial-unfreezing policy."""
    if name in TV_SPECS:
        _, enum_value, head_path, partial = TV_SPECS[name]
        enum, value = enum_value.split('.')
        preset = getattr(getattr(models, enum), value).transforms()
        metadata = {'family': 'torchvision', 'checkpoint_id': f'torchvision/{enum_value}',
                    'head_path': head_path, 'partial_paths': partial,
                    'architecture': {'torchvision_model': name}, 'image_size': 224,
                    'initialization': 'imagenet_pretrained'}
        mean, std, interpolation, size = preset.mean, preset.std, preset.interpolation, 224
        evaluation = transforms.Compose([transforms.Lambda(rgb_image), preset])
    elif name in VLM_SPECS:
        from huggingface_hub import hf_hub_download
        from open_clip.transform import image_transform
        _, repo, revision = VLM_SPECS[name]
        config_path = Path(hf_hub_download(repo, 'open_clip_config.json', revision=revision,
                                           cache_dir=cache_dir / 'hub'))
        architecture = read_json(config_path)
        prep = architecture['preprocess_cfg']
        size = architecture['model_cfg']['vision_cfg'].get('image_size', 224)
        if not isinstance(size, int):
            raise ValueError('Expected the fixed square input size used in Experiments 01/02.')
        mean, std = prep['mean'], prep['std']
        interpolation = {'bicubic': transforms.InterpolationMode.BICUBIC,
                         'bilinear': transforms.InterpolationMode.BILINEAR}[prep.get('interpolation', 'bicubic')]
        evaluation = transforms.Compose([
            transforms.Lambda(rgb_image),
            image_transform(size, is_train=False, mean=mean, std=std,
                            interpolation=prep.get('interpolation', 'bicubic'),
                            resize_mode=prep.get('resize_mode', 'shortest')),
        ])
        metadata = {'family': 'vlm_image_only', 'checkpoint_id': f'{repo}@{revision}',
                    'head_path': 'head', 'partial_paths': VLM_PARTIAL[name], 'architecture': architecture,
                    'image_size': size, 'initialization': 'vision_language_pretrained',
                    'feature_definition': 'raw projected pooled image embedding',
                    'text_encoder_included': False}
    else:
        raise ValueError(f'Unknown model: {name}')
    training = transforms.Compose([
        transforms.Lambda(rgb_image),
        transforms.RandomResizedCrop(size, scale=(0.8, 1.0), interpolation=interpolation),
        transforms.RandomHorizontalFlip(p=0.5), transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    metadata['preprocessing'] = {'color_mode': 'RGB', 'train': repr(training), 'eval': repr(evaluation)}
    return metadata, training, evaluation


def evaluation_transform(metadata: dict):
    """Reconstruct preprocessing using saved metadata only, never remote weights."""
    if metadata['family'] == 'torchvision':
        enum, value = metadata['checkpoint_id'].split('/')[-1].split('.')
        return transforms.Compose([transforms.Lambda(rgb_image), getattr(getattr(models, enum), value).transforms()])
    from open_clip.transform import image_transform
    prep = metadata['architecture']['preprocess_cfg']
    return transforms.Compose([
        transforms.Lambda(rgb_image),
        image_transform(metadata['image_size'], is_train=False, mean=prep['mean'], std=prep['std'],
                        interpolation=prep.get('interpolation', 'bicubic'),
                        resize_mode=prep.get('resize_mode', 'shortest')),
    ])


def atomic_checkpoint(payload: dict, path: Path) -> None:
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        torch.save(payload, stream)
    temporary.replace(path)


def run_pass(model, loader, device, description, *, optimizer=None):
    """Time the complete pass; caller controls frozen module modes separately."""
    criterion = nn.CrossEntropyLoss()
    truth, batches, sample_ids = [], [], []
    loss_sum = 0.0
    with measure_operation(device) as measurement:
        with torch.set_grad_enabled(optimizer is not None):
            for batch in tqdm(loader, desc=description):
                images = batch['image'].to(device, non_blocking=True)
                labels = batch['label'].to(device, non_blocking=True)
                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
                logits = model(images)
                loss = criterion(logits, labels)
                if optimizer is not None:
                    loss.backward()
                    optimizer.step()
                loss_sum += loss.item() * len(labels)
                truth.extend(batch['label'].tolist())
                batches.append(logits.detach().cpu().numpy())
                sample_ids.extend(batch['sample_id'])
    scores = np.concatenate(batches, axis=0)
    predictions = scores.argmax(axis=1).tolist()
    metrics = evaluate_predictions(truth, predictions, scores)
    metrics['loss'] = loss_sum / len(truth)
    return metrics, measurement, (sample_ids, truth, predictions, scores)


def export_predictions(payload, path, model, phase, split):
    ids, truth, predictions, scores = payload
    save_predictions([
        {'model_name': model, 'phase': phase, 'sample_id': sample_id, 'split': split,
         'true_label': int(label), 'predicted_label': int(prediction),
         'class_scores': row.tolist(), 'score_type': 'logits'}
        for sample_id, label, prediction, row in zip(ids, truth, predictions, scores)
    ], path)


class AdaptationExperiment:
    def __init__(self, root, dataset, splits, class_names, *, device='cuda', seed=42,
                 settings=None, overwrite=False, reuse_experiment03=True,
                 head_learning_rate=None, encoder_learning_rate=None, run_suffix=''):
        self.root = Path(root).resolve()
        self.directory = self.root / 'experiments/06_feature_extraction'
        self.logs = self.directory / 'logs'
        self.checkpoints = self.directory / 'checkpoint'
        self.cache = self.root / '.cache/huggingface'
        self.data_dir = self.root / 'data'
        self.dataset, self.splits, self.class_names = dataset, splits, list(class_names)
        self.device, self.seed = torch.device(device), seed
        self.settings = {**DEFAULT_SETTINGS, **(settings or {})}
        self.overwrite, self.reuse_experiment03 = overwrite, reuse_experiment03
        self.head_learning_rate = head_learning_rate
        self.encoder_learning_rate = encoder_learning_rate
        self.run_suffix = run_suffix
        if run_suffix and (not isinstance(run_suffix, str) or
                           not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', run_suffix)):
            raise ValueError('run_suffix must be a plain readable name without path separators.')
        for rate in (head_learning_rate, encoder_learning_rate):
            if rate is not None and (not math.isfinite(rate) or rate <= 0):
                raise ValueError('Head and encoder learning rates must be finite positive numbers.')
        sizes = {name: len(splits[name]['indices']) for name in ('train', 'validation', 'test')}
        if sizes != {'train': 2944, 'validation': 736, 'test': 3669} or len(class_names) != 37:
            raise ValueError('Experiment 06 requires the original fixed 37-class dataset splits.')
        if self.settings['optimizer'] != 'Adam' or self.settings['loss'] != 'CrossEntropyLoss':
            raise ValueError('This implementation uses Adam and cross-entropy.')
        if self.settings['epochs'] != 10:
            raise ValueError('Use the predefined 10-epoch budget for this matched comparison.')
        self.split_id = splits['train']['split_id']
        if any(splits[name]['split_id'] != self.split_id for name in sizes):
            raise ValueError('The split definitions must belong to one fixed split set.')

    def relative(self, path):
        return Path(path).relative_to(self.root).as_posix()

    def _run_name(self, name, strategy, phase):
        suffix = getattr(self, 'run_suffix', '')
        return f'{name}_{strategy}_{phase}' + (f'_{suffix}' if suffix else '')

    def _snapshot_name(self, name, strategy, kind):
        suffix = getattr(self, 'run_suffix', '')
        return f'{name}_{strategy}_{kind}' + (f'_{suffix}' if suffix else '') + '.pt'

    def _split_rates(self):
        return (getattr(self, 'head_learning_rate', None) is not None or
                getattr(self, 'encoder_learning_rate', None) is not None)

    def _rates(self):
        head = getattr(self, 'head_learning_rate', None)
        encoder = getattr(self, 'encoder_learning_rate', None)
        return {'head_learning_rate': self.settings['learning_rate'] if head is None else head,
                'encoder_learning_rate': self.settings['learning_rate'] if encoder is None else encoder}

    def build_optimizer(self, model, head_path):
        # Preserve the original single-group optimizer unless split rates are requested.
        if not self._split_rates():
            return torch.optim.Adam([parameter for parameter in model.parameters() if parameter.requires_grad],
                                     lr=self.settings['learning_rate'], weight_decay=self.settings['weight_decay'])
        head_ids = {id(parameter) for parameter in resolve_member(model, head_path).parameters()}
        head = [parameter for parameter in model.parameters() if parameter.requires_grad and id(parameter) in head_ids]
        encoder = [parameter for parameter in model.parameters() if parameter.requires_grad and id(parameter) not in head_ids]
        if not head:
            raise ValueError('The classification head must contain trainable parameters.')
        rates = self._rates()
        groups = [{'name': 'head', 'params': head, 'lr': rates['head_learning_rate']}]
        if encoder:
            groups.append({'name': 'encoder', 'params': encoder, 'lr': rates['encoder_learning_rate']})
        # No encoder group is created for linear probing: its parameters remain frozen.
        return torch.optim.Adam(groups, weight_decay=self.settings['weight_decay'])

    def loader(self, split, transform, *, shuffle=False, settings=None):
        settings = settings or self.settings
        dataset = PetDataset(self.dataset, split, transform=transform, data_dir=self.data_dir)
        return DataLoader(dataset, batch_size=settings['batch_size'], shuffle=shuffle,
                          generator=torch.Generator().manual_seed(self.seed) if shuffle else None,
                          num_workers=settings['num_workers'], pin_memory=self.device.type == 'cuda')

    def runtime(self):
        versions = {}
        for name in ('torch', 'torchvision', 'open_clip_torch', 'timm', 'safetensors',
                     'numpy', 'pandas', 'datasets', 'huggingface_hub'):
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                versions[name] = None
        return {'device': str(self.device), 'gpu_name': torch.cuda.get_device_name(self.device)
                if self.device.type == 'cuda' else None, 'platform': platform.platform(),
                'versions': versions, 'cuda_version': torch.version.cuda,
                'cudnn_version': torch.backends.cudnn.version(), 'torch_threads': torch.get_num_threads(),
                'cudnn_deterministic': torch.backends.cudnn.deterministic,
                'cudnn_benchmark': torch.backends.cudnn.benchmark,
                'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
                'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32, 'precision': 'float32'}

    def config(self, name, strategy, metadata):
        config = {
            'experiment_id': '06', 'model_name': name, 'phase': 'train',
            'training_mode': strategy, 'initialization': metadata['initialization'],
            'checkpoint_id': metadata['checkpoint_id'], 'seed': self.seed,
            'dataset_id': DATASET_ID, 'dataset_revision': DATASET_REVISION,
            'dataset_split_id': self.split_id, 'class_names': self.class_names,
            'num_train_samples': 2944, 'num_validation_samples': 736,
            'hyperparameters': dict(self.settings), 'model_metadata': metadata,
            'preprocessing': metadata['preprocessing'],
            'checkpoint_selection': {'split': 'validation', 'metric': 'macro_f1', 'mode': 'max',
                                     'tie_break': 'earliest_epoch'},
            'feature_cache': False, 'early_stopping': False,
            'measurement_convention': 'Separate train/validation passes including loading, augmentation, '
                'transfers, loss and CPU logits; excludes metrics, checkpoint writes and exports. '
                'Frozen image encoders still run on every image in every epoch; no offline feature cache.',
            **self.runtime(),
        }
        if getattr(self, 'run_suffix', ''):
            config['run_suffix'] = self.run_suffix
        if self._split_rates():
            rates = self._rates()
            config['hyperparameters'] = {**self.settings, 'learning_rate': None, **rates}
            config['optimizer_parameter_groups'] = [{'name': 'head', 'learning_rate': rates['head_learning_rate']}]
            if strategy != 'linear_probe':
                config['optimizer_parameter_groups'].append({'name': 'encoder', 'learning_rate': rates['encoder_learning_rate']})
            config['learning_rate_policy'] = 'Separate rates for the new head and unfrozen encoder parameters.'
            config['effective_encoder_learning_rate'] = None if strategy == 'linear_probe' else rates['encoder_learning_rate']
        return config

    def _checkpoint_directory(self, name, strategy):
        directory = self.checkpoints / self._run_name(name, strategy, 'train')
        if directory.exists() and any(directory.iterdir()) and not self.overwrite:
            raise FileExistsError(f'Existing snapshots: {directory}. Set OVERWRITE=True only to replace this run.')
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def reuse_pretrained_training(self, name, config):
        """Register genuine Experiment 03 history and weights without retraining."""
        source_dir = self.root / 'experiments/03_supervised_architecture_benchmark'
        train_dir = source_dir / 'logs' / f'{name}_train'
        if not (train_dir / 'completed.json').is_file():
            raise FileNotFoundError(f'Missing completed pretrained training: {train_dir}')
        source_config = read_json(train_dir / 'config.json')
        summary = read_json(train_dir / 'training_summary.json')
        fields = ('model_name', 'initialization', 'training_mode', 'seed', 'checkpoint_id',
                  'dataset_revision', 'dataset_split_id', 'class_names', 'num_train_samples',
                  'num_validation_samples', 'hyperparameters', 'preprocessing', 'checkpoint_selection')
        differences = [field for field in fields if source_config.get(field) != config.get(field)]
        if differences:
            raise ValueError(f'Experiment 03 cannot be reused for {name}: {differences}. '
                             'Disable REUSE_EXPERIMENT03 to run a matched full fine-tuning condition.')
        checkpoint = source_dir / 'checkpoint' / f'{name}_train' / f'{name}_best.pt'
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        history = pd.read_csv(train_dir / 'history.csv')
        if history['epoch'].tolist() != list(range(1, 11)):
            raise ValueError('Expected a complete 10-epoch pretrained reference.')
        selected = history.loc[history['val_macro_f1'].idxmax()]
        if (int(selected['epoch']) != summary['best_epoch'] or
                not np.isclose(selected['val_macro_f1'], summary['best_validation_macro_f1'])):
            raise ValueError('Pretrained history and checkpoint selection disagree.')
        counts = read_json(train_dir / 'parameters.json')
        counts = {key: counts[key] for key in ('total_parameters', 'trainable_parameters')}
        counts.update(frozen_parameters=0, unfrozen_modules_or_parameters=['<entire image classifier>'],
                      trainable_parameter_names=None)
        config = {**config, 'training_origin': 'reused_experiment03',
                  'source_training_config': source_config,
                  'source_training_log': self.relative(train_dir),
                  'reuse_notes': 'Recorded source timing/hardware is retained; no new training was measured. '
                                'Source history lacks full per-epoch confusion matrices/top-5 metrics.'}
        name_phase = self._run_name(name, 'full_fine_tuning', 'train')
        with logged_run(self.logs, config, directory_name=name_phase, overwrite=self.overwrite) as directory:
            destination = self._checkpoint_directory(name, 'full_fine_tuning')
            reference_path = destination / 'checkpoint_reference.json'
            if self.overwrite and reference_path.exists():
                reference_path.unlink()
            save_run_metadata({'source_checkpoint': self.relative(checkpoint),
                               'source_training_config': source_config}, reference_path)
            rows = history.to_dict(orient='records')
            for row in rows:
                row['training_mode'] = 'full_fine_tuning'
                row['reused_from_experiment'] = '03'
                save_training_history([row], directory / 'epochs' / f"epoch_{row['epoch']:03d}.csv")
            save_training_history(rows, directory / 'history.csv')
            save_training_history(rows, directory / 'history.json')
            save_run_metadata(counts, directory / 'parameters.json')
            save_run_metadata({'config': source_config, 'summary': summary,
                               'history_path': self.relative(train_dir / 'history.csv')}, directory / 'source_reference.json')
            result = {**summary, **counts, 'model_name': name, 'training_mode': 'full_fine_tuning',
                      'completed_epochs': 10, 'best_checkpoint': self.relative(checkpoint),
                      'training_origin': 'reused_experiment03', 'checkpoint_config': source_config,
                      'source_runtime': {key: source_config.get(key) for key in
                                         ('device', 'gpu_name', 'versions', 'cudnn_deterministic', 'cudnn_benchmark')}}
            save_run_metadata(result, directory / 'training_summary.json')
        return result

    def train_one(self, name, strategy):
        if strategy not in STRATEGIES:
            raise ValueError(strategy)
        metadata, training_transform, validation_transform = model_metadata(name, self.cache)
        config = self.config(name, strategy, metadata)
        if (strategy == 'full_fine_tuning' and name in TV_SPECS and self.reuse_experiment03
                and not self._split_rates()):
            result = self.reuse_pretrained_training(name, config)
            print(f'{name}/{strategy}: reused completed Experiment 03 training.')
            return result
        model = optimizer = None
        try:
            with logged_run(self.logs, config, directory_name=self._run_name(name, strategy, 'train'),
                            overwrite=self.overwrite) as directory:
                checkpoint_dir = self._checkpoint_directory(name, strategy)
                seed_everything(self.seed)
                torch.hub.set_dir(str(self.root / '.cache/torch'))
                model = build_classifier(name, metadata, 37, pretrained=True, cache_dir=self.cache)
                counts = configure_trainability(model, strategy, metadata['head_path'], metadata['partial_paths'])
                save_run_metadata(counts, directory / 'parameters.json')
                atomic_checkpoint({'head_state_dict': resolve_member(model, metadata['head_path']).state_dict(),
                                   'seed': self.seed}, checkpoint_dir / self._snapshot_name(name, strategy, 'initial_head'))
                model = model.to(self.device)
                optimizer = self.build_optimizer(model, metadata['head_path'])
                if self._split_rates():
                    save_run_metadata({'groups': [{'name': group['name'], 'learning_rate': group['lr'],
                                                  'parameter_count': sum(parameter.numel() for parameter in group['params'])}
                                                 for group in optimizer.param_groups]}, directory / 'optimizer_groups.json')
                train_loader = self.loader('train', training_transform, shuffle=True)
                val_loader = self.loader('validation', validation_transform)
                history, best_f1, best_epoch = [], -1.0, None
                train_seconds = val_seconds = 0.0
                train_peak = val_peak = None
                best_path = checkpoint_dir / self._snapshot_name(name, strategy, 'best')
                for epoch in range(1, self.settings['epochs'] + 1):
                    set_training_mode(model, strategy, metadata['head_path'], metadata['partial_paths'])
                    train_metrics, train_measurement, train_payload = run_pass(
                        model, train_loader, self.device, f'{name}/{strategy} train {epoch}/10', optimizer=optimizer)
                    del train_payload
                    # Validation must never update BatchNorm buffers or dropout state.
                    model.eval()
                    val_metrics, val_measurement, val_payload = run_pass(
                        model, val_loader, self.device, f'{name}/{strategy} validation {epoch}/10')
                    train_seconds += train_measurement['duration_sec']
                    val_seconds += val_measurement['duration_sec']
                    if train_measurement['peak_vram_mb'] is not None:
                        train_peak = max(train_peak or 0, train_measurement['peak_vram_mb'])
                        val_peak = max(val_peak or 0, val_measurement['peak_vram_mb'])
                    row = {'model_name': name, 'phase': 'train', 'training_mode': strategy, 'epoch': epoch,
                           'train_loss': train_metrics['loss'], 'val_loss': val_metrics['loss'],
                           'learning_rate': optimizer.param_groups[0]['lr'],
                           'training_time_sec': train_measurement['duration_sec'],
                           'validation_time_sec': val_measurement['duration_sec'],
                           'epoch_time_sec': train_measurement['duration_sec'] + val_measurement['duration_sec'],
                           'cumulative_training_time_sec': train_seconds,
                           'cumulative_validation_time_sec': val_seconds,
                           'cumulative_train_validation_time_sec': train_seconds + val_seconds,
                           'training_peak_vram_mb': train_measurement['peak_vram_mb'],
                           'validation_peak_vram_mb': val_measurement['peak_vram_mb'],
                           'train_validation_accuracy_gap': train_metrics['accuracy'] - val_metrics['accuracy'],
                           'train_validation_macro_f1_gap': train_metrics['macro_f1'] - val_metrics['macro_f1']}
                    for key in ('accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'top5_accuracy'):
                        row[f'train_{key}'], row[f'val_{key}'] = train_metrics[key], val_metrics[key]
                    if self._split_rates():
                        actual_rates = {group['name']: group['lr'] for group in optimizer.param_groups}
                        row.update(learning_rate=None, head_learning_rate=actual_rates['head'],
                                   encoder_learning_rate=actual_rates.get('encoder'))
                    history.append(row)
                    save_training_history([row], directory / 'epochs' / f'epoch_{epoch:03d}.csv')
                    save_run_metadata({'epoch': epoch, 'model_name': name, 'training_mode': strategy,
                                       'train': train_metrics, 'validation': val_metrics},
                                      directory / 'epochs' / f'epoch_{epoch:03d}_metrics.json')
                    if val_metrics['macro_f1'] > best_f1:
                        best_f1, best_epoch = val_metrics['macro_f1'], epoch
                        atomic_checkpoint({'model_name': name, 'phase': 'train', 'training_mode': strategy,
                                           'epoch': epoch, 'validation_macro_f1': best_f1,
                                           'validation_metrics': val_metrics, 'config': config,
                                           'model_state_dict': {key: value.detach().cpu()
                                                                for key, value in model.state_dict().items()},
                                           'total_parameters': counts['total_parameters'],
                                           'trainable_parameters': counts['trainable_parameters']}, best_path)
                        export_predictions(val_payload, directory / 'validation_snapshots' /
                                           f'epoch_{epoch:03d}_predictions.parquet', name, 'eval', 'validation')
                    del val_payload
                    print(f"Epoch {epoch}: train F1={train_metrics['macro_f1']:.4f}; "
                          f"validation F1={val_metrics['macro_f1']:.4f}")
                save_training_history(history, directory / 'history.csv')
                save_training_history(history, directory / 'history.json')
                result = {'model_name': name, 'phase': 'train', 'training_mode': strategy,
                          'completed_epochs': self.settings['epochs'], 'best_epoch': best_epoch,
                          'best_validation_macro_f1': best_f1, 'best_checkpoint': self.relative(best_path),
                          'training_time_sec': train_seconds, 'validation_time_sec': val_seconds,
                          'training_peak_vram_mb': train_peak, 'validation_peak_vram_mb': val_peak,
                          'training_origin': 'experiment06', 'checkpoint_config': config, **counts}
                save_run_metadata(result, directory / 'training_summary.json')
            return result
        finally:
            del model, optimizer
            gc.collect()
            if self.device.type == 'cuda':
                torch.cuda.empty_cache()

    def train_model(self, name, strategies=STRATEGIES):
        return {strategy: self.train_one(name, strategy) for strategy in strategies}

    def evaluate_one(self, name, strategy):
        train_dir = self.logs / self._run_name(name, strategy, 'train')
        if not (train_dir / 'completed.json').is_file():
            raise FileNotFoundError(f'Complete this training condition first: {train_dir}')
        config = read_json(train_dir / 'config.json')
        summary = read_json(train_dir / 'training_summary.json')
        history = pd.read_csv(train_dir / 'history.csv')
        if history['epoch'].tolist() != list(range(1, config['hyperparameters']['epochs'] + 1)):
            raise ValueError('Incomplete checkpoint-selection history.')
        selected = history.loc[history['val_macro_f1'].idxmax()]
        if (config['model_name'] != name or config['training_mode'] != strategy
                or config['dataset_revision'] != DATASET_REVISION or config['dataset_split_id'] != self.split_id
                or config['class_names'] != self.class_names or summary['best_epoch'] != int(selected['epoch'])
                or not np.isclose(summary['best_validation_macro_f1'], selected['val_macro_f1'])):
            raise ValueError('Training metadata does not match the validation-selected model/dataset.')
        metadata = config['model_metadata']
        transform = evaluation_transform(metadata)
        if repr(transform) != config['preprocessing']['eval']:
            raise ValueError('Test preprocessing differs from the saved model configuration.')
        checkpoint_path = self.root / summary['best_checkpoint']
        test_config = {**config, 'phase': 'test', 'evaluation_split': 'test',
                       'source_training_config': config, 'training_log_dir': self.relative(train_dir),
                       'selected_checkpoint': self.relative(checkpoint_path), 'warmup_batches': 1,
                       'feature_cache': False, 'reuse_completed_test_results': False,
                       'inference_measurement': 'Fresh complete 3,669-image pass including preprocessing, loading, '
                           'device transfers, image encoder, classification head, loss and CPU logits. '
                           'Excludes model loading, one discarded warm-up batch, metrics and exports.', **self.runtime()}
        model = None
        try:
            with logged_run(self.logs, test_config, directory_name=self._run_name(name, strategy, 'test'),
                            overwrite=self.overwrite) as directory:
                checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
                if (checkpoint['model_name'] != name or checkpoint['config'] != summary['checkpoint_config']
                        or checkpoint['epoch'] != summary['best_epoch']
                        or not np.isclose(checkpoint['validation_macro_f1'], summary['best_validation_macro_f1'])):
                    raise ValueError('Saved weights do not match the selected training run.')
                seed_everything(self.seed)
                model = build_classifier(name, metadata, 37, pretrained=False, cache_dir=self.cache)
                model.load_state_dict(checkpoint.pop('model_state_dict'), strict=True)
                del checkpoint
                model = model.to(self.device).eval().requires_grad_(False)
                loader = self.loader('test', transform, settings=config['hyperparameters'])
                with torch.inference_mode():
                    warmup = next(iter(loader))['image'].to(self.device)
                    model(warmup)
                    del warmup
                    metrics, measurement, payload = run_pass(model, loader, self.device, f'{name}/{strategy} test')
                if payload[0] != self.splits['test']['sample_ids'] or len(payload[1]) != 3669:
                    raise ValueError('Evaluation did not cover the complete fixed test split in its saved order.')
                result = {**test_config, **metrics, 'split': 'test', 'status': 'completed',
                          'best_epoch': summary['best_epoch'],
                          'selected_validation_macro_f1': summary['best_validation_macro_f1'],
                          'training_origin': summary['training_origin'],
                          'training_time_sec': summary['training_time_sec'],
                          'validation_time_sec': summary['validation_time_sec'],
                          'training_peak_vram_mb': summary['training_peak_vram_mb'],
                          'training_source_runtime': summary.get('source_runtime'),
                          'feature_extraction_time_sec': None,
                          'feature_extraction_note': 'Online image encoding is included in every pass, not a separate cached stage.',
                          'inference_time_sec': measurement['duration_sec'],
                          'peak_vram_mb': measurement['peak_vram_mb'], 'num_inference_samples': len(payload[1]),
                          'total_parameters': summary['total_parameters'],
                          'trainable_parameters': summary['trainable_parameters'],
                          'frozen_parameters': summary['frozen_parameters'],
                          'latency_ms_per_image': 1000 * measurement['duration_sec'] / len(payload[1]),
                          'throughput_images_sec': len(payload[1]) / measurement['duration_sec']}
                save_metrics(result, directory / 'metrics.json')
                save_metrics({key: value for key, value in result.items() if key not in ('per_class', 'confusion_matrix')},
                             directory / 'metrics.csv')
                export_predictions(payload, directory / 'predictions.parquet', name, 'test', 'test')
                confusion = np.asarray(metrics['confusion_matrix'])
                normalized = np.divide(confusion, confusion.sum(axis=1, keepdims=True),
                                       out=np.zeros_like(confusion, dtype=float),
                                       where=confusion.sum(axis=1, keepdims=True) != 0)
                pd.DataFrame(confusion, index=self.class_names, columns=self.class_names).to_csv(directory / 'confusion_matrix.csv')
                pd.DataFrame(normalized, index=self.class_names, columns=self.class_names).to_csv(
                    directory / 'confusion_matrix_normalized.csv')
                pd.DataFrame({'class_name': self.class_names, **metrics['per_class']}).to_csv(
                    directory / 'per_class_metrics.csv', index=False)
                save_run_metadata(measurement, directory / 'timing.json')
            return result
        finally:
            del model
            gc.collect()
            if self.device.type == 'cuda':
                torch.cuda.empty_cache()

    def evaluate_model(self, name, strategies=STRATEGIES):
        records = [self.evaluate_one(name, strategy) for strategy in strategies]
        columns = ['model_name', 'training_mode', 'accuracy', 'macro_f1', 'macro_precision', 'macro_recall',
                   'top5_accuracy', 'best_epoch', 'total_parameters', 'trainable_parameters',
                   'training_time_sec', 'inference_time_sec', 'peak_vram_mb']
        return pd.DataFrame([{key: record[key] for key in columns} for record in records])
