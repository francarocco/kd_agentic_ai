"""Shared configuration, models, data splits, and checkpoint helpers."""
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms
import yaml

ROOT = Path(__file__).resolve().parents[1]
ARCHITECTURES = {
    'efficientnet_b0': (models.efficientnet_b0, models.EfficientNet_B0_Weights.DEFAULT),
    'efficientnet_b1': (models.efficientnet_b1, models.EfficientNet_B1_Weights.DEFAULT),
    'efficientnet_b2': (models.efficientnet_b2, models.EfficientNet_B2_Weights.DEFAULT),
    'efficientnet_b3': (models.efficientnet_b3, models.EfficientNet_B3_Weights.DEFAULT),
    'efficientnet_b4': (models.efficientnet_b4, models.EfficientNet_B4_Weights.DEFAULT),
}


def read_config(path):
    with Path(path).open() as handle:
        config = yaml.safe_load(handle)
    if config['dataset'] != 'CIFAR10':
        raise ValueError('This project currently supports CIFAR10 only')
    for key in ('teacher_model', 'student_model'):
        if config[key] not in ARCHITECTURES:
            raise ValueError(f'Unsupported {key}: {config[key]}')
    for key in ('teacher_epochs', 'student_epochs', 'batch_size', 'image_size'):
        if not isinstance(config[key], int) or config[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    for key in ('teacher_lr', 'student_lr'):
        if not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f'{key} must be positive and finite')
    if config['num_workers'] < 0 or not 0 < config['validation_fraction'] < 1:
        raise ValueError('Invalid num_workers or validation_fraction')
    if not math.isfinite(config['weight_decay']) or config['weight_decay'] < 0:
        raise ValueError('weight_decay must be nonnegative and finite')
    if not math.isfinite(config['entropy4_reliability_saturation']) or config['entropy4_reliability_saturation'] <= 0:
        raise ValueError('reliability saturation must be positive')
    for key in ('pretrained', 'final_student_pretrained'):
        if not isinstance(config[key], bool):
            raise ValueError(f'{key} must be a YAML boolean')
    for key in ('entropy_temperature_search_min', 'entropy_temperature_cap',
                'entropy_search_tolerance', 'entropy_min_span'):
        if not math.isfinite(config[key]):
            raise ValueError(f'{key} must be finite')
    if config['entropy_search_tolerance'] <= 0:
        raise ValueError('entropy_search_tolerance must be positive')
    from .rules import final_entropy_settings
    final_entropy_settings(config, 10)
    for key in ('data_dir', 'output_dir'):
        value = Path(config[key]).expanduser()
        config[key] = str(value if value.is_absolute() else ROOT / value)
    return config


def setup(config):
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config['seed'])
    requested = config['device']
    if requested.startswith('cuda') and not torch.cuda.is_available():
        print('CUDA unavailable; using CPU.', flush=True)
        requested = 'cpu'
    return torch.device(requested)


def make_model(name, pretrained):
    constructor, weights = ARCHITECTURES[name]
    model = constructor(weights=weights if pretrained else None)
    model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, 10)
    return model


def parameter_count(model):
    # Count all parameters, including those frozen in the teacher.
    return sum(parameter.numel() for parameter in model.parameters())


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def save_checkpoint(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def load_checkpoint(path):
    # Checkpoints contain tensors and primitive metadata; no arbitrary objects.
    return torch.load(path, map_location='cpu', weights_only=True)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def split_indices(targets, fraction, seed):
    targets = np.asarray(targets)
    rng = np.random.default_rng(seed)
    train, validation = [], []
    for label in range(10):
        indices = rng.permutation(np.flatnonzero(targets == label))
        count = max(1, min(len(indices) - 1, round(len(indices) * fraction)))
        validation.extend(indices[:count].tolist())
        train.extend(indices[count:].tolist())
    return {'train': sorted(train), 'validation': sorted(validation)}


def validate_split(split, size):
    train, validation = split['train'], split['validation']
    if not train or not validation or len(train) + len(validation) != size:
        raise ValueError('Invalid saved split size')
    if set(train).intersection(validation) or set(train + validation) != set(range(size)):
        raise ValueError('Saved split has duplicate, missing, or overlapping indices')


def data_loaders(config, download, create_split):
    # Match the source entropy4 preprocessing, including CIFAR normalization.
    transform = transforms.Compose([
        transforms.Resize((config['image_size'], config['image_size'])),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    dataset = datasets.CIFAR10(config['data_dir'], train=True, download=download, transform=transform)
    output = Path(config['output_dir'])
    split_path = output / 'split.json'
    metadata = {'dataset': 'CIFAR10', 'size': len(dataset), 'seed': config['seed'],
                'validation_fraction': config['validation_fraction']}
    if split_path.exists():
        split = json.loads(split_path.read_text())
        if split['metadata'] != metadata:
            raise ValueError('Saved split differs from config; use another output_dir')
    elif create_split:
        split = split_indices(dataset.targets, config['validation_fraction'], config['seed'])
        split['metadata'] = metadata
        save_json(split_path, split)
    else:
        raise FileNotFoundError('Missing split.json; train the teacher first')
    validate_split(split, len(dataset))
    options = {'batch_size': config['batch_size'], 'num_workers': config['num_workers'],
               'pin_memory': config['device'].startswith('cuda') and torch.cuda.is_available()}
    train_loader = DataLoader(Subset(dataset, split['train']), shuffle=True,
                              generator=torch.Generator().manual_seed(config['seed']), **options)
    val_loader = DataLoader(Subset(dataset, split['validation']), shuffle=False, **options)
    # Construct the test loader here; it is evaluated only after model selection.
    test_data = datasets.CIFAR10(config['data_dir'], train=False, download=download, transform=transform)
    return train_loader, val_loader, DataLoader(test_data, shuffle=False, **options), file_hash(split_path)
