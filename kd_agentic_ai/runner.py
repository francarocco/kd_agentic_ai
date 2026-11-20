"""Independent teacher and student workflows with validation model selection."""
import argparse
import math
from pathlib import Path

import torch

from .common import (ROOT, data_loaders, file_hash, load_checkpoint, make_model,
                     parameter_count, read_config, save_checkpoint, save_json, setup)
from .rules import (clip, final_entropy_settings, final_entropy_target_and_temperature,
                    get_beta_from_reliability, get_reliability_from_accuracy)
from .training import distill_one_epoch, evaluate, train_one_epoch


@torch.no_grad()
def select_kd(teacher, student, validation, device, config):
    teacher.eval()
    all_logits, all_labels = [], []
    for images, labels in validation:
        logits = teacher(images.to(device)).detach().cpu()
        all_logits.append(logits)
        all_labels.append(labels.cpu())
    if not all_logits:
        raise ValueError('Validation loader is empty')
    logits, labels = torch.cat(all_logits), torch.cat(all_labels)
    accuracy = (logits.argmax(1) == labels).sum().item() / len(labels)
    reliability = get_reliability_from_accuracy(accuracy, 10)
    beta = get_beta_from_reliability(reliability, config['entropy4_reliability_saturation'])
    teacher_params, student_params = parameter_count(teacher), parameter_count(student)
    if student_params >= teacher_params:
        raise ValueError('Student must have fewer parameters than teacher')
    ratio = student_params / teacher_params
    q = clip(reliability * math.sqrt(ratio), 0.0, 1.0)
    # As in entropy4 stage two, use ALL validation logits for entropy selection.
    selection = final_entropy_target_and_temperature(logits, q, 10, final_entropy_settings(config, 10))
    return dict(selection, teacher_validation_accuracy=accuracy, reliability=reliability,
                reliability_saturation=config['entropy4_reliability_saturation'],
                beta=beta, ce_weight=1.0-beta, capacity_ratio=ratio,
                teacher_parameters=teacher_params, student_parameters=student_params,
                entropy_samples_used=len(labels), schedule='fixed_from_epoch_1')


def check_teacher(checkpoint, config, split_hash):
    if checkpoint.get('stage') != 'teacher':
        raise ValueError('Expected a teacher checkpoint produced by train_teacher.py')
    if checkpoint['split_sha256'] != split_hash:
        raise ValueError('Teacher checkpoint and saved split do not match')
    for key in ('dataset', 'teacher_model', 'image_size', 'seed', 'validation_fraction'):
        if checkpoint['config'][key] != config[key]:
            raise ValueError(f'Teacher checkpoint differs from config: {key}')
    if checkpoint.get('preprocessing') != 'resize_cifar10_normalization_v1':
        raise ValueError('Teacher preprocessing is incompatible')


def run(stage, config, download=False, teacher_checkpoint=None):
    device = setup(config)
    output = Path(config['output_dir'])
    checkpoint_path = output / f'{stage}_best.pt'
    history_path = output / f'{stage}_history.json'
    results_path = output / f'{stage}_results.json'
    # Refuse accidental replacement of an earlier experiment (including partial runs).
    for path in (checkpoint_path, history_path, results_path):
        if path.exists():
            raise FileExistsError(f'{path} already exists; choose a new output_dir')
    teacher_path = Path(teacher_checkpoint) if teacher_checkpoint else output / 'teacher_best.pt'
    if stage == 'student' and not teacher_path.is_file():
        raise FileNotFoundError(f'Train the teacher first; missing {teacher_path}')
    train, validation, test, split_hash = data_loaders(config, download, create_split=stage == 'teacher')
    kd, teacher = None, None
    provenance = {}
    if stage == 'teacher':
        name = config['teacher_model']
        model = make_model(name, config['pretrained']).to(device)
    else:
        saved_teacher = load_checkpoint(teacher_path)
        check_teacher(saved_teacher, config, split_hash)
        teacher = make_model(config['teacher_model'], pretrained=False)
        teacher.load_state_dict(saved_teacher['model_state_dict'])
        teacher.to(device).eval().requires_grad_(False)
        name = config['student_model']
        model = make_model(name, config['final_student_pretrained']).to(device)
        kd = select_kd(teacher, model, validation, device, config)
        provenance = {'teacher_checkpoint': str(teacher_path.resolve()),
                      'teacher_checkpoint_sha256': file_hash(teacher_path)}
        print(f"KD settings: beta={kd['beta']:.6f}, T={kd['temperature']:.6f}, "
              f"reliability={kd['reliability']:.6f}, capacity ratio={kd['capacity_ratio']:.6f}", flush=True)
        save_json(output / 'kd_selection.json', kd)
    optimizer = torch.optim.Adam(model.parameters(), lr=config[f'{stage}_lr'],
                                 weight_decay=config['weight_decay'])
    history, best_accuracy, best_loss, best_epoch = [], -1.0, math.inf, 0
    for epoch in range(1, config[f'{stage}_epochs'] + 1):
        if stage == 'teacher':
            training = train_one_epoch(model, train, optimizer, device)
        else:
            training = distill_one_epoch(model, teacher, train, optimizer, device,
                                        alpha=kd['ce_weight'], temperature=kd['temperature'])
        val = evaluate(model, validation, device)
        if not all(math.isfinite(v) for v in (*training.values(), *val.values())):
            raise ValueError('Training produced non-finite metrics')
        history.append({'epoch': epoch, 'train': training, 'validation': val})
        better = val['accuracy'] > best_accuracy or (
            math.isclose(val['accuracy'], best_accuracy, rel_tol=0, abs_tol=1e-12)
            and val['loss'] < best_loss)
        if better:
            best_accuracy, best_loss, best_epoch = val['accuracy'], val['loss'], epoch
            save_checkpoint(checkpoint_path, {
                'format_version': 1, 'stage': stage, 'architecture': name,
                'model_state_dict': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                'epoch': epoch, 'validation': val, 'config': config,
                'split_sha256': split_hash, 'preprocessing': 'resize_cifar10_normalization_v1',
                'kd_selection': kd, **provenance,
            })
        save_json(history_path, history)
        print(f"{stage} epoch {epoch}/{config[f'{stage}_epochs']} "
              f"train_loss={training['loss']:.4f} val_loss={val['loss']:.4f} "
              f"val_accuracy={val['accuracy']:.4f}", flush=True)
    model.load_state_dict(load_checkpoint(checkpoint_path)['model_state_dict'])
    test_metrics = evaluate(model, test, device)
    result = {'stage': stage, 'architecture': name, 'best_epoch': best_epoch,
              'best_validation_accuracy': best_accuracy, 'best_validation_loss': best_loss,
              'test': test_metrics, 'parameters': parameter_count(model),
              'checkpoint': str(checkpoint_path), 'config': config, 'split_sha256': split_hash,
              'kd_selection': kd, **provenance}
    save_json(results_path, result)
    print(f"Saved {checkpoint_path}; final test accuracy={test_metrics['accuracy']:.4f}", flush=True)
    return result


def main(stage):
    parser = argparse.ArgumentParser(description=f'Train CIFAR-10 {stage}')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/cifar10.yaml')
    parser.add_argument('--download', action='store_true', help='Download CIFAR-10 if missing')
    parser.add_argument('--device', help='Override device, e.g. cpu or cuda:0')
    if stage == 'student':
        parser.add_argument('--teacher-checkpoint', type=Path, help='Defaults to output_dir/teacher_best.pt')
    args = parser.parse_args()
    config = read_config(args.config)
    if args.device:
        config['device'] = args.device
    run(stage, config, args.download, getattr(args, 'teacher_checkpoint', None))
