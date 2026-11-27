"""Offline checks: rules, split integrity, frozen teacher, and both workflows."""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, TensorDataset

from kd_agentic_ai.common import (load_checkpoint, read_config, save_json, split_indices,
                                  validate_split, ROOT)
from kd_agentic_ai.rules import (final_entropy_settings, final_entropy_target_and_temperature,
                                get_beta_from_reliability, get_reliability_from_accuracy)
from kd_agentic_ai.runner import run
from kd_agentic_ai.training import distill_one_epoch


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_reliability_and_saturation(self):
        self.assertEqual(get_reliability_from_accuracy(0.1, 10), 0)
        self.assertAlmostEqual(get_reliability_from_accuracy(0.775, 10), .75)
        self.assertEqual(get_beta_from_reliability(.75), .5)
        self.assertEqual(get_beta_from_reliability(1), .5)
        self.assertAlmostEqual(get_beta_from_reliability(.25), 1/6)

    def test_entropy_matching_and_boundaries(self):
        logits = torch.tensor([[9., 2., -1., 0., 1., -2., 1., 0., 2., -3.]])
        settings = final_entropy_settings({}, 10)
        for q in (0., .2, .6, 1.):
            result = final_entropy_target_and_temperature(logits, q, 10, settings)
            self.assertLessEqual(abs(result['actual_entropy']-result['target_entropy']), .001)
            self.assertGreaterEqual(result['temperature'], 1)
            self.assertLessEqual(result['temperature'], 10)
        settings['entropy_min_span'] = 2  # Exercise the exact low-sensitivity fallback.
        result = final_entropy_target_and_temperature(logits, .4, 10, settings)
        self.assertTrue(result['low_sensitivity'])
        self.assertAlmostEqual(result['temperature'], 4.6)

    def test_stratified_split_is_shared_and_disjoint(self):
        targets = [label for label in range(10) for _ in range(20)]
        split = split_indices(targets, .1, 42)
        validate_split(split, 200)
        self.assertEqual(split, split_indices(targets, .1, 42))
        self.assertEqual(len(split['validation']), 20)
        bad = copy.deepcopy(split)
        bad['validation'][0] = bad['train'][0]
        with self.assertRaises(ValueError):
            validate_split(bad, 200)

    def test_data_loaders_persist_and_reuse_split(self):
        from kd_agentic_ai.common import data_loaders

        class FakeCIFAR:
            def __init__(self, root, train, download, transform):
                self.targets = [label for label in range(10) for _ in range(10)]
            def __len__(self):
                return len(self.targets)
            def __getitem__(self, index):
                return torch.zeros(3, 8, 8), self.targets[index]

        with tempfile.TemporaryDirectory() as directory:
            config = read_config(ROOT / 'configs/cifar10.yaml')
            config.update(output_dir=directory, num_workers=0, device='cpu')
            with patch('kd_agentic_ai.common.datasets.CIFAR10', FakeCIFAR):
                train, val, _, digest = data_loaders(config, False, True)
                train2, val2, _, digest2 = data_loaders(config, False, False)
                self.assertEqual(digest, digest2)
                self.assertEqual(train.dataset.indices, train2.dataset.indices)
                self.assertEqual(val.dataset.indices, val2.dataset.indices)
                self.assertFalse(set(train.dataset.indices) & set(val.dataset.indices))
                config['seed'] += 1
                with self.assertRaisesRegex(ValueError, 'split'):
                    data_loaders(config, False, False)

    @unittest.skipIf(os.environ.get('KD_NONTRAINING_TESTS') == '1', 'Training disabled for static validation')
    def test_distillation_updates_student_only(self):
        teacher = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.BatchNorm1d(8), torch.nn.Linear(8, 10))
        student = torch.nn.Linear(4, 10)
        teacher.requires_grad_(False)
        before = copy.deepcopy(teacher.state_dict())
        student_before = student.weight.detach().clone()
        loader = DataLoader(TensorDataset(torch.randn(8, 4), torch.arange(8)), batch_size=4)
        distill_one_epoch(student, teacher, loader, torch.optim.Adam(student.parameters()),
                          torch.device('cpu'), .5, 2.)
        self.assertFalse(torch.equal(student_before, student.weight))
        for key, value in teacher.state_dict().items():
            self.assertTrue(torch.equal(before[key], value), key)

    @unittest.skipIf(os.environ.get('KD_NONTRAINING_TESTS') == '1', 'Training disabled for static validation')
    def test_two_stage_workflow_and_mismatched_teacher(self):
        with tempfile.TemporaryDirectory() as directory:
            config = read_config(ROOT / 'configs/cifar10.yaml')
            config.update(output_dir=directory, device='cpu', teacher_epochs=2, student_epochs=2)
            loader = DataLoader(TensorDataset(torch.randn(20, 4), torch.arange(20) % 10), batch_size=10)

            def loaders(cfg, download, create_split):
                self.assertEqual(create_split, not (Path(directory) / 'teacher_best.pt').exists())
                save_json(Path(directory) / 'split.json', {'test_fixture': True})
                return loader, loader, loader, 'split_hash'

            def model(name, pretrained):
                if name == 'efficientnet_b3':
                    return torch.nn.Sequential(torch.nn.Linear(4, 16), torch.nn.ReLU(), torch.nn.Linear(16, 10))
                return torch.nn.Linear(4, 10)

            with patch('kd_agentic_ai.runner.data_loaders', side_effect=loaders), patch('kd_agentic_ai.runner.make_model', side_effect=model):
                teacher = run('teacher', config)
                student = run('student', config)
                self.assertTrue(Path(teacher['checkpoint']).is_file())
                self.assertEqual(student['split_sha256'], teacher['split_sha256'])
                saved = load_checkpoint(student['checkpoint'])
                self.assertEqual(saved['kd_selection']['schedule'], 'fixed_from_epoch_1')
                self.assertEqual(len(json.loads((Path(directory) / 'student_history.json').read_text())), 2)
                with self.assertRaises(FileExistsError):
                    run('student', config)
            from kd_agentic_ai.runner import check_teacher
            with self.assertRaisesRegex(ValueError, 'split'):
                check_teacher(load_checkpoint(teacher['checkpoint']), config, 'wrong_split')


if __name__ == '__main__':
    unittest.main()
