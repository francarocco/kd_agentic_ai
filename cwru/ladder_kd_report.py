"""Summarize saved ladder KD results without evaluating models."""

import csv
import json
from collections import defaultdict
from html import escape
from itertools import combinations
from statistics import mean

import numpy as np

from ladder import holm
from ladder_kd import COMPARISONS, DATASETS, METHODS, load_stage, read
from significance_heatmap import ALPHA, paired_effect


METRICS = ('target_f1', 'target_accuracy', 'source_f1', 'source_accuracy', 'forgetting',
           'student_seconds', 'optimizer_updates', 'teacher_seconds')
CASE = ('source', 'pair', 'seed', 'variant')
COMPARISON_LABELS = {
    'r2': 'Rung 2', 'entropy4': 'Entropy4', 'sa_w': 'SA-Entropy4 w', 'sa_wo': 'SA-Entropy4 wo',
    'jsa': 'JSA source', 'jsat': 'JSA target', 'ce': 'Matched CE', 'vanilla_w': 'Vanilla KD w',
    'vanilla_wo': 'Vanilla KD wo', 'logit_std_w': 'Logit Std KD w', 'logit_std_wo': 'Logit Std KD wo',
}


def write_csv(path, rows, fields=()):
    fields = list(dict.fromkeys((*fields, *(k for row in rows for k in row))))
    with path.open('x', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def coverage(manifest, rows):
    expected = {(source, pair, seed, variant, method)
                for source, pairs in manifest['cases'].items() for pair in pairs for seed in manifest['seeds']
                for variant in manifest['variants'] for method in (*COMPARISONS, *METHODS)
                if (method != 'jsa' or manifest['source_jsa'])
                and (method != 'jsat' or (manifest['target_jsa'] and '_distilled_' in variant))}
    observed = [tuple(row[k] for k in (*CASE, 'method')) for row in rows]
    if len(set(observed)) != len(observed):
        raise ValueError(f"Duplicate matched results for {manifest['dataset']}")
    return [dict(zip((*CASE, 'method'), case), status=status)
            for status, cases in (('present', expected & set(observed)), ('missing', expected - set(observed)),
                                  ('unexpected', set(observed) - expected)) for case in sorted(cases)]


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        for shift in ('all', row['shift']):
            groups[row['dataset'], shift, row['method']].append(row)
    return [dict(dataset=dataset, shift=shift, method=method, n=len(group),
                 **{k: mean(values) if (values := [r[k] for r in group if r.get(k) is not None]) else None
                    for k in METRICS})
            for (dataset, shift, method), group in sorted(groups.items())]


def paired_results(dataset, rows):
    matched, rejected = defaultdict(dict), []
    for row in rows:
        matched[tuple(row[k] for k in CASE)][row['method']] = row
    differences = []
    for case, methods in sorted(matched.items()):
        for a, b in combinations(sorted(methods), 2):
            left, right = methods[a], methods[b]
            keys = dict(dataset=dataset, shift=left['shift'], method_a=a, method_b=b, **dict(zip(CASE, case)))
            if left['matches'] != right['matches']:
                rejected.append(keys)
                continue
            differences.append(dict(keys, **{k: right[k] - left[k] for k in METRICS
                                              if left.get(k) is not None and right.get(k) is not None}))
    return differences, rejected


def pair_statistics(differences):
    groups = defaultdict(list)
    for row in differences:
        for shift in ('all', row['shift']):
            groups[shift, row['method_a'], row['method_b']].append(row)
    panels = defaultdict(list)
    for (shift, a, b), rows in sorted(groups.items()):
        per_seed = defaultdict(list)
        for row in rows:
            per_seed[row['seed']].append(row['target_f1'])
        d = np.array([mean(matches) for matches in per_seed.values()])
        effect, p = paired_effect(d)
        panels[shift].append(dict(shift=shift, method_a=a, method_b=b, n=len(rows), n_seeds=len(d),
                                  mean_target_f1_difference=float(d.mean()), effect_size_dz=effect, p_value=p))
    for rows in panels.values():
        adjusted = holm({i: r['p_value'] for i, r in enumerate(rows) if r['p_value'] is not None})
        for i, row in enumerate(rows):
            row['p_value_holm'] = adjusted.get(i)
    return panels


def heatmap(path, dataset, shift, rows):
    methods = sorted({r[key] for r in rows for key in ('method_a', 'method_b')})
    cell, x0, y0 = 59, 206, 160
    width, height = x0 + cell * len(methods) + 32, y0 + cell * len(methods) + 82
    lookup = {(r['method_a'], r['method_b']): r for r in rows}
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           f'<rect width="{width}" height="{height}" fill="white"/><g font-family="sans-serif" fill="#182733">',
           f'<text x="20" y="27" font-size="19">{escape(dataset.upper())} · {escape(shift)} · target macro-F1</text>']
    for index, method in enumerate(methods):
        label = escape(COMPARISON_LABELS[method])
        x, y = x0 + index * cell + cell / 2, y0 + index * cell + cell / 2
        svg.append(f'<text x="{x}" y="{y0 - 9}" font-size="13" transform="rotate(-55 {x} {y0 - 9})">{label}</text>')
        svg.append(f'<text x="{x0 - 10}" y="{y}" dominant-baseline="middle" text-anchor="end" font-size="14">{label}</text>')
    for i, a in enumerate(methods):
        for j, b in enumerate(methods):
            row = lookup.get(tuple(sorted((a, b))), {})
            effect, p = row.get('effect_size_dz'), row.get('p_value_holm')
            x, y = x0 + j * cell, y0 + i * cell
            label, fill = ('', '#eef1f3') if a == b else ('–', '#f4f4f4')
            if a != b and effect is not None:
                effect = float(effect) * (1 if a > b else -1)
                neutral, endpoint = (250, 250, 250), ((128, 183, 226) if effect >= 0 else (246, 165, 133))
                strength = min(abs(effect) / 2, 1)
                fill = 'rgb({},{},{})'.format(*(round(n + (e - n) * strength) for n, e in zip(neutral, endpoint)))
                label = f'{effect:+.2f}' + ('*' if p is not None and p < ALPHA else '')
            svg.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="{fill}" stroke="white"/>')
            svg.append(f'<text x="{x + cell / 2}" y="{y + cell / 2}" text-anchor="middle" dominant-baseline="middle" font-size="12">{label}</text>')
    svg.extend((f'<text x="20" y="{height - 44}" font-size="12">Paired d_z. Blue favors the row. Color saturates at ±2.</text>',
                f'<text x="20" y="{height - 24}" font-size="12">* Holm-adjusted Wilcoxon p &lt; .05. Dash indicates unavailable effect.</text>',
                '</g></svg>'))
    with path.open('x', encoding='utf-8') as file:
        file.write('\n'.join(svg))


def tuning_cost(rows, diagnostics):
    fits = [r for r in rows if r['variant'].endswith('_fp32')]
    return dict(student_fits=len(fits), optimizer_updates=sum(r['optimizer_updates'] for r in fits),
                student_seconds=sum(r['train_seconds'] for r in fits),
                teacher_seconds=sum(sum(r['teacher_seconds'].values()) for r in diagnostics if r.get('teacher_trained')),
                case_seconds=sum(r.get('elapsed_seconds', 0) for r in diagnostics))


def markdown(out, info, groups, significance):
    lines = ['# Offline KD ladder', '',
             'K = 5 labels per class. Matched KD students and the CE control use 200 optimizer updates. '
             'Source forgetting is initial minus adapted source macro-F1. All metrics are proportions.', '',
             'Paired comparisons use identical case keys and data fingerprints. The heatmaps apply Holm correction '
             'within each panel after averaging matched differences per seed. Non-significant differences do not establish equivalence.', '']
    for dataset, entry in info.items():
        lines += [f'## {dataset.upper()}', '', f"Coverage status is **{entry['status']}**.", '']
        if entry['status'] == 'missing manifest':
            continue
        cost = entry['tuning_cost']
        lines += [f"Coverage includes {entry['present']} of {entry['present'] + entry['missing']} expected results, "
                  f"with {entry['unexpected']} unexpected results and {entry['mismatched_pairs']} mismatched comparisons.", '',
                  f"Offline tuning used {cost['student_fits']} student fits, {cost['optimizer_updates']} updates, "
                  f"{cost['student_seconds']:.1f} cumulative student-train seconds and "
                  f"{cost['teacher_seconds']:.1f} cumulative teacher-adaptation seconds. "
                  f"{entry['excluded_tuning_cases']} development cases lacked sufficient test-disjoint coverage.", '']
        if entry['selection']:
            lines += ['| Held-out group | Baseline | T | Beta | Mean validation macro-F1 | Development cases |',
                      '|---|---|---:|---:|---:|---:|']
            for fold, data in entry['selection']['folds'].items():
                n = len(data['eligible_development_cases'])
                for method, hp in data['selected'].items():
                    lines.append(f"| {fold} | {COMPARISON_LABELS[method]} | {hp['temperature']:g} | {hp['beta']:g} | "
                                 f"{hp['validation_f1']:.4f} | {n} |")
            lines += ['']
            overlaps = [fold for fold, v in entry['selection']['folds'].items() if not v['development_disjoint_from_heldout_adaptation']]
            if overlaps:
                lines += ['Development and held-out adaptation intervals overlap in these groups due to shared recordings. '
                          f"Development adaptation and validation still exclude all final test intervals. {', '.join(overlaps)}.", '']
        lines += ['| Shift | Method | n | Target F1 | Target acc. | Source F1 | Forgetting | Student s | Updates | Teacher s |',
                  '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for row in groups:
            if row['dataset'] == dataset:
                values = [row[k] for k in ('target_f1', 'target_accuracy', 'source_f1', 'forgetting', 'student_seconds',
                                           'optimizer_updates', 'teacher_seconds')]
                display = ' | '.join(f'{v:.4f}' if v is not None else '–' for v in values)
                lines.append(f"| {row['shift']} | {COMPARISON_LABELS[row['method']]} | {row['n']} | {display} |")
        lines += ['']
        paired = [r for r in significance if r['dataset'] == dataset and r['shift'] == 'all'
                  and ((r['method_a'] in METHODS) != (r['method_b'] in METHODS))]
        if paired:
            lines += ['| Offline KD | Comparator | Matched cases | Seeds | Target F1 difference |',
                      '|---|---|---:|---:|---:|']
            for row in paired:
                a, b = row['method_a'], row['method_b']
                delta = row['mean_target_f1_difference']
                if a in METHODS:
                    a, b, delta = b, a, -delta
                lines.append(f"| {COMPARISON_LABELS[b]} | {COMPARISON_LABELS[a]} | {row['n']} | "
                             f"{row['n_seeds']} | {delta:+.4f} |")
            lines += ['']
        if entry['heatmaps']:
            lines += ['Heatmaps ' + ', '.join(f'[{shift}]({file})' for shift, file in entry['heatmaps'].items()), '']
    lines += ['[Detailed metrics](metrics.csv) · [Paired differences](paired.csv) · [Significance](significance.csv) · '
              '[Coverage](coverage.csv) · [Tuning trials](tuning.csv) · [JSON summary](report.json)', '']
    with (out / 'report.md').open('x', encoding='utf-8') as file:
        file.write('\n'.join(lines))


def report(root):
    out = root / 'report'
    out.mkdir()
    metrics, comparisons, checks, significance, tuning = [], [], [], [], []
    info = {}
    for dataset in DATASETS:
        directory = root / dataset
        if not (directory / 'manifest.json').exists():
            info[dataset] = {'status': 'missing manifest'}
            continue
        manifest = read(directory / 'manifest.json')
        selected = read(directory / 'selection.json') if (directory / 'selection.json').exists() else None
        eval_rows, eval_diag = load_stage(directory, 'evaluate')
        tune_rows, tune_diag = load_stage(directory, 'tune')
        diagnostics = coverage(manifest, eval_rows)
        counts = {state: sum(row['status'] == state for row in diagnostics) for state in ('present', 'missing', 'unexpected')}
        differences, rejected = paired_results(dataset, eval_rows)
        panels = pair_statistics(differences)
        plots = {}
        for shift, rows in panels.items():
            name = f'significance_{dataset}_{shift}.svg'
            heatmap(out / name, dataset, shift, rows)
            plots[shift] = name
            significance.extend(dict(dataset=dataset, **row) for row in rows)
        info[dataset] = dict(status='incomplete' if (not selected or counts['missing'] or counts['unexpected'] or rejected) else 'complete',
                             **counts, mismatched_pairs=len(rejected), rejected_pairs=rejected, selection=selected,
                             tuning_cost=tuning_cost(tune_rows, tune_diag), manifest=manifest,
                             excluded_tuning_cases=sum(r['status'] != 'ok' for r in tune_diag), heatmaps=plots,
                             tuning_diagnostics=tune_diag, evaluation_diagnostics=eval_diag)
        metrics.extend(dict(dataset=dataset, **r) for r in eval_rows)
        tuning.extend(dict(dataset=dataset, **r) for r in tune_rows)
        checks.extend(dict(dataset=dataset, **r) for r in diagnostics)
        comparisons.extend(differences)
    groups = aggregate(metrics)
    write_csv(out / 'metrics.csv', metrics, ('dataset', *CASE, 'method', *METRICS))
    write_csv(out / 'paired.csv', comparisons, ('dataset', *CASE, 'method_a', 'method_b', *METRICS))
    write_csv(out / 'coverage.csv', checks, ('dataset', *CASE, 'method', 'status'))
    write_csv(out / 'tuning.csv', tuning, ('dataset', *CASE, 'method', 'temperature', 'beta', 'validation_f1'))
    write_csv(out / 'significance.csv', significance, ('dataset', 'shift', 'method_a', 'method_b', 'n', 'n_seeds'))
    with (out / 'report.json').open('x', encoding='utf-8') as file:
        json.dump(dict(datasets=info, metric_summary=groups, significance=significance), file, indent=2, allow_nan=False)
    markdown(out, info, groups, significance)
