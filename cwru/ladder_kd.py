"""Slurm stages for offline-tuned KD on the existing ladder cases."""

import copy
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from subprocess import check_output

import numpy as np
import torch

import ladder as L
import sa_entropy as SA
from checkpoint_io import save_once


DATASETS = ('cwru', 'hust', 'paderborn')
K = 5
GRIDS = {
    'vanilla': [(t, b) for t in (1, 2, 4, 8) for b in (.25, .50, .75)],
    'logit_std': [(t, b) for t in (.5, 1, 2) for b in (.50, .90, .99, .995)],
}
POLICIES = ('w', 'wo')
METHODS = tuple(f'{method}_{policy}' for method in GRIDS for policy in POLICIES)
COMPARISONS = ('r2', 'entropy4', 'sa_w', 'sa_wo', 'jsa', 'jsat', 'ce')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def scenario_group(pair):
    # Keep both directions, severity/level variants, and shifts drawn from one sensing pool together.
    kind = shift_type(pair)
    if kind in ('noise_snr_db', 'adc_bits', 'resample_hz', 'sensor'):
        return 'sensing'
    if kind in ('origin', 'unseen'):
        return 'bearing'
    return kind


def shift_type(pair):
    return pair.rsplit('_', 1)[0]


def code_signature():
    files = ('ladder_kd.py', 'ladder_kd_report.py', 'significance_heatmap.py',
             'ladder.py', 'ladder_extra.py', 'sa_entropy.py', 'udtl.py',
             'pilot.py', 'checkpoint_io.py', 'ladder-config.toml', 'datasets/hust-ladder.toml',
             'datasets/paderborn-ladder.toml', 'datasets/hust.py', 'datasets/paderborn.py',
             '../kd_agentic_ai/rules.py')
    return {f: hashlib.sha256((L.HERE / f).read_bytes()).hexdigest() for f in files}


def prepare(directory, dataset, extra):
    if extra:
        cache = (extra.CACHE, extra.CACHE.with_suffix('.json'))
        if not any(path.exists() for path in cache):
            with SA.lock(extra.CACHE.with_suffix('.ladder-kd.lock')):
                if not any(path.exists() for path in cache):
                    extra.prepare()
        if not all(path.is_file() for path in cache):
            raise RuntimeError(f'Incomplete existing recording cache: {cache}')
        manifest_path = cache[1]
    else:
        manifest_path = L.DATA / 'manifest.csv'
    if K not in L.CFG['labels']['per_class'] or L.R3['student_steps'] != 200 or L.R3['unlabelled'] != 'node_pool':
        raise ValueError('This protocol requires K=5, 200 updates and the original node pool')
    cases = {source: {pair: scenario_group(pair) for pair, _, _ in L.pairs_for(source)}
             for source in L.SOURCES}
    folds = {}
    groups = sorted({group for pairs in cases.values() for group in pairs.values()})
    for group in groups:
        folds[group] = {
            'development': [[source, pair] for source, pairs in cases.items() for pair, g in pairs.items() if g != group],
            'evaluation': [[source, pair] for source, pairs in cases.items() for pair, g in pairs.items() if g == group],
        }
    manifest = dict(dataset=dataset, seeds=list(range(L.CFG['criteria']['seeds_campaign'])),
                    cases=cases, folds=folds, classes=L.CLASSES, k=K, updates=L.R3['student_steps'],
                    grids=GRIDS, variants=variant_names(), source_jsa=L.COMPARE,
                    target_jsa=L.R3['search_on_target_k'] == K and L.COMPARE,
                    code=code_signature(), torch=torch.__version__,
                    commit=check_output(['git', 'rev-parse', 'HEAD'], cwd=L.ROOT, text=True).strip(),
                    data_manifest=str(manifest_path), data_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                    validation='Unused development adaptation windows on recordings whose adaptation interval does not overlap any final target test interval.')
    save_once(directory / 'manifest.json', manifest)


def variant_names():
    origins = L.CFG['variants']['origins'] + (['distilledjsa'] if L.COMPARE else [])
    return [f'a{alpha}_{origin}_{precision}' for alpha in L.CFG['model']['alphas'] if alpha < 1
            for origin in origins for precision in L.CFG['variants']['precisions']]


def intervals(recs, parts, name):
    spans = {}
    for row, channel in recs:
        path = row['path']
        n = row['n_samples'] if 'n_samples' in row else len(L.signal(row, channel))
        block = parts(row).get(name)
        if isinstance(block, str):
            spans[path] = L.blocks(n)[block]
        elif block is not None:
            spans[path] = tuple(int(n * fraction) for fraction in block)
    return spans


def final_domains(seed, extra):
    """Use recording metadata and sample boundaries only, without building any test windows."""
    test_spans, adaptation_spans = defaultdict(list), {}
    for source, spec in L.SOURCES.items():
        source_recs = (L.recordings(spec) if extra is None
                       else [(row, None) for row in extra.select(spec, seed)])
        for pair, target, _ in L.pairs_for(source):
            recs, parts = L.target_partitions(source_recs, target, seed)
            adaptation_spans[source, pair] = intervals(recs, parts, 'adapt')
            for path, span in intervals(recs, parts, 'test').items():
                test_spans[path].append(span)
    return test_spans, adaptation_spans


def development_indices(paths, labels, spans, test_spans, seed):
    safe = {path for path, (lo, hi) in spans.items()
            if all(hi <= a or b <= lo for a, b in test_spans[path])}
    order = torch.randperm(len(labels), generator=torch.Generator().manual_seed(seed))
    eligible = order[torch.from_numpy(np.isin(paths[order.numpy()], sorted(safe)))]
    pool, validation = eligible[:L.CFG['rung1']['target_windows']], eligible[L.CFG['rung1']['target_windows']:]
    return pool, validation, safe


def jsa_choices(directory, source):
    if not L.COMPARE:
        return {}, 0.0
    path = directory / 'cache' / f'jsa_{source}.json'
    with SA.lock(path.with_suffix('.lock')):
        if not path.exists():
            started = time.perf_counter()
            choices = dict(L.search_task((source, a, path.parent))
                           for a in L.CFG['model']['alphas'] if a < 1)
            save_once(path, dict(choices=choices, seconds=time.perf_counter() - started))
        record = read(path)
    return record['choices'], record['seconds']


def source_models(directory, source, seed, manifest):
    prepared = L.source_data(source, seed)
    _, partitions, mu, sd, _ = prepared
    choices, search_seconds = jsa_choices(directory, source)
    identity = SA.digest((source, seed, manifest['code'], manifest['torch'], L.CLASSES,
                          partitions['train'], partitions['val'], mu, sd, choices))
    path = directory / 'cache' / f'source_{source}_s{seed}.pt'
    with SA.lock(path.with_suffix('.lock')):
        if path.exists():
            payload = SA.load(path)
            if payload['identity'] != identity:
                raise ValueError(f'Source checkpoint identity mismatch: {path}')
            nets = {}
            with SA.preserve_rng():
                for name, state in payload['nets'].items():
                    alpha = 1.0 if name == 'full' else float(name.split('_')[0][1:])
                    net = L.Net(alpha).eval()
                    net.load_state_dict(state)
                    nets[name] = net
        else:
            _, _, _, _, _, _, nets, _ = L.variants_for(source, seed, choices, prepared=prepared)
            save_once(path, dict(identity=identity, nets={n: m.state_dict() for n, m in nets.items()}), tensor=True)
    return prepared, nets, choices, identity, search_seconds


def teachers(directory, full, source_xy, pool, xl, yl, seed, source_identity):
    identity = SA.digest((source_identity, pool, xl, yl))
    path = directory / 'cache' / f'teachers_{identity}.pt'
    with SA.lock(path.with_suffix('.lock')):
        if path.exists():
            record = SA.load(path)
            if record['identity'] != identity:
                raise ValueError(f'Teacher checkpoint identity mismatch: {path}')
            models = {policy: copy.deepcopy(full) for policy in POLICIES}
            for policy, model in models.items():
                model.load_state_dict(record['models'][policy])
            return models, record['accuracy'], record['seconds'], identity, False
        started = time.perf_counter()
        target, accuracy, _ = L.adapt_teacher(full, pool, xl, yl, seed)
        target_elapsed = time.perf_counter() - started
        started = time.perf_counter()
        source = L.adapt_src(full, *source_xy, pool, xl, yl, seed)
        elapsed = dict(wo=target_elapsed, w=time.perf_counter() - started)
        models = dict(w=source, wo=target)
        save_once(path, dict(identity=identity, models={k: v.state_dict() for k, v in models.items()},
                             accuracy=accuracy, seconds=elapsed), tensor=True)
        return models, accuracy, elapsed, identity, True


def scores(model, x, y):
    with torch.no_grad():
        pred = torch.cat([model(batch).argmax(1) for batch in x.split(256)])
    return dict(f1=L.macro_f1(pred, y), accuracy=float((pred == y).float().mean()))


def training_trial(base, teacher, inputs, beta, temperature, seed, standardize=False):
    started = time.perf_counter()
    model = L.distill_src(base, teacher, *inputs, beta, temperature, seed, standardize=standardize)
    return model, time.perf_counter() - started


def tuning_trials(nets, teachers_by_policy, inputs, seed, xv, yv):
    pool = inputs[2]
    for base_name, base in nets.items():
        if base_name == 'full':
            continue
        for method, grid in GRIDS.items():
            for policy, teacher in teachers_by_policy.items():
                for t, beta in grid:
                    model, seconds = training_trial(base, teacher, inputs, beta, t, seed, method == 'logit_std')
                    for precision in L.CFG['variants']['precisions']:
                        folded = L.Folded(model, pool, precision == 'int8')
                        yield dict(method=f'{method}_{policy}', variant=f'{base_name}_{precision}',
                                   temperature=t, beta=beta, validation_f1=scores(folded, xv, yv)['f1'],
                                   train_seconds=seconds, optimizer_updates=L.R3['student_steps'])


def evaluation_models(base_name, base, teacher, teacher_accuracy, inputs, seed, choices, selected):
    _, _, pool, xl, yl = inputs
    alpha = float(base_name.split('_')[0][1:])
    for method, hp in selected.items():
        recipe, policy = method.rsplit('_', 1)
        fit = training_trial(base, teacher[policy], inputs, hp['beta'], hp['temperature'], seed, recipe == 'logit_std')
        yield method, *fit, L.R3['student_steps'], hp, policy, {}
    for policy in POLICIES:
        rule = L.sa_select(teacher[policy], base, pool, xl, yl)
        hp = {k: rule[k] for k in ('beta', 'temperature')}
        fit = training_trial(base, teacher[policy], inputs, hp['beta'], hp['temperature'], seed)
        yield f'sa_{policy}', *fit, L.R3['student_steps'], hp, policy, {}
    yield 'ce', *training_trial(base, None, inputs, 0, None, seed), L.R3['student_steps'], {}, None, {}
    recipes = {'entropy4': L.entropy4_select(teacher['wo'], alpha, pool, None, acc=teacher_accuracy)}
    if choices:
        recipes['jsa'] = dict(beta=choices['lambda'], temperature=choices['tau'])
    for method, hp in recipes.items():
        started = time.perf_counter()
        model = L.distill_on_target(base, teacher['wo'], pool, xl, yl, hp['beta'], hp['temperature'], seed)
        yield method, model, time.perf_counter() - started, L.R3_EPOCHS * ((len(pool) + 31) // 32), hp, 'wo', {}
    if choices and K == L.R3['search_on_target_k'] and base_name.endswith('_distilled'):
        started = time.perf_counter()
        model, log = L.kd_search_target(base, teacher['wo'], pool, xl, yl, seed)
        updates = L.R3_EPOCHS * ((len(pool) + 31) // 32) * log['trainings']
        hp = dict(beta=log['lambda'], temperature=log['tau'])
        yield 'jsat', model, time.perf_counter() - started, updates, hp, 'wo', log


def evaluate(nets, teacher, teacher_accuracy, inputs, seed, choices, source, selected, teacher_seconds,
             teacher_identity, teacher_trained, search_seconds, calibration, source_test, target_test):
    pool, xl, yl = inputs[2:]
    matches = SA.digest((inputs, calibration, source_test, target_test))
    for base_name, base in nets.items():
        if base_name == 'full':
            continue
        initial = {}
        jsa = choices.get(f"{source}|{float(base_name.split('_')[0][1:])}", {}).get('choice')
        for precision in L.CFG['variants']['precisions']:
            variant = f'{base_name}_{precision}'
            folded = L.Folded(base, calibration, precision == 'int8')
            initial[precision] = scores(folded, *source_test)
            started = time.perf_counter()
            rung2 = folded.recal_features(pool).retrain_head(xl, yl, seed)
            elapsed = time.perf_counter() - started
            yield result('r2', variant, rung2, source_test, target_test, initial[precision], elapsed,
                         L.CFG['cost']['rung2_steps'], matches=matches)
        for method, model, seconds, updates, hp, policy, extra in evaluation_models(
                base_name, base, teacher, teacher_accuracy, inputs, seed, jsa, selected):
            for precision in L.CFG['variants']['precisions']:
                folded = L.Folded(model, pool, precision == 'int8')
                yield result(method, f'{base_name}_{precision}', folded, source_test, target_test,
                             initial[precision], seconds, updates, matches=matches, beta=hp.get('beta'),
                             temperature=hp.get('temperature'), teacher_seconds=teacher_seconds.get(policy),
                             teacher_cache_id=teacher_identity if policy else None,
                             teacher_trained_in_evaluation=teacher_trained if policy else None,
                             selected_student_updates=updates // extra.get('trainings', 1),
                             jsa_source_search_seconds=search_seconds if method == 'jsa' else None,
                             jsa_trials=extra.get('trainings'))


def result(method, variant, model, source_test, target_test, initial, seconds, updates, **metadata):
    source, target = scores(model, *source_test), scores(model, *target_test)
    return dict(method=method, variant=variant, source_f1=source['f1'], source_accuracy=source['accuracy'],
                initial_source_f1=initial['f1'], forgetting=initial['f1'] - source['f1'],
                target_f1=target['f1'], target_accuracy=target['accuracy'],
                student_seconds=seconds, optimizer_updates=updates, **metadata)


def run_source(args):
    stage, directory, source, seed, manifest = args
    torch.set_num_threads(1)
    output = directory / stage / f'{source}_s{seed}.json'
    if output.exists():
        return
    (source_recs, partitions, mu, sd, fs), nets, choices, identity, jsa_seconds = source_models(
        directory, source, seed, manifest)
    xs = L.tens(partitions['train'][0], mu, sd)
    source_xy = xs, torch.from_numpy(partitions['train'][1])
    selection = read(directory / 'selection.json') if stage == 'evaluate' else None
    if selection is None:
        _, extra = setup_dataset()
        test_spans, adaptation_spans = final_domains(seed, extra)
    else:
        source_test = L.tens(partitions['test'][0], mu, sd), torch.from_numpy(partitions['test'][1])
        calibration = xs[torch.randperm(len(xs), generator=torch.Generator().manual_seed(seed))[:512]]
    rows, diagnostics = [], []
    for pair, spec, pert in L.pairs_for(source):
        started = time.perf_counter()
        fold = manifest['cases'][source][pair]
        case = dict(source=source, seed=seed, pair=pair, shift=shift_type(pair), fold=fold)
        if selection is None:
            recs, parts = L.target_partitions(source_recs, spec, seed)
            raw, labels, paths = L.build(recs, parts, lambda _: L.WIN, np.random.default_rng(1000 + seed),
                                         pert, fs, paths=True, adaptation_only=True)['adapt']
            ya = torch.from_numpy(labels)
            spans = adaptation_spans[source, pair]
            pool, val, safe = development_indices(paths, ya, spans, test_spans, seed)
            overlaps = {}
            for other_fold, split in manifest['folds'].items():
                if other_fold == fold:
                    continue
                heldout = defaultdict(list)
                for held_source, held_pair in split['evaluation']:
                    for path, span in adaptation_spans[held_source, held_pair].items():
                        heldout[path].append(span)
                overlaps[other_fold] = dict(
                    shared_recordings=len(safe & heldout.keys()),
                    shared_adaptation_intervals=sum(any(lo < b and a < hi for a, b in heldout[path])
                                                    for path, (lo, hi) in spans.items() if path in safe))
            detail = dict(case, pool_windows=len(pool), validation_windows=len(val),
                          safe_recordings=sorted(safe), excluded_recordings=sorted(spans.keys() - safe),
                          development_validation_id=SA.digest((raw[val.numpy()], labels[val.numpy()])),
                          overlap_with_heldout=overlaps)
            pool_counts = torch.bincount(ya[pool], minlength=len(L.CLASSES))
            val_counts = torch.bincount(ya[val], minlength=len(L.CLASSES))
            if len(pool) < L.CFG['rung1']['target_windows'] or int(pool_counts.min()) < K or int(val_counts.min()) == 0:
                diagnostics.append(dict(detail, status='insufficient test-disjoint development coverage',
                                        elapsed_seconds=time.perf_counter() - started))
                continue
            xa = L.tens(raw, mu, sd)
        else:
            data = L.target_data(source_recs, spec, pert, seed, fs)
            xa, ya = L.tens(data['adapt'][0], mu, sd), torch.from_numpy(data['adapt'][1])
            target_test = L.tens(data['test'][0], mu, sd), torch.from_numpy(data['test'][1])
            pool = torch.randperm(len(xa), generator=torch.Generator().manual_seed(seed))[:L.CFG['rung1']['target_windows']]
        xp, yp = xa[pool], ya[pool]
        lab = L.few_shot(yp, K, torch.Generator().manual_seed(seed + K))
        xl, yl = xp[lab], yp[lab]
        inputs = (*source_xy, xp, xl, yl)
        teacher, accuracy, seconds, teacher_id, trained = teachers(
            directory, nets['full'], source_xy, xp, xl, yl, seed, identity)
        if selection is None:
            trials = tuning_trials(nets, teacher, inputs, seed, xa[val], ya[val])
            diagnostics.append(dict(detail, status='ok', teacher_seconds=seconds, teacher_cache_id=teacher_id,
                                    teacher_trained=trained))
        else:
            trials = evaluate(nets, teacher, accuracy, inputs, seed, choices, source,
                              selection['folds'][fold]['selected'], seconds, teacher_id, trained,
                              jsa_seconds, calibration, source_test, target_test)
            diagnostics.append(dict(case, status='ok', pool_windows=len(pool), labels_per_class=torch.bincount(
                yl, minlength=len(L.CLASSES)).tolist(), k=K, test_windows=len(target_test[1])))
        rows.extend(dict(case, **trial) for trial in trials)
        diagnostics[-1]['elapsed_seconds'] = time.perf_counter() - started
    save_once(output, dict(rows=rows, diagnostics=diagnostics))
    print(stage, source, seed, len(rows), flush=True)


def load_stage(directory, name):
    rows, diagnostics = [], []
    for path in sorted((directory / name).glob('*.json')):
        payload = read(path)
        rows.extend(payload['rows'])
        diagnostics.extend(payload['diagnostics'])
    return rows, diagnostics


def select(directory, manifest):
    rows, diagnostics = load_stage(directory, 'tune')
    expected_cases = {(source, pair, seed) for source, pairs in manifest['cases'].items()
                      for pair in pairs for seed in manifest['seeds']}
    if Counter((r['source'], r['pair'], r['seed']) for r in diagnostics) != dict.fromkeys(expected_cases, 1):
        raise ValueError('Missing or duplicated tuning cases')
    expected_variants = set(manifest['variants'])
    successful = {(r['source'], r['pair'], r['seed']): r for r in diagnostics if r['status'] == 'ok'}
    if any(not np.isfinite(r['validation_f1']) for r in rows):
        raise ValueError('Non-finite tuning scores')
    folds = {}
    for fold, split in manifest['folds'].items():
        development = set(map(tuple, split['development']))
        available = {c for c in successful if c[:2] in development}
        no_shared_adapt = {c for c in available if successful[c]['overlap_with_heldout'][fold]['shared_adaptation_intervals'] == 0}
        eligible = no_shared_adapt or available
        candidates = defaultdict(list)
        for row in rows:
            case = row['source'], row['pair'], row['seed']
            if case in eligible:
                candidates[row['method'], row['temperature'], row['beta']].append(row)
        expected_cells = {(*c, v) for c in eligible for v in expected_variants}
        selected, grids = {}, {}
        for method in METHODS:
            scores = []
            for t, beta in GRIDS[method.rsplit('_', 1)[0]]:
                trials = candidates[method, t, beta]
                cells = Counter((r['source'], r['pair'], r['seed'], r['variant']) for r in trials)
                if not cells or cells != dict.fromkeys(expected_cells, 1):
                    raise ValueError(f'Incomplete matched tuning grid for {fold}/{method}/{t}/{beta}')
                fits = [r for r in trials if r['variant'].endswith('_fp32')]
                scores.append(dict(temperature=t, beta=beta, validation_f1=float(np.mean([r['validation_f1'] for r in trials])),
                                   validation_cases=len(trials), student_fits=len(fits),
                                   optimizer_updates=sum(r['optimizer_updates'] for r in fits),
                                   student_seconds=sum(r['train_seconds'] for r in fits)))
            grids[method] = scores
            selected[method] = min(scores, key=lambda x: (-x['validation_f1'], x['temperature'], x['beta']))
        folds[fold] = dict(split, selected=selected, grids=grids,
                           eligible_development_cases=sorted(eligible),
                           excluded_development_cases=sorted(c for c in expected_cases - eligible if c[:2] in development),
                           development_disjoint_from_heldout_adaptation=bool(no_shared_adapt))
    provenance = dict(dataset=manifest['dataset'], k=K, code=manifest['code'], data_manifest_sha256=manifest['data_manifest_sha256'],
                      metric='arithmetic mean of validation macro-F1 over source/pair/seed/variant',
                      tie_break='lower temperature, then lower beta', folds=folds)
    save_once(directory / 'selection.json', provenance)


def setup_dataset():
    name = os.environ.get('PILOT_DATASET', 'cwru')
    if name not in DATASETS:
        raise ValueError(f'Unknown dataset {name}')
    if name == 'cwru':
        return name, None
    import ladder_extra

    return name, ladder_extra


def main(stage):
    SA.require_slurm()
    root = Path(os.environ['KD_OFFLINE_RUN']).resolve()
    if stage == 'report':
        from ladder_kd_report import report

        report(root)
        return
    name, extra = setup_dataset()
    directory = root / name
    if stage == 'prepare':
        prepare(directory, name, extra)
        return
    manifest = read(directory / 'manifest.json')
    if manifest['code'] != code_signature() or manifest['torch'] != torch.__version__:
        raise ValueError('Code or PyTorch changed since campaign preparation')
    if manifest['data_manifest_sha256'] != hashlib.sha256(Path(manifest['data_manifest']).read_bytes()).hexdigest():
        raise ValueError('Recording manifest changed since campaign preparation')
    if stage == 'select':
        select(directory, manifest)
    elif stage in ('tune', 'evaluate'):
        seed = manifest['seeds'][int(os.environ['SLURM_ARRAY_TASK_ID'])]
        if stage == 'evaluate':
            frozen = read(directory / 'selection.json')
            if (frozen['dataset'], frozen['code'], frozen['data_manifest_sha256']) != (
                    name, manifest['code'], manifest['data_manifest_sha256']):
                raise ValueError('Frozen selection provenance mismatch')
        tasks = [(stage, directory, source, seed, manifest) for source in manifest['cases']]
        # Linux Slurm workers inherit ladder_extra's dataset configuration. Use the same
        # import path on spawn-based Python versions by configuring each worker explicitly.
        with ProcessPoolExecutor(min(len(tasks), int(os.environ.get('SLURM_CPUS_PER_TASK', 1))),
                                 initializer=setup_dataset) as executor:
            list(executor.map(run_source, tasks))
    else:
        raise ValueError(f'Unknown stage {stage}')


if __name__ == '__main__':
    main(sys.argv[1])
