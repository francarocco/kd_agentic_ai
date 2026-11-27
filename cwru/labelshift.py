"""Fresh-checkout industrial campaign. Teacher with/without source; students always source-based."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
if os.environ.get('PILOT_DATASET','cwru') in ('hust','paderborn'):
    import extra
import pilot as P
import sa_entropy as S
from checkpoint_io import save_once

NAME=os.environ.get('PILOT_DATASET','cwru')
PROCESSES={'costante':[0,0,0,0],'graduale':[0,.25,.5,.75,1],'periodico':[0,1,0,1,0,1]}


def mode_pairs(source):
    spec=P.SOURCES[source]
    if NAME=='cwru':return [(f"load_{spec['load']}to{b}",dict(spec,load=b),None) for b in (1,2,3) if b!=spec['load']]
    if NAME=='hust':return [(f"load_{spec['load_w']}to{b}",dict(spec,load_w=b),None) for b in (0,200,400) if b!=spec['load_w']]
    return P.pairs_for(source)


def draw(labels,q,g):
    indices=[torch.where(labels==c)[0] for c in range(len(q))]
    return torch.cat([a[torch.randperm(len(a),generator=g)[:int(round(float(w)*P.CFG['campaign']['target_windows']))]] for a,w in zip(indices,q)])


def campaign():
    import scipy
    files=[P.HERE/name for name in ('pilot.py','extra.py','udtl.py','sa_entropy.py','labelshift.py','checkpoint_io.py')]
    files+=[P.ROOT/'kd_agentic_ai/rules.py',P.CFG_PATH]
    files+=sorted((P.HERE/'datasets').glob('*.py'))+sorted((P.HERE/'datasets').glob('*.toml'))
    env=dict(dataset=NAME,torch=str(torch.__version__),numpy=np.__version__,scipy=scipy.__version__,source_data_root=str(P.DATA),extra_data_root=os.environ.get('EXTRA_ROOT'))
    marker=P.DATA/'manifest.csv' if NAME=='cwru' else extra.CACHE.with_suffix('.json')
    env['data_manifest_sha256']=hashlib.sha256(marker.read_bytes()).hexdigest() if marker.exists() else None
    if NAME!='cwru' and extra.CACHE.exists():
        stat=extra.CACHE.stat();env['prepared_cache_signature']=[stat.st_size,stat.st_mtime_ns]
    science=hashlib.sha256(b''.join(f.read_bytes() for f in files)+json.dumps(dict(config=P.CFG,environment=env),sort_keys=True).encode()).hexdigest()
    root=Path(os.environ.get('SA_OUTPUT_ROOT',P.ROOT/'runs'))/NAME/('sa-'+science[:12])
    return root,science,env


def case_name(ctx):return f"{ctx['source']}_s{ctx['seed']}_{ctx['pair']}_{ctx['frac']}_{ctx['process']}_p{ctx['phase']}"


def task(args):
    S.require_slurm();source,seed,options=args;torch.set_num_threads(1);root=Path(options['root']);science=options['science'];records=[]
    bundle=S.source_bundle(source,seed,root,science);S.restore_rng(bundle['rng'])
    student=P.Net(.5);student.load_state_dict(bundle['student']);student.eval();tests={};initial_source=None
    a,b=[int(x) for x in np.random.default_rng(seed).permutation(len(P.CLASSES))[:2]]
    for pair,spec,pert in mode_pairs(source):
        target=P.target_data(bundle['recs'],spec,pert,seed,bundle['fs']);xa=P.tens(target['adapt'][0],bundle['mu'],bundle['sd']);ya=torch.from_numpy(target['adapt'][1])
        tests[pair]=(P.tens(target['test'][0],bundle['mu'],bundle['sd']),torch.from_numpy(target['test'][1]))
        tests['source']=(P.tens(bundle['partitions']['test'][0],bundle['mu'],bundle['sd']),torch.from_numpy(bundle['partitions']['test'][1]))
        for frac in P.CFG['campaign']['dominant_fractions']:
            def mix(dom):return torch.tensor([frac if k==dom else (1-frac)/(len(P.CLASSES)-1) for k in range(len(P.CLASSES))])
            for process,lambdas in PROCESSES.items():
                g=torch.Generator().manual_seed(seed)
                for phase,lam in enumerate(lambdas):
                    q=(1-lam)*mix(a)+lam*mix(b);pool=draw(ya,q,g);lab=P.few_shot(ya[pool],P.CFG['campaign']['labels_per_class'],g)
                    ctx=dict(dataset=NAME,source=source,seed=seed,pair=pair,frac=frac,process=process,phase=phase,phase_count=len(lambdas))
                    name=case_name(ctx);snap=dict(xu=xa[pool],xl=xa[pool][lab],yl=ya[pool][lab],xs=bundle['data'][0],ys=bundle['data'][1],
                                               pool_indices=pool,labeled_pool_indices=lab,labeled_adaptation_indices=pool[lab])
                    sample_path=root/'cache'/f'{name}.pt'
                    with S.lock(sample_path.with_suffix('.lock')):
                        if sample_path.exists():
                            saved=S.load(sample_path)
                            if saved['context']!=ctx or saved['science']!=science or S.digest(saved['snapshot'])!=S.digest(snap):raise ValueError('Adaptation samples changed')
                            common_rng=saved['initial_rng']
                        else:
                            common_rng=S.rng_state();save_once(sample_path,dict(context=ctx,science=science,snapshot=snap,initial_rng=common_rng),tensor=True)
                    original=30*((len(pool)+31)//32);points=sorted({original,100,150,200,options['steps']})
                    if original>200:raise ValueError('Original pool-pass endpoint exceeds initial 200-update campaign')
                    for method in options['methods']:
                        identity=dict(ctx,science=science,method=method);directory=root/'methods'/method/name
                        with S.lock(directory/'phase.lock'):
                            final_path=directory/f"metrics_{options['steps']:06d}.json"
                            if final_path.exists():
                                if not options['resume']:raise FileExistsError('Results exist: use --resume')
                                saved=json.loads(final_path.read_text())
                                if saved['identity']!=identity:raise ValueError('Completed result identity mismatch')
                                records.append(str(final_path));continue
                            if method=='gateway_pari':
                                import udtl as U
                                if options['steps']!=200:raise ValueError('gateway_pari is the original fixed 200-update baseline')
                                final_cp=directory/'step_000200.pt'
                                if final_cp.exists():
                                    if not options['resume']:raise FileExistsError('Use --resume')
                                    state=S.load(final_cp)
                                    if state['identity']!=identity:raise ValueError('Baseline checkpoint mismatch')
                                else:
                                    clock=time.perf_counter();model=U.adapt(student,'none',*bundle['data'][:2],snap['xu'],snap['xl'],snap['yl'],seed)
                                    state=dict(identity=identity,student=copy.deepcopy(model.state_dict()),snapshot=snap,completed_steps=200,runtime_seconds=time.perf_counter()-clock,
                                               selection={'beta':0.,'temperature':None},teacher_seconds=0.,baseline_note='original separate source/target CE and fresh target permutation; interrupted phase restarts from S0')
                                    save_once(final_cp,state,tensor=True)
                            else:
                                if not options['resume'] and list(directory.glob('step_*.pt')):raise FileExistsError('Use --resume')
                                state,problems=S.latest(directory,identity) if options['resume'] else (None,[])
                                if state is None:
                                    teacher=None if method=='ce' else S.prepare_teacher(bundle,snap,method,root/'cache'/f'{name}_{method}.pt',identity)
                                    opt=torch.optim.Adam(student.parameters(),lr=P.LR)
                                    state=dict(identity=identity,student=copy.deepcopy(bundle['student']),optimizer=opt.state_dict(),scheduler=None,snapshot=snap,
                                               selection=teacher['selection'] if teacher else {'beta':0.,'temperature':None},teacher_logits=teacher['logits'] if teacher else None,
                                               teacher_state=teacher['teacher'] if teacher else None,teacher_seconds=teacher['adaptation_seconds'] if teacher else 0.,
                                               rng=common_rng,batch_rng=torch.Generator().manual_seed(seed).get_state(),perm=torch.empty(0,dtype=torch.long),cursor=0,
                                               completed_steps=0,runtime_seconds=0.,loss_components=[],recovery_problems=problems)
                                    S.persist(directory,state)
                            def evaluate(saved):
                                nonlocal initial_source
                                n=saved['completed_steps'];path=directory/f'metrics_{n:06d}.json'
                                if path.exists():
                                    row=json.loads(path.read_text())
                                    if row['identity']!=identity or row['student_digest']!=S.digest(saved['student']):raise ValueError('Evaluation trajectory mismatch')
                                    return
                                with S.preserve_rng():
                                    if initial_source is None:initial_source=S.frozen(student,*tests['source'])
                                    model=copy.deepcopy(student);model.load_state_dict(saved['student']);model.eval()
                                    source_score=S.frozen(model,*tests['source']);target_score=S.frozen(model,*tests[pair],q=q)
                                row=dict(identity=identity,completed_steps=n,original_steps=original,target_f1=target_score['macro_f1'],source_f1=source_score['macro_f1'],
                                         source_retention=source_score['macro_f1']-initial_source['macro_f1'],stream_accuracy=target_score['stream_accuracy'],
                                         target_recall=target_score['recall'],class_names=list(P.CLASSES),selection=saved['selection'],student_runtime_seconds=saved['runtime_seconds'],
                                         teacher_runtime_seconds=saved['teacher_seconds'],total_adaptation_seconds=saved['runtime_seconds']+saved['teacher_seconds'],
                                         student_digest=S.digest(saved['student']),initial_student_digest=S.digest(bundle['student']),sample_digest=S.digest(snap),
                                         split_digests={'source':source_score['split_digest'],'target':target_score['split_digest']},initial_rng_digest=S.digest(common_rng),
                                         loss_component_means={k:float(np.mean([p[k] for p in saved['loss_components']])) if saved.get('loss_components') and saved['loss_components'][0][k] is not None else None for k in ('ce','kd_target','weighted_ce','weighted_kd')},
                                         student_uses_source=True,teacher_uses_source=method=='sa-entropy-w',test_labels_used_for_selection=False)
                                save_once(path,row)
                            if method=='gateway_pari':evaluate(state)
                            else:
                                for point in points:
                                    if point>state['completed_steps'] or (directory/f'metrics_{point:06d}.json').exists():continue
                                    old,_=S.latest(directory,identity,exact=point)
                                    if old is None:raise RuntimeError(f'Missing retained evaluation checkpoint at {point}')
                                    with S.preserve_rng():evaluate(old)
                                state=S.train_student(student,state,directory,options['steps'],points,P.CFG['campaign']['checkpoint_every'],evaluate)
                            records.append(str(final_path))
    save_once(root/'receipts'/f'{source}_s{seed}_{time.time_ns()}.json',dict(source=source,seed=seed,metrics=records,methods=options['methods']))
    return source,seed,len(records)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=('run',));parser.add_argument('--resume',action='store_true')
    parser.add_argument('--methods',nargs='+',choices=S.METHODS,default=P.CFG['campaign']['methods']);parser.add_argument('--baselines',action='store_true')
    parser.add_argument('--seeds',type=int,nargs='+',default=P.CFG['campaign']['seeds']);parser.add_argument('--steps',type=int,default=P.CFG['campaign']['student_steps'])
    args=parser.parse_args(argv);S.require_slurm()
    if NAME not in ('cwru','hust','paderborn') or min(args.seeds)<0 or args.steps<200:parser.error('Use supported dataset, nonnegative seeds and >=200 total updates')
    methods=list(dict.fromkeys(args.methods+(['ce','gateway_pari'] if args.baselines else [])))
    if 'gateway_pari' in methods and args.steps!=200:parser.error('gateway_pari retains its original fixed 200-update protocol')
    root,science,env=campaign();root.mkdir(parents=True,exist_ok=True)
    manifest=dict(science=science,dataset=NAME,config=P.CFG,environment=env,sources={s:[p[0] for p in mode_pairs(s)] for s in P.SOURCES},processes=PROCESSES,
                  source_protocol='30 epochs supervised teacher, 30 epochs original Entropy4 KD student; source validation selection only',
                  methods={'sa-entropy-w':'with-source teacher; source-based student','sa-entropy-wo':'target-only teacher; source-based student','ce':'pooled CE matched no-KD control','gateway_pari':'original direct supervised baseline; different loss/batches'})
    with S.lock(root/'manifest.lock'):
        path=root/'manifest.json'
        if path.exists():
            if not args.resume:raise FileExistsError(f'{root}: use --resume')
            if json.loads(path.read_text())!=manifest:raise ValueError('Campaign manifest changed')
        else:save_once(path,manifest)
    options=dict(root=str(root),science=science,methods=methods,steps=args.steps,resume=args.resume)
    tasks=[(source,seed,options) for source in P.SOURCES for seed in sorted(set(args.seeds))]
    with ProcessPoolExecutor(min(len(tasks),int(os.environ.get('SLURM_CPUS_PER_TASK',7)))) as executor:
        for source,seed,count in executor.map(task,tasks):print('done',NAME,source,seed,count,flush=True)
    print('Campaign:',root,flush=True);return 0


if __name__=='__main__':raise SystemExit(main())
