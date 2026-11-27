"""Saved-metric comparisons for final SA methods; no model loading or inference."""
import argparse
from collections import defaultdict
import csv
import io
import itertools
import json
import os
from pathlib import Path
import statistics
import time

METHODS=('sa-entropy-w','sa-entropy-wo','ce','gateway_pari')
POINTS=('original','100','150','200')
FIELDS=('source','seed','pair','frac','process','phase')


def key(row):return tuple(row[k] for k in FIELDS)
def describe(values):
    values=list(values)
    return dict(n=len(values),mean=statistics.mean(values) if values else None,std=statistics.stdev(values) if len(values)>1 else None)


def seed_values(expected,index,metric):
    cells=defaultdict(list);bad=set();seeds=defaultdict(list)
    for k,ctx in expected.items():cells[(ctx['seed'],ctx['source'],ctx['pair'],ctx['process'])].append(k)
    for (seed,source,pair,process),keys in cells.items():
        values=[index.get(k,{}).get(metric) for k in keys]
        if any(v is None for v in values):bad.add(seed)
        else:seeds[seed].append(statistics.mean(values))
    return {s:statistics.mean(values) for s,values in seeds.items() if s not in bad}


def write(path,text):
    with path.open('x') as handle:handle.write(text)
def csv_file(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r)) or ['status']
    with path.open('x',newline='') as handle:
        writer=csv.DictWriter(handle,fields);writer.writeheader()
        for row in rows:writer.writerow({k:json.dumps(v) if isinstance(v,(dict,list,tuple)) else v for k,v in row.items()})


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=('run',))
    parser.add_argument('--root',type=Path,default=Path(os.environ.get('SA_OUTPUT_ROOT',Path(__file__).resolve().parents[1]/'runs')))
    parser.add_argument('--datasets',nargs='+',choices=('cwru','hust','paderborn'),default=['cwru','hust','paderborn']);parser.add_argument('--seeds',nargs='+',type=int)
    parser.add_argument('--methods',nargs='+',choices=METHODS);parser.add_argument('--plots',action='store_true')
    for dataset in ('cwru','hust','paderborn'):parser.add_argument('--campaign-'+dataset,type=Path)
    args=parser.parse_args(argv)
    if not os.environ.get('SLURM_JOB_ID'):parser.error('Run reporting through Slurm')
    summaries=[];comparisons=[];coverage=[];phase_rows=[];campaigns={}
    for dataset in args.datasets:
        supplied=getattr(args,'campaign_'+dataset)
        choices=[supplied] if supplied else sorted((args.root/dataset).glob('sa-*'))
        choices=[p for p in choices if (p/'manifest.json').exists()]
        if len(choices)!=1:raise ValueError(f'{dataset}: expected one campaign; use --campaign-{dataset} PATH (found {len(choices)})')
        directory=choices[0];manifest=json.loads((directory/'manifest.json').read_text());campaigns[dataset]=dict(path=str(directory),science=manifest['science'])
        selected_seeds=args.seeds if args.seeds is not None else manifest['config']['campaign']['seeds']
        methods=args.methods or [m for m in METHODS if (directory/'methods'/m).is_dir()]
        expected={}
        for source,pairs in manifest['sources'].items():
            for seed,pair,frac,process in itertools.product(selected_seeds,pairs,manifest['config']['campaign']['dominant_fractions'],manifest['processes']):
                for phase in range(len(manifest['processes'][process])):
                    ctx=dict(source=source,seed=seed,pair=pair,frac=frac,process=process,phase=phase);expected[key(ctx)]=ctx
        indices={m:{p:{} for p in POINTS} for m in methods};anchors={}
        for method in methods:
            for path in (directory/'methods'/method).glob('*/metrics_*.json'):
                row=json.loads(path.read_text());ctx=row['identity'];k=key(ctx)
                if k not in expected:continue
                if ctx['science']!=manifest['science'] or ctx['method']!=method:raise ValueError('Mixed campaign/method metrics')
                signature=(row['initial_student_digest'],row['sample_digest'],row['split_digests'],row['initial_rng_digest'])
                if k in anchors and signature!=anchors[k]:raise ValueError('Unmatched initialization, samples, splits or RNG')
                anchors[k]=signature;n=row['completed_steps'];aliases=([str(n)] if str(n) in POINTS else [])+(['original'] if n==row['original_steps'] else [])
                for point in aliases:indices[method][point][k]=row
                phase_rows.append(dict(ctx,completed_steps=n,original_steps=row['original_steps'],target_f1=row['target_f1'],source_f1=row['source_f1'],
                                       source_retention=row['source_retention'],stream_accuracy=row['stream_accuracy'],student_seconds=row['student_runtime_seconds'],
                                       teacher_seconds=row['teacher_runtime_seconds'],total_seconds=row['total_adaptation_seconds'],selection=row['selection']))
        for frac in manifest['config']['campaign']['dominant_fractions']:
            selected={k:ctx for k,ctx in expected.items() if ctx['frac']==frac}
            for method,point in itertools.product(methods,POINTS):
                index=indices[method][point];coverage.append(dict(dataset=dataset,frac=frac,method=method,point=point,available=sum(k in index for k in selected),expected=len(selected)))
                for metric in ('target_f1','source_f1','source_retention','stream_accuracy','student_runtime_seconds','teacher_runtime_seconds','total_adaptation_seconds'):
                    values=seed_values(selected,index,metric);scale=100 if metric in ('target_f1','source_f1','source_retention','stream_accuracy') else 1
                    summaries.append(dict(dataset=dataset,frac=frac,method=method,point=point,metric=metric,seed_ids=sorted(values),**describe([scale*v for v in values.values()])))
            contrasts=[('sa-entropy-wo','sa-entropy-w')]+[(m,b) for m in ('sa-entropy-w','sa-entropy-wo') for b in ('ce','gateway_pari')]
            for a,b in contrasts:
                if a not in indices or b not in indices:continue
                for point in (('200',) if 'gateway_pari' in (a,b) else POINTS):
                    for metric in ('target_f1','source_retention'):
                        av=seed_values(selected,indices[a][point],metric);bv=seed_values(selected,indices[b][point],metric);common=sorted(set(av)&set(bv))
                        comparisons.append(dict(dataset=dataset,frac=frac,candidate=a,baseline=b,point=point,metric=metric,seed_ids=common,**describe([100*(av[s]-bv[s]) for s in common])))
    out=args.root/'reports'/f'sa-entropy-{time.time_ns()}';out.mkdir(parents=True,exist_ok=False)
    document=dict(campaigns=campaigns,summaries=summaries,paired_comparisons=comparisons,coverage=coverage,
                  definitions='w/wo refers ONLY to source use during teacher adaptation; both SA students use historical source data.',
                  statistics='Exploratory seed means/sample SD. Complete requested phases/cells within seed, then paired seed intersections. No significance claims or automatic method selection.',
                  caveats='Teacher replacement also changes reliability, beta and temperature. CE is the matched pooled no-KD control; gateway_pari has different loss and batch sampling. Original = variable 30-pool-pass endpoint. Timings distinguish teacher and student; evaluation/checkpoint I/O excluded from student timing.')
    write(out/'report.json',json.dumps(document,indent=2,allow_nan=False));csv_file(out/'metrics.csv',phase_rows);csv_file(out/'paired.csv',comparisons);csv_file(out/'coverage.csv',coverage)
    fmt=lambda v:'unavailable' if v is None else f'{v:.3f}'
    lines=['# SA-entropy comparison','',document['definitions'],document['statistics'],document['caveats'],'',
           '| Dataset | Dominant | Method | Point | Metric | Mean | Seed SD | Seeds |','|---|---|---|---|---|---|---|---|']
    for r in summaries:lines.append(f"| {r['dataset']} | {r['frac']:.0%} | {r['method']} | {r['point']} | {r['metric']} | {fmt(r['mean'])} | {fmt(r['std'])} | {r['n']} |")
    lines+=['','## Paired differences (pp)','','| Dataset | Dominant | Candidate − control | Point | Metric | Mean | Seed SD | Seeds |','|---|---|---|---|---|---|---|---|']
    for r in comparisons:lines.append(f"| {r['dataset']} | {r['frac']:.0%} | {r['candidate']} − {r['baseline']} | {r['point']} | {r['metric']} | {fmt(r['mean'])} | {fmt(r['std'])} | {r['n']} |")
    write(out/'report.md','\n'.join(lines))
    if args.plots:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        for dataset in args.datasets:
            fig,axes=plt.subplots(1,2,figsize=(10,4))
            for ax,frac in zip(axes,(.55,.85)):
                for method in METHODS:
                    values=[next((r['mean'] for r in summaries if (r['dataset'],r['frac'],r['method'],r['point'],r['metric'])==(dataset,frac,method,p,'target_f1')),None) for p in POINTS]
                    ax.plot(range(4),[float('nan') if v is None else v for v in values],marker='o',label=method)
                ax.set_xticks(range(4),['Original','100','150','200']);ax.set_title(f'{dataset} / {frac:.0%}');ax.set_ylabel('Target macro-F1 (%)');ax.legend(fontsize=7)
            fig.tight_layout();fig.savefig(out/f'{dataset}_learning_curves.png',dpi=180);plt.close(fig)
    print('Report:',out/'report.md',flush=True);return 0


if __name__=='__main__':raise SystemExit(main())
