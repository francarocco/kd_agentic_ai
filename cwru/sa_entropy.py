"""SA-entropy-w/wo: teacher domain policy differs; students always use source data."""
import copy
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

import pilot as P
from checkpoint_io import save_once

METHODS=('sa-entropy-w','sa-entropy-wo','ce','gateway_pari')


def digest(value):
    if isinstance(value,dict):data=''.join(str(k)+digest(v) for k,v in sorted(value.items(),key=lambda x:str(x[0]))).encode()
    elif isinstance(value,(tuple,list)):data=''.join(digest(v) for v in value).encode()
    elif hasattr(value,'detach'):data=value.detach().cpu().contiguous().numpy().tobytes()
    elif isinstance(value,np.ndarray):data=value.tobytes()
    else:data=repr(value).encode()
    return hashlib.sha256(data).hexdigest()


def load(path):return torch.load(path,map_location='cpu',weights_only=False)


@contextmanager
def lock(path):
    import fcntl
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as handle:fcntl.flock(handle,fcntl.LOCK_EX);yield


def rng_state():return dict(torch=torch.get_rng_state(),numpy=np.random.get_state(),python=random.getstate())
def restore_rng(state):
    torch.set_rng_state(state['torch']);np.random.set_state(state['numpy']);random.setstate(state['python'])


@contextmanager
def preserve_rng():
    state=rng_state()
    try:yield
    finally:restore_rng(state)


def require_slurm():
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Training, data processing and evaluation require Slurm')


def frozen(model,x,y,q=None):
    model.eval();before=digest(model.state_dict());logits=[]
    with torch.inference_mode():
        for i in range(0,len(x),256):logits.append(model(x[i:i+256]))
    z=torch.cat(logits);pred=z.argmax(1);c=len(P.CLASSES)
    recall=torch.tensor([float((pred[y==k]==k).float().mean()) if (y==k).any() else 0. for k in range(c)])
    p=F.softmax(z.double(),1)
    result=dict(accuracy=float((pred==y).float().mean()),macro_f1=P.macro_f1(pred,y),recall=recall.tolist(),class_names=list(P.CLASSES),
                entropy=float(-(p*p.clamp_min(1e-300).log()).sum(1).mean()/math.log(c)),n=len(y),split_digest=digest((x,y)),model_digest=before)
    if q is not None:result['stream_accuracy']=float((recall*q).sum())
    if before!=digest(model.state_dict()):raise RuntimeError('Frozen evaluation changed model state')
    return result


def select(logits,teacher_accuracy,student_accuracy,capacity_ratio):
    c=len(P.CLASSES);rt=P.rules.get_reliability_from_accuracy(teacher_accuracy,c);rs=P.rules.get_reliability_from_accuracy(student_accuracy,c)
    q=P.rules.clip(rt*math.sqrt(capacity_ratio),0.,1.)
    choice=P.rules.final_entropy_target_and_temperature(logits,q,c,P.rules.final_entropy_settings(P.CFG['distillation']['entropy4'],c))
    return dict(choice,beta=rt*(1-rs),r_t=rt,r_s=rs,A_t=teacher_accuracy,A_s=student_accuracy,capacity_ratio=capacity_ratio)


def kd_kl(student_logits, teacher_logits, temperature, standardize=False):
    if standardize:
        # Sun et al., CVPR 2024, official KD.py: sample standard deviation over classes.
        def standardize_logits(logits):
            return (logits - logits.mean(dim=-1, keepdim=True)) / (logits.std(dim=-1, keepdim=True) + 1e-7)

        student_logits = standardize_logits(student_logits)
        teacher_logits = standardize_logits(teacher_logits)
    return F.kl_div(F.log_softmax(student_logits / temperature, 1),
                    F.softmax(teacher_logits / temperature, 1), reduction='batchmean')


def objective(out,n_pool,labels,teacher_logits,choice):
    ce=F.cross_entropy(out[n_pool:],labels);beta=choice['beta'];tau=choice.get('temperature')
    if teacher_logits is None:
        if beta!=0:raise ValueError('CE-only control has nonzero beta')
        return ce,dict(ce=float(ce.detach()),kl=None,kd_target=None,weighted_ce=float(ce.detach()),weighted_kd=0.)
    kl=kd_kl(out[:n_pool],teacher_logits,tau);kd=kl*tau*tau
    loss=(1-beta)*ce+beta*kd
    return loss,dict(ce=float(ce.detach()),kl=float(kl.detach()),kd_target=float(kd.detach()),weighted_ce=float(((1-beta)*ce).detach()),weighted_kd=float((beta*kd).detach()))


def source_bundle(source,seed,root,science):
    path=root/'cache'/f'source_{source}_s{seed}.pt';identity=dict(source=source,seed=seed,science=science)
    with lock(path.with_suffix('.lock')):
        if path.exists():
            state=load(path)
            if state['identity']!=identity:raise ValueError('Source cache identity mismatch')
            return state
        recs,d,mu,sd,fs=P.source_data(source,seed)
        data=(P.tens(d['train'][0],mu,sd),torch.from_numpy(d['train'][1]),P.tens(d['val'][0],mu,sd),torch.from_numpy(d['val'][1]))
        torch.manual_seed(seed);teacher=P.Net(1.);P.train(teacher,*data,seed)
        choice=P.entropy4_select(teacher,.5,data[2],data[3])
        with torch.no_grad():logits=teacher(data[0])
        torch.manual_seed(seed);student=P.Net(.5);P.train(student,*data,seed,kd=(logits,choice['beta'],choice['temperature']))
        state=dict(identity=identity,recs=recs,partitions=d,mu=mu,sd=sd,fs=fs,data=data,teacher=teacher.state_dict(),student=student.state_dict(),
                   initial_selection=choice,rng=rng_state(),protocol='teacher: 30 epochs CE; student: 30 epochs original source-validation Entropy4 KD+CE')
        save_once(path,state,tensor=True);return state


def prepare_teacher(bundle,snapshot,method,path,identity):
    import udtl as U
    with lock(path.with_suffix('.lock')):
        if path.exists():
            saved=load(path)
            if saved['identity']!=identity or saved['inputs_digest']!=digest(snapshot):raise ValueError('Teacher cache identity/input mismatch')
            return saved
        with preserve_rng():
            teacher=P.Net(1.);teacher.load_state_dict(bundle['teacher']);teacher.eval();clock=time.perf_counter()
            if method=='sa-entropy-w':teacher=U.adapt(teacher,'none',*bundle['data'][:2],snapshot['xu'],snapshot['xl'],snapshot['yl'],identity['seed'])
            elif method=='sa-entropy-wo':teacher,_,_=P.adapt_teacher(teacher,snapshot['xu'],snapshot['xl'],snapshot['yl'],identity['seed'])
            else:raise ValueError('Unknown teacher policy')
            elapsed=time.perf_counter()-clock;teacher.eval().requires_grad_(False)
            student=P.Net(.5);student.load_state_dict(bundle['student']);student.eval()
            before=digest(teacher.state_dict())
            with torch.no_grad():
                at=float(P.accuracy(teacher(snapshot['xl']),snapshot['yl']));ast=float(P.accuracy(student(snapshot['xl']),snapshot['yl']))
                logits=teacher(snapshot['xu']).detach()
            if digest(teacher.state_dict())!=before:raise RuntimeError('Teacher evaluation changed BN')
            ratio=sum(p.numel() for p in student.parameters())/sum(p.numel() for p in teacher.parameters())
            choice=select(logits,at,ast,ratio)
        saved=dict(identity=identity,inputs_digest=digest(snapshot),teacher=teacher.state_dict(),logits=logits,selection=choice,adaptation_seconds=elapsed)
        save_once(path,saved,tensor=True);return saved


def latest(directory,identity,exact=None):
    errors=[]
    for path in sorted(directory.glob('step_*.pt'),reverse=True):
        if exact is not None and path.name!=f'step_{exact:06d}.pt' and not path.name.startswith(f'step_{exact:06d}_'):continue
        try:state=load(path)
        except Exception as exc:errors.append(f'{path}: {exc}');continue
        if state['identity']!=identity:raise ValueError('Student checkpoint identity mismatch')
        if all(k in state for k in ('student','optimizer','rng','batch_rng','perm','cursor','completed_steps','snapshot','selection')):
            return state,errors
        errors.append(f'{path}: incomplete training state')
    return None,errors


def persist(directory,state):
    path=directory/f"step_{state['completed_steps']:06d}.pt"
    if path.exists():path=directory/f"step_{state['completed_steps']:06d}_recovery{time.time_ns()}.pt"
    save_once(path,state,tensor=True)


def batch(state,g):
    snap=state['snapshot'];xu=snap['xu']
    if state['cursor']>=len(state['perm']):state['perm']=torch.randperm(len(xu),generator=g);state['cursor']=0
    b=state['perm'][state['cursor']:state['cursor']+32];bs=torch.randint(len(snap['xs']),(64,),generator=g)
    return b,torch.cat([xu[b],snap['xl'],snap['xs'][bs]]),torch.cat([snap['yl'],snap['ys'][bs]])


def train_student(student,state,directory,steps,points,interval,evaluate):
    require_slurm()
    if state['completed_steps']>steps:raise ValueError('Requested total budget is behind checkpoint')
    model=copy.deepcopy(student);model.load_state_dict(state['student']);opt=torch.optim.Adam(model.parameters(),lr=P.LR)
    opt.load_state_dict(state['optimizer']);g=torch.Generator();g.set_state(state['batch_rng']);restore_rng(state['rng']);clock=time.perf_counter()
    while state['completed_steps']<steps:
        b,x,y=batch(state,g);model.train(True);out=model(x)
        zt=state['teacher_logits'][b] if state['teacher_logits'] is not None else None
        loss,components=objective(out,len(b),y,zt,state['selection']);opt.zero_grad();loss.backward();opt.step()
        state['cursor']+=len(b);state['completed_steps']+=1;state['loss_components'].append(components);n=state['completed_steps']
        if n%interval==0 or n in points or n==steps:
            state.update(student=copy.deepcopy(model.state_dict()),optimizer=copy.deepcopy(opt.state_dict()),rng=rng_state(),batch_rng=g.get_state())
            state['runtime_seconds']+=time.perf_counter()-clock;persist(directory,state)
            if n in points:
                with preserve_rng():evaluate(state)
            clock=time.perf_counter()
    return state
