"""Synthetic arithmetic, sampling and boundary restoration only; never train/evaluate a learned model."""
import copy
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

import torch

CWRU=Path(__file__).resolve().parents[1]/'cwru'
sys.path.insert(0,str(CWRU))
import pilot as P
import sa_entropy as S
import labelshift as L
import analyze as R


class SAFinalTests(unittest.TestCase):
    def test_student_aware_formula_and_entropy_search(self):
        z=torch.tensor([[5.,1.,0.,-1.],[0.,3.,1.,-1.]])
        choice=S.select(z,.7,.55,.25)
        rt=P.rules.get_reliability_from_accuracy(.7,4);rs=P.rules.get_reliability_from_accuracy(.55,4)
        self.assertAlmostEqual(choice['beta'],rt*(1-rs));self.assertAlmostEqual(choice['q'],rt*.5)
        reference=P.rules.final_entropy_target_and_temperature(z,rt*.5,4,P.rules.final_entropy_settings(P.CFG['distillation']['entropy4'],4))
        for k in reference:self.assertEqual(choice[k],reference[k])

    def test_pooled_loss_matches_original_and_ce_control_has_no_kl(self):
        out=torch.tensor([[2.,0.],[0.,2.],[1.,0.],[0.,1.],[2.,0.]])
        zt=torch.tensor([[3.,0.],[0.,3.]]);y=torch.tensor([0,1,0]);beta=.4;tau=2.
        F=torch.nn.functional
        reference=(1-beta)*F.cross_entropy(out[2:],y)+beta*(F.kl_div(F.log_softmax(out[:2]/tau,1),F.softmax(zt/tau,1),reduction='batchmean')*tau*tau)
        loss,components=S.objective(out,2,y,zt,dict(beta=beta,temperature=tau))
        self.assertTrue(torch.equal(loss,reference))
        with patch.object(S.F,'kl_div',side_effect=AssertionError('CE control computed KL')):
            ce,_=S.objective(out,2,y,None,dict(beta=0.,temperature=None))
        self.assertTrue(torch.equal(ce,F.cross_entropy(out[2:],y)))

    def test_sampling_preserves_partial_batches_and_shared_generator(self):
        snap=dict(xu=torch.arange(65).view(-1,1),xl=torch.tensor([[90],[91]]),yl=torch.tensor([0,1]),xs=torch.arange(11).view(-1,1)+100,ys=torch.arange(11)%2)
        state=dict(snapshot=snap,perm=torch.empty(0,dtype=torch.long),cursor=0)
        g=torch.Generator().manual_seed(9);reference=torch.Generator().manual_seed(9);sizes=[]
        for repeat in range(2):
            perm=torch.randperm(65,generator=reference)
            for start in range(0,65,32):
                indices,x,y=S.batch(state,g);bs=torch.randint(11,(64,),generator=reference)
                expected=perm[start:start+32]
                self.assertTrue(torch.equal(indices,expected))
                self.assertTrue(torch.equal(x,torch.cat([snap['xu'][expected],snap['xl'],snap['xs'][bs]])))
                self.assertTrue(torch.equal(y,torch.cat([snap['yl'],snap['ys'][bs]])))
                sizes.append(len(indices));state['cursor']+=len(indices)
        self.assertEqual(sizes,[32,32,1,32,32,1]);self.assertTrue(torch.equal(g.get_state(),reference.get_state()))

    def test_boundary_restore_and_corrupt_checkpoint_fallback_without_updates(self):
        student=torch.nn.Linear(2,2);optimizer=torch.optim.Adam(student.parameters(),lr=P.LR)
        state=dict(identity={'method':'ce'},student=copy.deepcopy(student.state_dict()),optimizer=optimizer.state_dict(),rng=S.rng_state(),
                   batch_rng=torch.Generator().manual_seed(7).get_state(),perm=torch.arange(64),cursor=64,completed_steps=60,
                   snapshot={},selection={'beta':0.,'temperature':None},runtime_seconds=1.,loss_components=[])
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp);S.save_once(directory/'step_000060.pt',state,tensor=True);(directory/'step_000070.pt').write_bytes(b'corrupt')
            restored,errors=S.latest(directory,state['identity']);self.assertEqual(len(errors),1)
            exact,errors=S.latest(directory,state['identity'],exact=60)
            self.assertEqual(exact['completed_steps'],60);self.assertEqual(errors,[])
            missing,_=S.latest(directory,state['identity'],exact=50)
            self.assertIsNone(missing)
            with patch.object(S,'require_slurm'),patch.object(torch.optim.Adam,'step',side_effect=AssertionError('Training test')):
                result=S.train_student(student,restored,directory,60,[60],10,Mock(side_effect=AssertionError('Inference test')))
            self.assertEqual(result['completed_steps'],60);self.assertEqual(result['cursor'],64)
            self.assertTrue(torch.equal(result['student']['weight'],student.weight))
            self.assertTrue(torch.equal(torch.get_rng_state(),state['rng']['torch']))

    def test_operating_condition_coverage_and_parameter_counts(self):
        self.assertEqual(set(P.SOURCES),{'load1','load3'})
        self.assertEqual([p[0] for p in L.mode_pairs('load1')],['load_1to2','load_1to3'])
        self.assertEqual(sum(p.numel() for p in P.Net(1.).parameters()),20948)
        self.assertEqual(sum(p.numel() for p in P.Net(.5).parameters()),5484)

    def test_paired_seed_aggregation_has_equal_cells_and_drops_missing(self):
        expected={};index={}
        for process,n,value in (('costante',4,0.),('periodico',6,1.)):
            for phase in range(n):
                ctx=dict(source='s',seed=0,pair='p',frac=.55,process=process,phase=phase)
                k=R.key(ctx);expected[k]=ctx;index[k]={'f1':value}
        self.assertEqual(R.seed_values(expected,index,'f1'),{0:.5})
        index.pop(next(iter(index)));self.assertEqual(R.seed_values(expected,index,'f1'),{})

    def test_frozen_evaluation_uses_only_fixed_mock_logits(self):
        model=Mock(return_value=torch.tensor([[3.,0.,0.,0.],[0.,3.,0.,0.]]));model.state_dict.return_value={'w':torch.tensor([1.])}
        result=S.frozen(model,torch.zeros(2,1),torch.tensor([0,1]))
        self.assertEqual(result['accuracy'],1.);model.eval.assert_called_once()

    def test_dataset_setup_has_no_research_script_dependency(self):
        text=(CWRU/'datasets/paderborn_setup.py').read_text()
        self.assertIn('from sa_entropy import lock',text)
        import ast
        for path in CWRU.rglob('*.py'):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node,ast.ImportFrom) and node.module:
                    self.assertFalse(node.module.startswith('labelshift_'),str(path))

    def test_local_campaign_is_rejected(self):
        with patch.dict(os.environ,{},clear=True):
            with self.assertRaisesRegex(RuntimeError,'Slurm'):L.main(['run'])


if __name__=='__main__':unittest.main()
