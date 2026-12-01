"""Controlli sintetici della scala: regola SA-Entropy4 uguale a quella di sa_entropy, spazio delle ricette."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'cwru'))
import ladder as L
import rung4 as R
import sa_entropy as S


class LadderTests(unittest.TestCase):
    def test_sa_select_matches_sa_entropy(self):
        torch.manual_seed(0)
        t, s = L.Net(1.0).train(False), L.Net(0.5).train(False)
        Xp, Xl, yl = torch.randn(64, 1, L.WIN), torch.randn(20, 1, L.WIN), torch.arange(20) % len(L.CLASSES)
        mine = L.sa_select(t, s, Xp, Xl, yl)
        n = lambda m: sum(p.numel() for p in m.parameters())
        with torch.no_grad():
            ref = S.select(t(Xp), L.accuracy(t(Xl), yl), L.accuracy(s(Xl), yl), n(s) / n(t))
        for k in ('beta', 'temperature'):
            self.assertAlmostEqual(mine[k], ref[k])

    def test_recipe_space(self):
        self.assertEqual(len(R.RECIPES), len(R.INDEX))
        fixed = R.rung3_recipe('n6_cpu')
        self.assertEqual(fixed['kd'], 'sa_w')
        for node in R.R4['deployed']:  # i tre punti della griglia sono distinti e diversi dal gradino 3
            g = R.grid_points(type('E', (), {'node': node}))
            self.assertEqual(len(set(g + [R.INDEX[R.rid(R.rung3_recipe(node))]])), 4)
        self.assertIn(R.rid(fixed), R.INDEX)
        # con sorgente le leve del teacher senza sorgente non contano: stessa ricetta
        self.assertEqual(R.rid(dict(fixed, kd='sa_w', teacher_layers='head', teacher_epochs=10)), R.rid(dict(fixed, kd='sa_w')))

    def test_holm(self):
        h = L.holm({'a': 0.01, 'b': 0.04, 'c': 0.03})
        self.assertAlmostEqual(h['a'], 0.03)
        self.assertAlmostEqual(h['c'], 0.06)
        self.assertAlmostEqual(h['b'], 0.06)  # monotona: non scende sotto il valore precedente

    def test_spend_cap(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            pl = R.Planner(Path(d), R.FakeClient())
            q = dict(messages=[{'role': 'user', 'content': '{"drift": {"rung3_recipe": {"first_layer": "k12s4", "alpha": 0.5}}}'}], tools=[{'name': 'finish'}])
            pl.call(q, 0)
            self.assertAlmostEqual(pl.spent, 24e-6)  # 1 token in ingresso e 1 in uscita
            pl.cap = 0
            pl.call(q, 0)  # gia' in cache: passa anche a tetto raggiunto
            with self.assertRaises(SystemExit):
                pl.call(q, 1)


if __name__ == '__main__':
    unittest.main()
