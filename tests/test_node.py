"""Controlli sintetici del modello del nodo: nessun addestramento su dati reali."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'cwru'))
import pilot as P
import node as N


class NodeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.net = P.Net(0.5)
        self.net.train(True)
        self.x = torch.randn(64, 1, P.WIN)
        with torch.no_grad():
            self.net(self.x)  # statistiche di batch non banali
        self.net.train(False)

    def test_folding_keeps_the_outputs(self):
        with torch.no_grad():
            self.assertTrue(torch.allclose(N.Folded(self.net, self.x, False)(self.x), self.net(self.x), atol=1e-4))

    def test_realignment_is_identity_on_source_and_undoes_a_gain(self):
        with torch.no_grad():
            m = N.Folded(self.net, self.x, False)
            ref = m(self.x)
            self.assertTrue(torch.allclose(m.recal_every_conv(self.x)(self.x), ref, atol=1e-3))
            xt = 3 * self.x + 0.5
            before, after = (m(xt) - ref).abs().mean(), (m.recal_every_conv(xt)(xt) - ref).abs().mean()
            self.assertLess(float(after), 0.2 * float(before))

    def test_retouch_changes_only_the_head_and_fits_the_labels(self):
        with torch.no_grad():
            m = N.Folded(self.net, self.x, True)  # int8 simulato
        y = torch.arange(64) % len(P.CLASSES)
        r = m.retrain_head(self.x, y, 0)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(m.W, r.W)))
        with torch.no_grad():
            self.assertGreater(P.accuracy(r(self.x), y), P.accuracy(m(self.x), y))


if __name__ == '__main__':
    unittest.main()
