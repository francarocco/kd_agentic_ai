"""Forma del modello che gira sul nodo: normalizzazione fusa nelle convoluzioni, int8 simulato,
riallineamento (gradino 1) e ritocco della testa (gradino 2). Portato da cwru-drift-ladder (pilot.py)."""
import copy

import numpy as np
import torch
import torch.nn.functional as F

import pilot as P

CLASSES = P.CLASSES



def _corr(f):
    f = (f - f.mean(0)) / f.std(0).clamp_min(1e-6)
    return f.T @ f / len(f)


class Folded:
    """Rete con la normalizzazione fusa nelle convoluzioni. quant=True simula l'int8 post-training:
    pesi simmetrici per canale, attivazioni a 8 bit; la testa resta in virgola mobile (gira sulla CPU)."""

    def __init__(self, net, calib, quant):
        self.W, self.b, self.cfg = [], [], []
        for conv, bn in zip(net.convs, net.bns):
            s = bn.weight.data / torch.sqrt(bn.running_var + bn.eps)
            W = conv.weight.data * s[:, None, None]
            if quant:
                sc = W.abs().amax((1, 2), keepdim=True).clamp_min(1e-8) / 127
                W = torch.round(W / sc).clamp(-127, 127) * sc
            self.W.append(W); self.b.append((conv.bias.data - bn.running_mean) * s + bn.bias.data)
            self.cfg.append((conv.stride[0], conv.padding[0]))
        self.hW, self.hb, self.quant = net.head.weight.data.clone(), net.head.bias.data.clone(), quant
        n = len(self.W)
        self.corr, self.fcorr, self.act = [None] * n, None, [None] * n
        self.in_q = None
        if quant:  # calibrazione sul blocco di addestramento del sorgente
            lo, hi = float(calib.quantile(0.0001)), float(calib.quantile(0.9999))
            self.in_q = (lo, (hi - lo) / 255)
            x = self._qin(calib)
            for i in range(n):
                x = F.relu(F.conv1d(x, self.W[i], self.b[i], *self.cfg[i]))
                self.act[i] = float(x.flatten()[::7].quantile(0.9999)) / 255
                x = self._qact(x, i)
        self.src = self.stats(calib)  # statistiche del sorgente, per il riallineamento
        self.src_corr = _corr(self.features(calib))
        self.src_pred = torch.bincount(self(calib).argmax(1), minlength=len(CLASSES)).float() / len(calib)

    def _qin(self, x):
        lo, sc = self.in_q
        return torch.round((x - lo) / sc).clamp(0, 255) * sc + lo

    def _qact(self, x, i):
        return torch.round(x / self.act[i]).clamp(0, 255) * self.act[i]

    def features(self, x, upto=None, raw_feat=False):
        """upto=i restituisce la pre-attivazione dello strato i (dopo le correzioni dei precedenti)."""
        if self.quant:
            x = self._qin(x)
        for i in range(len(self.W)):
            z = F.conv1d(x, self.W[i], self.b[i], *self.cfg[i])
            if upto == i:
                return z
            if self.corr[i] is not None:
                z = z * self.corr[i][0][:, None] + self.corr[i][1][:, None]
            x = F.relu(z)
            if self.quant:
                x = self._qact(x, i)
        f = x.mean(-1)
        if self.fcorr is not None and not raw_feat:
            f = f * self.fcorr[0] + self.fcorr[1]
        return f

    def __call__(self, x):
        return self.features(x) @ self.hW.T + self.hb

    def stats(self, x):
        zs = []
        for i in range(len(self.W)):
            z = self.features(x, upto=i)
            zs.append((z.mean((0, 2)), z.std((0, 2)).clamp_min(1e-6)))
        f = self.features(x, raw_feat=True)
        return zs, (f.mean(0), f.std(0).clamp_min(1e-6))

    def distances(self, xt):
        """Proxy senza etichette, prima di ogni correzione: distanza fra le statistiche per canale del
        target e del sorgente (scarto della media in deviazioni standard piu' |log| del rapporto fra le
        deviazioni), limitata a 10 per canale perche' i canali spenti non dominino."""
        zs, f = self.stats(xt)
        d = lambda t, s: float(((t[0] - s[0]).abs() / s[1] + (t[1] / s[1]).log().abs()).clamp(max=10).mean())
        per = [d(z, self.src[0][i]) for i, z in enumerate(zs)]
        return {"d_feat": d(f, self.src[1]), "d_conv": float(np.mean(per)), "d_conv0": per[0]}

    def window_stat(self, x):
        """Statistica per finestra, senza etichette, per i detector dello stream: scarto medio assoluto
        delle feature dal sorgente, in deviazioni standard."""
        f = self.features(x, raw_feat=True)
        return ((f - self.src[1][0]) / self.src[1][1].clamp_min(1e-6)).abs().mean(1).numpy()

    def proxies(self, xt):
        """Proxy senza etichette sullo stato attuale della rete, anche dopo il gradino 1: scarto fra le
        correlazioni delle feature, scarto fra le classi predette e quelle del sorgente, entropia."""
        f = self.features(xt)
        lg = f @ self.hW.T + self.hb
        p = F.softmax(lg, 1)
        hist = torch.bincount(lg.argmax(1), minlength=len(CLASSES)).float() / len(xt)
        return {"d_cov": float((_corr(f) - self.src_corr).abs().mean()), "d_pred": float(0.5 * (hist - self.src_pred).abs().sum()),
                "entropy": float((-(p * p.clamp_min(1e-12).log()).sum(1)).mean())}

    def recal_every_conv(self, xt):
        """Riallinea media e scala di ogni canale, uno strato alla volta, in sola inferenza."""
        m = copy.deepcopy(self)
        for i in range(len(m.W)):
            z = m.features(xt, upto=i)
            a = self.src[0][i][1] / z.std((0, 2)).clamp_min(1e-6)
            m.corr[i] = (a, self.src[0][i][0] - a * z.mean((0, 2)))
        return m

    def recal_features(self, xt):
        """Riallinea solo il vettore di feature all'uscita del backbone: l'unica forma possibile con la NPU."""
        m = copy.deepcopy(self)
        f = m.features(xt, raw_feat=True)
        a = self.src[1][1] / f.std(0).clamp_min(1e-6)
        m.fcorr = (a, self.src[1][0] - a * f.mean(0))
        return m

    def retrain_head(self, Xa, ya, seed):
        """Tetto del gradino 2: solo lo strato lineare, con tutte le etichette del blocco di adattamento."""
        m = copy.deepcopy(self)
        f = m.features(Xa)
        W, b = m.hW.clone().requires_grad_(), m.hb.clone().requires_grad_()
        opt = torch.optim.Adam([W, b], lr=1e-2)
        for _ in range(20 if P.SMOKE else 300):
            loss = F.cross_entropy(f @ W.T + b, ya)
            opt.zero_grad(); loss.backward(); opt.step()
        m.hW, m.hb = W.detach(), b.detach()
        return m

