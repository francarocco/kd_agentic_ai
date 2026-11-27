"""Original supervised source/target adaptation, for the with-source teacher and optional baseline."""
import copy,math
import torch
import torch.nn.functional as F
import pilot as P
STEPS,SRC_BATCH,TGT_BATCH=200,64,64
def forward(m, x):
    for conv, bn in zip(m.convs, m.bns):
        x = F.relu(bn(conv(x)))
    f = x.mean(-1)
    return f, m.head(f)

def adapt(net, method, Xs, ys, Xu, Xl, yl, seed):
    if method != 'none':
        raise ValueError('Only original supervised adaptation is exposed')
    m = copy.deepcopy(net)
    params = list(m.parameters())
    opt = torch.optim.Adam(params, lr=P.LR)
    g = torch.Generator().manual_seed(seed)
    m.train(True)
    for step in range(STEPS):
        lam = 2.0 / (1.0 + math.exp(-10.0 * step / STEPS)) - 1.0
        bs = torch.randint(len(Xs), (SRC_BATCH,), generator=g)
        xt = Xu[torch.randperm(len(Xu), generator=g)[:TGT_BATCH]]
        n, nt = (len(bs), len(xt))
        f, out = forward(m, torch.cat([Xs[bs], xt] + ([Xl] if len(Xl) else [])))
        loss = F.cross_entropy(out[:n], ys[bs])
        if len(Xl):
            loss = loss + F.cross_entropy(out[n + nt:], yl)
        fs, ft, os_, ot = (f[:n], f[n:n + nt], out[:n], out[n:n + nt])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return m.train(False)
