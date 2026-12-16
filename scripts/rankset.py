import numpy as np
import ranking as r
import torch
from torch import nn

EPOCHS = 5


def encode(x, mask, thresholds):
    """Переводим значения в ранги по квантилям"""
    cols = []
    for name in x.columns if mask is not None else thresholds:
        a = x[name].values
        if mask is None:
            limits = thresholds[name].numpy()
        else:
            ref = a[mask & np.isfinite(a)]
            if len(ref) == 0 or ref.max() == ref.min():
                continue
            limits = np.quantile(ref, np.linspace(0, 1, 257)).astype("f")
            thresholds[name] = limits
        z = (
            np.searchsorted(limits, a) + np.searchsorted(limits, a, side="right")
        ) / 257 - 1
        z[~np.isfinite(a)] = -1.3
        cols.append(z.astype("f"))
    return torch.from_numpy(np.stack(cols, axis=1))


class RankSet(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.tab = nn.Sequential(
            nn.Linear(width, 128), nn.BatchNorm1d(128), nn.SiLU(), nn.Dropout(0.25)
        )
        self.text = nn.Linear(312, 32, bias=False)
        self.interaction = nn.Sequential(
            nn.BatchNorm1d(96), nn.Dropout(0.5), nn.Linear(96, 32), nn.SiLU()
        )
        self.before = nn.Sequential(nn.Linear(160, 64), nn.BatchNorm1d(64), nn.SiLU())
        self.after = nn.Sequential(
            nn.Linear(128, 48),
            nn.BatchNorm1d(48),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(48, 1),
        )

    def forward(self, x, q, t, group, count):
        tab = self.tab(x)
        a, b = self.text(q), self.text(t)
        pair = self.interaction(torch.cat([b, b - a, (b - a).square()], 1))
        z = self.before(torch.cat([tab, pair], 1))
        mean = z.new_zeros(len(count), 64).index_add_(0, group, z) / count[:, None]
        return self.after(torch.cat([z, z - mean[group]], 1)).flatten()


class Batches:
    """В одном пакете целые выдачи. Маска исключает дополнение коротких списков."""

    def __init__(self, vectors, frame, x):
        self.x = x
        emb, q, t = vectors
        self.emb = torch.from_numpy(emb)
        self.q = torch.from_numpy(q[frame.index]).long()
        self.t = torch.from_numpy(t[frame.index]).long()
        sizes = frame.groupby("search_id", sort=False).size().values
        self.count = torch.from_numpy(sizes)
        self.rows = torch.full((len(sizes), max(sizes)), -1, dtype=torch.long)
        self.rows[torch.arange(max(sizes)) < self.count[:, None]] = torch.arange(len(x))

    def batch(self, net, ids):
        count = self.count[ids]
        mask = self.rows[ids] >= 0
        idx = self.rows[ids][mask]
        group = torch.arange(len(ids)).repeat_interleave(count)
        values = net(
            self.x[idx],
            self.emb[self.q[idx]].float(),
            self.emb[self.t[idx]].float(),
            group,
            count,
        )
        return values, mask, idx

    @torch.no_grad()
    def predict(self, net):
        net.eval()
        return torch.cat(
            [self.batch(net, ids)[0] for ids in torch.arange(len(self.rows)).split(128)]
        ).numpy()


def fit(d, x, vectors, cutoff):
    t = d[d.day < cutoff]
    v = d[d.day == 2] if cutoff == 2 else d[d.day >= cutoff]
    torch.set_num_threads(4)
    torch.manual_seed(42)
    limits = {}
    z = encode(x, (d.day < cutoff).values, limits)
    del x
    train = Batches(vectors, t, z if v.empty else z[t.index.to_numpy()])
    val = None if v.empty else Batches(vectors, v, z[v.index.to_numpy()])
    del z
    y = torch.tensor(
        (t.target / t.search_id.map(r.dcg(t, t.target))).values, dtype=torch.float
    )
    net = RankSet(len(limits))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    print(
        "features",
        len(limits),
        "parameters",
        sum(a.numel() for a in net.parameters()),
        flush=True,
    )
    for epoch in range(1, EPOCHS + 1):
        net.train()
        if epoch == EPOCHS:
            opt.param_groups[0]["lr"] = 0.001
        for ids in torch.randperm(len(train.rows)).split(128):
            scores, mask, idx = train.batch(net, ids)
            full = torch.full(mask.shape, -1e8)
            full[mask] = scores
            loss = -(full.log_softmax(1)[mask] * y[idx]).sum() / len(ids)
            opt.zero_grad()
            loss.backward()
            opt.step()
    if cutoff == 5:
        folder = r.MODELS / "ranking"
        folder.mkdir(exist_ok=True, parents=True)
        torch.save(
            {
                "weights": net.state_dict(),
                "thresholds": {k: torch.from_numpy(a) for k, a in limits.items()},
            },
            folder / "rankset.pt",
        )
    if val is not None:
        return val.predict(net)
