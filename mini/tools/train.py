#!/usr/bin/env python3
"""Distils the labelled positions into a 768 -> N x2 -> 1 net and quantises it.

usage: train.py --data 'data/*.bin' --out net16.bin --hidden 16
"""
import argparse
import glob
import time

import numpy as np
import torch

SCALE = 300.0  # centipawns per unit of the win probability sigmoid

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--hidden", type=int, default=16)
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--batch", type=int, default=16384)
ap.add_argument("--lam", type=float, default=0.8, help="weight of the score against the game result")
args = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
dt = np.dtype([("f", "<u2", 32), ("stm", "u1"), ("x", "u1"), ("score", "<i2"), ("result", "i1"), ("pad", "u1", 3)])
# a file still being written may end in half a record
data = np.concatenate([np.fromfile(p, dtype=dt, count=-1) for p in sorted(glob.glob(args.data))])
n = len(data)
print("positions", n, flush=True)

f = torch.from_numpy(data["f"].astype(np.int32)).to(dev)
stm = torch.from_numpy(data["stm"].astype(np.int64)).to(dev)
score = torch.from_numpy(data["score"].astype(np.float32)).to(dev)
result = torch.from_numpy(data["result"].astype(np.float32)).to(dev)


def views(idx):
    """Feature indices seen by the side to move and by its opponent; 768 is padding."""
    white = f[idx].long()
    pad = white == 0xFFFF
    black = (white // 64 + 6) % 12 * 64 + ((white % 64) ^ 56)
    white = white.masked_fill(pad, 768)
    black = black.masked_fill(pad, 768)
    black_to_move = stm[idx].bool()[:, None]
    return torch.where(black_to_move, black, white), torch.where(black_to_move, white, black)


class Net(torch.nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.emb = torch.nn.EmbeddingBag(769, hidden, mode="sum", padding_idx=768)
        torch.nn.init.uniform_(self.emb.weight, -0.1, 0.1)
        with torch.no_grad():
            self.emb.weight[768] = 0
        self.bias = torch.nn.Parameter(torch.full((hidden,), 0.3))
        self.out = torch.nn.Linear(2 * hidden, 1)

    def forward(self, us, them):
        acc = torch.cat([self.emb(us), self.emb(them)], 1) + self.bias.repeat(2)
        return self.out(acc.clamp(0, 1) ** 2)[:, 0]

    def clip(self):
        # ranges of the int8 rows and the int16 output weights
        with torch.no_grad():
            self.emb.weight.clamp_(-1, 1)
            self.out.weight.clamp_(-15.9, 15.9)


torch.manual_seed(1)
net = Net(args.hidden).to(dev)
opt = torch.optim.Adam(net.parameters(), lr=8e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=2e-4)
perm = torch.randperm(n, device=dev)
val, train = perm[:100_000], perm[100_000:]


def loss_of(idx):
    target = args.lam * torch.sigmoid(score[idx] / SCALE) + (1 - args.lam) * (result[idx] + 1) / 2
    pred = torch.sigmoid(net(*views(idx)) * 400 / SCALE)
    return ((pred - target) ** 2).mean()


for epoch in range(args.epochs):
    t = time.time()
    order = train[torch.randperm(len(train), device=dev)]
    for i in range(0, len(order) - args.batch + 1, args.batch):
        opt.zero_grad(set_to_none=True)
        loss_of(order[i:i + args.batch]).backward()
        opt.step()
        net.clip()
    sched.step()
    with torch.no_grad():
        print(f"epoch {epoch + 1} val {loss_of(val).item():.5f} {time.time() - t:.0f}s", flush=True)

with torch.no_grad():
    w = (net.emb.weight[:768] * 127).round().cpu().numpy().astype(np.int8)
    b = (net.bias * 127).round().cpu().numpy().astype("<i2")
    o = (net.out.weight[0] * 64).round().cpu().numpy().astype("<i2")
    ob = np.array([int(net.out.bias.item() * 400)], dtype="<i4")
    with open(args.out, "wb") as out:
        for part in (w, b, o, ob):
            out.write(part.tobytes())

    # the integer arithmetic of src/eval.rs against the float net
    sample = val[:1000]
    us, them = views(sample)
    wi = torch.from_numpy(np.vstack([w, np.zeros((1, args.hidden), np.int8)]).astype(np.int64)).to(dev)
    acc = torch.cat([wi[us].sum(1), wi[them].sum(1)], 1)
    acc = (acc + torch.from_numpy(np.tile(b, 2).astype(np.int64)).to(dev)).clamp(0, 127)
    total = (acc * acc * torch.from_numpy(o.astype(np.int64)).to(dev)).sum(1)
    quant = torch.div(torch.div(total, 127, rounding_mode="trunc") * 400, 127 * 64, rounding_mode="trunc") + int(ob[0])
    diff = (quant - net(us, them) * 400).abs()
    print(f"quantisation error: mean {diff.mean().item():.1f} cp, max {diff.max().item():.0f} cp")
    err = (quant - score[sample]).abs()
    print(f"distance to teacher: median {err.median().item():.0f} cp")
