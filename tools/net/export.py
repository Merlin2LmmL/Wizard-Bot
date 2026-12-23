"""Writes a trained network with the integers the engine calculates with, and
checks them against the floating point original.

File, little endian: "WIZARD01", or "WIZARD02" with inputs about pairs of pieces, u32 states, zones, width, hidden, stacks, i32
scale (units of evaluation per step of the logistic curve); i16 bias[width];
i16 columns[inputs][width]; i32 direct[inputs][stacks]; then for each stack the
first, second and last layer, each as i32 bias[outputs], i8 weights[outputs][inputs].

One in the sums is 255, one behind them 127, weights of the layers count 1/64."""
import sys, struct, numpy as np, torch
from board import *
from model import *

ONE = UNIT * WEIGHT


def quantized(net, scale):
    whole = lambda t, by, kind, limit: np.clip(np.round(t.detach().double().cpu().numpy() * by), -limit, limit).astype(kind)
    columns = net.whole()
    q = dict(bias=whole(net.bias, SUM, "<i2", 32767), columns=whole(columns, SUM, "<i2", 32767), direct=whole(net.direct, ONE, "<i4", 2 ** 30), layers=[])
    for s in range(STACKS):
        stack = []
        for layer in (net.first, net.second, net.last):
            w = layer.linear.weight.view(STACKS, layer.outputs, -1)[s]
            b = layer.linear.bias.view(STACKS, layer.outputs)[s]
            stack.append((whole(b, ONE, "<i4", 2 ** 30), whole(w, WEIGHT, "i1", 127)))
        q["layers"].append(stack)
    return q


def write(path, shape, q, scale):
    with open(path, "wb") as f:
        # the engine knows two sets of inputs about pairs of pieces: none, or attacks and pawns in this order
        extra = shape.get("extra", 0)
        assert extra in (0, EXTRAS["voll"] + EXTRAS["paare"])
        f.write((b"WIZARD02" if extra else b"WIZARD01") + struct.pack("<5Ii", shape["states"], shape["zones"], shape["width"], HIDDEN, STACKS, scale))
        f.write(q["bias"].tobytes() + q["columns"].tobytes() + q["direct"].tobytes())
        for stack in q["layers"]:
            for bias, weights in stack:
                f.write(bias.tobytes() + weights.tobytes())


def curve(h):
    """Clamped values and clamped squares of a layer's integer outputs."""
    return np.concatenate([np.clip(h >> 6, 0, UNIT), np.minimum(h.astype(np.int64) ** 2 >> 19, UNIT)], -1).astype(np.int64)


def evaluate(q, active, stack, scale):
    """Score in units, and the raw outputs for draw and doubt; as the engine does it."""
    parts, direct = [], []
    for numbers in active:
        s = (q["bias"].astype(np.int64) + q["columns"][numbers].astype(np.int64).sum(0)).astype(np.int16).astype(np.int64)
        s = np.clip(s, 0, SUM)
        half = len(s) // 2
        parts.append(s[:half] * s[half:] >> 9)
        direct.append(int(q["direct"][numbers, stack].sum()))
    x = np.concatenate(parts)
    (b1, w1), (b2, w2), (b3, w3) = q["layers"][stack]
    a = curve(b1 + w1.astype(np.int64) @ x)
    g = curve(b2 + w2.astype(np.int64) @ a)
    out = b3 + w3.astype(np.int64) @ np.concatenate([a, g])
    value = int(out[0]) + (direct[0] - direct[1]) // 2
    return int(value * scale / ONE), int(out[1]), int(out[2])


if __name__ == "__main__":
    saved = torch.load(sys.argv[1], map_location="cpu")
    net = Net(**saved["shape"])
    net.load_state_dict(saved["net"], strict=False)
    scale = saved["scale"]
    net.exact = saved.get("exact", False)
    q = quantized(net, scale)
    write(sys.argv[2], net.shape, q, scale)
    raw = load([sys.argv[3]], "cpu")
    raw = raw[torch.randperm(len(raw), generator=torch.Generator().manual_seed(5))[:2000]]
    board, stm = unpack(raw), raw[:, 29].long()
    sides, count = inputs(board, stm, net.shape["states"], net.shape["zones"], ["voll", "paare"] if net.shape.get("extra") else [])
    stack = (count - 1) // 4
    with torch.no_grad():
        value, draw, doubt = net(sides, stack)
    ends = torch.cat([sides[0][1], torch.tensor([len(sides[0][0])])])
    got = np.array([evaluate(q, [n[ends[i]:ends[i + 1]].numpy() for n, _ in sides], int(stack[i]), scale) for i in range(len(raw))])
    want = value.numpy() * scale
    print("Groesse", round(sum(x.nbytes for x in (q["bias"], q["columns"], q["direct"])) / 1e6, 1), "MB, Skala", scale)
    print("Abweichung ganze Zahlen gegen Original: Mittel %.2f, 99%% unter %.1f Einheiten (328 = 1 Bauer)" % (np.abs(got[:, 0] - want).mean(), np.quantile(np.abs(got[:, 0] - want), 0.99)))
    print("Remis-Ausgang", np.abs(got[:, 1] / ONE - draw.numpy()).mean().round(4), "Zweifel", np.abs(got[:, 2] / ONE - doubt.numpy()).mean().round(4), "groesste Spaltenzahl", int(np.abs(q["columns"]).max()), "groesste Summe", 32 * int(np.abs(q["columns"]).max()))
