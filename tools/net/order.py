"""Puts the neurons of a network in an order where those that are often zero are
neighbours. The engine leaves out groups of four zeros, so it gets faster and
calculates exactly the same.  order.py network records ordered"""
import struct, sys, numpy as np, torch
from board import *

ACTIVE_SAMPLE = 6000


def order(active):
    """active: positions x neurons, true where a neuron isn't zero."""
    often = active.mean(0)
    left, result = list(np.argsort(often)), []
    a = active.astype(np.float32)
    while left:
        group = [left.pop(0)]
        some = a[:, group[0]].copy()
        for _ in range(3):
            near = left[:160]
            # the one that makes the group active least often
            costs = np.maximum(some[:, None], a[:, near]).mean(0)
            group.append(left.pop(int(costs.argmin())))
            some = np.maximum(some, a[:, group[-1]])
        result += group
    return np.array(result)


def groups(active, p):
    return active[:, p].reshape(len(active), -1, 4).max(2).mean()


if __name__ == "__main__":
    file = bytearray(open(sys.argv[1], "rb").read())
    assert file[:8] == b"WIZARD02"
    states, zones, width, hidden, stacks, scale = struct.unpack("<5Ii", file[8:32])
    inputs_count = zones * states * 768 + 59808 + 96 * 95 // 2
    half = width // 2
    bias = np.frombuffer(file, "<i2", width, 32)
    columns = np.frombuffer(file, "<i2", inputs_count * width, 32 + bias.nbytes).reshape(inputs_count, width)
    at = 32 + bias.nbytes + columns.nbytes + 4 * inputs_count * stacks

    raw = load([sys.argv[2]], "cpu")
    raw = raw[torch.randperm(len(raw), generator=torch.Generator().manual_seed(7))[:ACTIVE_SAMPLE]]
    board, stm = unpack(raw), raw[:, 29].long()
    sides, _ = inputs(board, stm, states, zones, ["voll", "paare"])
    active = []
    for numbers, starts in sides:
        numbers, ends = numbers.numpy(), np.append(starts.numpy(), len(numbers))
        for i in range(len(raw)):
            s = np.clip(bias + columns[numbers[ends[i]:ends[i + 1]]].astype(np.int64).sum(0), 0, 255)
            active.append(s[:half] * s[half:] >> 9 > 0)
    active = np.array(active)
    p = order(active[::2])
    print("active neurons %.3f, groups of four before %.3f, now %.3f" % (active.mean(), groups(active[1::2], np.arange(half)), groups(active[1::2], p)))

    both = np.concatenate([p, half + p])
    file[32:32 + bias.nbytes] = bias[both].tobytes()
    start = 32 + 2 * width
    file[start:start + 2 * width * inputs_count] = columns[:, both].tobytes()
    for _ in range(stacks):
        # first layer: bias, then a row of weights for every output
        at += 4 * hidden
        w = np.frombuffer(bytes(file[at:at + hidden * width]), "i1").reshape(hidden, width)
        file[at:at + hidden * width] = w[:, both].tobytes()
        at += hidden * width
        at += 4 * hidden + hidden * 2 * hidden + 4 * 3 + 3 * 4 * hidden
    assert at == len(file)
    open(sys.argv[3], "wb").write(file)
