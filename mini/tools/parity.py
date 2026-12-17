#!/usr/bin/env python3
"""Integer evaluation of a net file in numpy, to compare with the engine's `eval`."""
import sys

import numpy as np

raw = open(sys.argv[1], "rb").read()
h = (len(raw) - 4) // 774
w = np.frombuffer(raw, np.int8, 768 * h).reshape(768, h).astype(np.int64)
b = np.frombuffer(raw, "<i2", h, 768 * h)
o = np.frombuffer(raw, "<i2", 2 * h, 770 * h)
bias = int(np.frombuffer(raw, "<i4", 1, 774 * h)[0])


def trunc(a, d):
    return int(a / d)


for fen in sys.argv[2:]:
    board, stm = fen.split()[:2]
    pieces = []
    for r, row in enumerate(board.split("/")):
        f = 0
        for c in row:
            if c.isdigit():
                f += int(c)
                continue
            pieces.append((c.islower(), "pnbrqk".index(c.lower()), (7 - r) * 8 + f))
            f += 1
    us = stm == "b"
    total = 0
    for view, side in enumerate((us, not us)):
        acc = b + sum(w[((color != side) * 6 + kind) * 64 + (sq ^ 56 * side)] for color, kind, sq in pieces)
        v = np.clip(acc, 0, 127)
        total += int((v * v * o[view * h:(view + 1) * h]).sum())
    print(trunc(trunc(total, 127) * 400, 127 * 64) + bias)
