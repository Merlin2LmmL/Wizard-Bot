#!/usr/bin/env python3
"""Every info line of one search. usage: trace.py nodes fenindex engine[,Name=value...]"""
import subprocess
import sys

from bench import FENS

engine, *options = sys.argv[3].split(",")
p = subprocess.Popen([engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
p.stdin.write("setoption name Threads value 1\nsetoption name Hash value 256\n")
for o in options:
    name, value = o.split("=")
    p.stdin.write(f"setoption name {name} value {value}\n")
p.stdin.write(f"isready\nposition fen {FENS[int(sys.argv[2])]}\ngo nodes {sys.argv[1]}\n")
p.stdin.flush()
last = 0
for line in p.stdout:
    w = line.split()
    if line.startswith("info depth") and " score " in line and " nodes " in line:
        d, n = int(w[2]), int(w[w.index("nodes") + 1])
        pv = w.index("pv") if "pv" in w else len(w)
        if d >= 14:
            print(d, n, n - last, w[w.index("score") + 2], "pvlen", len(w) - pv - 1, w[pv + 1] if pv + 1 < len(w) else "")
        last = n
    if line.startswith("bestmove"):
        break
p.kill()
