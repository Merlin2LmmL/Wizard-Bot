#!/usr/bin/env python3
"""Nodes each iteration needs, per engine, over the bench positions.
usage: ebf.py depth_nodes engine[,Name=value...]..."""
import math
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from bench import FENS


def search(spec, fen, nodes):
    engine, *options = spec.split(",")
    p = subprocess.Popen([engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    p.stdin.write("setoption name Threads value 1\nsetoption name Hash value 256\n")
    for o in options:
        name, value = o.split("=")
        p.stdin.write(f"setoption name {name} value {value}\n")
    p.stdin.write(f"isready\nposition fen {fen}\ngo nodes {nodes}\n")
    p.stdin.flush()
    spent = {}
    for line in p.stdout:
        words = line.split()
        if line.startswith("info depth") and "score" in words and "nodes" in words and "upperbound" not in words and "lowerbound" not in words:
            spent[int(words[2])] = int(words[words.index("nodes") + 1])
        if line.startswith("bestmove"):
            break
    p.kill()
    return spent


nodes = int(sys.argv[1])
with ThreadPoolExecutor(10) as pool:
    for spec in sys.argv[2:]:
        found = list(pool.map(lambda fen: search(spec, fen, nodes), FENS))
        print(spec.split("/")[-1])
        for depth in range(2, 40, 2):
            have = [f[depth] for f in found if depth in f]
            if len(have) < 6:
                break
            geo = math.exp(sum(math.log(n) for n in have) / len(have))
            print(f"  depth {depth:2}  {geo:12.0f}  ({len(have)})")
