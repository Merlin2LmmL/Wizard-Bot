#!/usr/bin/env python3
"""Depth reached on the bench positions with the same node count.
usage: depth.py nodes engine[,Name=value...]..."""
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from bench import FENS


def search(spec, fen, nodes):
    engine, *options = spec.split(",")
    p = subprocess.Popen([engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    p.stdin.write("setoption name Threads value 1\n")
    for o in options:
        name, value = o.split("=")
        p.stdin.write(f"setoption name {name} value {value}\n")
    p.stdin.write(f"isready\nposition fen {fen}\ngo nodes {nodes}\n")
    p.stdin.flush()
    depth = 0
    for line in p.stdout:
        if line.startswith("info depth") and " score " in line:
            depth = int(line.split()[2])
        if line.startswith("bestmove"):
            break
    p.kill()
    return depth


nodes = int(sys.argv[1])
with ThreadPoolExecutor(10) as pool:
    for spec in sys.argv[2:]:
        found = list(pool.map(lambda fen: search(spec, fen, nodes), FENS))
        print(f"{spec.split('/')[-1]:40} depth {sum(found) / len(found):.1f}  {found}", flush=True)
