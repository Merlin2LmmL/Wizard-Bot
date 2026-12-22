#!/usr/bin/env python3
"""Rates engine settings by the moves they choose instead of by games.

Every setting picks a move in the same positions with the same number of nodes;
a strong engine then says how much winning chance each picked move gives away.
The judgements are cached, so another setting only costs its new moves.

usage: movequality.py config.json
config: bin, judge, judge_nodes, nodes, positions (file of FENs), cache, workers,
        variants {name: "OPTION=value ..."}; the first one is what the others are compared to"""
import json
import math
import os
import queue
import subprocess
import sys
import threading

import numpy as np

cfg = json.load(open(sys.argv[1]))
fens = [l.strip() for l in open(cfg["positions"]) if l.strip()][: cfg.get("limit", 10**9)]
cache_path = cfg["cache"]
lock = threading.Lock()


class Engine:
    def __init__(self, path, options, hash_mb):
        self.p = subprocess.Popen([path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.send("setoption name Threads value 1")
        self.send("setoption name Hash value %d" % hash_mb)
        for o in options.split():
            self.send("setoption name %s value %s" % tuple(o.split("=")))

    def send(self, line):
        self.p.stdin.write(line + "\n")

    def search(self, position, nodes):
        self.send("ucinewgame")
        self.send("position " + position)
        self.send("go nodes %d" % nodes)
        score = 0
        for line in self.p.stdout:
            if line.startswith("info") and " score " in line and "bound" not in line:
                w = line.split()
                i = w.index("score")
                score = int(w[i + 2]) if w[i + 1] == "cp" else int(math.copysign(3000, int(w[i + 2])))
            elif line.startswith("bestmove"):
                return line.split()[1], score


def spread(items, make, work):
    """Runs work(engine, item) for all items on a few engines at once."""
    todo = queue.Queue()
    for it in items:
        todo.put(it)

    def loop():
        engine = make()
        while True:
            try:
                it = todo.get_nowait()
            except queue.Empty:
                engine.send("quit")
                return
            work(engine, it)

    threads = [threading.Thread(target=loop) for _ in range(cfg["workers"])]
    [t.start() for t in threads]
    [t.join() for t in threads]


cache = {}
if os.path.exists(cache_path):
    for line in open(cache_path):
        k, *v = line.rstrip("\n").split("\t")
        cache[k] = v
out = open(cache_path, "a")


def remember(key, *value):
    with lock:
        cache[key] = [str(v) for v in value]
        out.write("\t".join([key, *cache[key]]) + "\n")


for name, options in cfg["variants"].items():
    tag = "%s|%d|%s|" % (os.path.basename(cfg["bin"]), cfg["nodes"], options)
    spread([f for f in fens if tag + f not in cache], lambda: Engine(cfg["bin"], options, 8),
           lambda e, f: remember(tag + f, e.search("fen " + f, cfg["nodes"])[0]))
    out.flush()

picks = {n: [cache["%s|%d|%s|%s" % (os.path.basename(cfg["bin"]), cfg["nodes"], o, f)][0] for f in fens] for n, o in cfg["variants"].items()}
# only where the settings disagree does the verdict matter
need = {(f, picks[n][i]) for i, f in enumerate(fens) if len({picks[n][i] for n in picks}) > 1 for n in picks}
need = [t for t in need if "J|%s|%s" % t not in cache]
spread(need, lambda: Engine(cfg["judge"], "", 32),
       lambda e, t: remember("J|%s|%s" % t, -e.search("fen %s moves %s" % t, cfg["judge_nodes"])[1]))
out.flush()


def chance(cp):
    return 1 / (1 + math.exp(-cp / 130))


names = list(picks)
value = np.array([[chance(int(cache["J|%s|%s" % (f, picks[n][i])][0])) if "J|%s|%s" % (f, picks[n][i]) in cache else 0 for i, f in enumerate(fens)] for n in names])
print("%d positions, %d judged moves" % (len(fens), sum(k.startswith("J|") for k in cache)))
for i, n in enumerate(names):
    d = value[i] - value[0]
    print("%-14s %+7.3f +- %.3f  (other move in %4.1f%%)" % (n, 1000 * d.mean(), 1960 * d.std() / math.sqrt(len(d)), 100 * np.mean([a != b for a, b in zip(picks[n], picks[names[0]])])))
