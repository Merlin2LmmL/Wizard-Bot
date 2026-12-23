#!/usr/bin/env python3
"""Tunes search parameters by self-play (SPSA). Every worker plays one pair of
games at a time between two opposite nudges of the current values and applies
the result at once, so no core ever waits for a round to finish.

usage: spsa.py config.json    (continues from config.state, stops on a STOP file)
config: bin, fastchess, book, tc, common, workers, pairs, params {name: [start, min, max, step]}"""
import json
import os
import random
import re
import subprocess
import sys
import threading

path = sys.argv[1]
cfg = json.load(open(path))
state_path = path.replace(".json", ".state")
stop = os.path.join(os.path.dirname(os.path.abspath(path)), "STOP")
params = cfg["params"]
total = cfg["pairs"]
ALPHA, GAMMA, RATE = 0.602, 0.101, cfg.get("rate", 0.002)
A = total / 10
lock = threading.Lock()

if os.path.exists(state_path):
    state = json.load(open(state_path))
else:
    state = {"k": 0, "values": {n: float(p[0]) for n, p in params.items()}, "failed": 0}


def play(k, plus, minus):
    def side(name, values):
        return ["-engine", "name=" + name, "cmd=" + cfg["bin"], *cfg.get("engine", []), *["option.%s=%d" % kv for kv in values.items()]]

    cmd = [cfg["fastchess"], *side("plus", plus), *side("minus", minus),
           "-each", "proto=uci", *(["tc=inf", "nodes=%d" % cfg["nodes"]] if "nodes" in cfg else ["tc=" + cfg["tc"]]), *([] if "engine" in cfg else ["option.Threads=1", "option.Hash=16"]),
           *["option." + o for o in cfg.get("common", "").split()],
           "-rounds", "1", "-games", "2", "-repeat", "-concurrency", "1", "-recover",
           "-resign", "movecount=3", "score=500", "twosided=true",
           "-draw", "movenumber=30", "movecount=6", "score=8",
           "-openings", "file=" + cfg["book"], "format=epd", "order=random", "-srand", str(k + cfg.get("seed", 0))]
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    m = re.findall(r"Wins: (\d+), Losses: (\d+), Draws: (\d+)", out)
    if not m or sum(map(int, m[-1])) != 2:
        return None
    return int(m[-1][0]) - int(m[-1][1])


def round_randomly(x):
    return int(x // 1) + (random.random() < x % 1)


def worker():
    while True:
        with lock:
            if state["k"] >= total or os.path.exists(stop):
                return
            state["k"] += 1
            k = state["k"]
            values = dict(state["values"])
        plus, minus, nudge = {}, {}, {}
        for n, (_, low, high, step) in params.items():
            c = step * (total / k) ** GAMMA
            nudge[n] = c * random.choice((-1, 1))
            plus[n] = round_randomly(min(max(values[n] + nudge[n], low), high))
            minus[n] = round_randomly(min(max(values[n] - nudge[n], low), high))
        result = play(k, plus, minus)
        with lock:
            if result is None:
                state["failed"] += 1
                continue
            rate = RATE * ((A + total) / (A + k)) ** ALPHA
            for n, (_, low, high, step) in params.items():
                c = step * (total / k) ** GAMMA
                moved = state["values"][n] + rate * step * step / (c * c) * result * nudge[n]
                state["values"][n] = min(max(moved, low), high)
            if k % 50 == 0:
                json.dump(state, open(state_path + ".tmp", "w"))
                os.replace(state_path + ".tmp", state_path)
            if k % 1000 == 0:
                with open(path.replace(".json", ".log"), "a") as f:
                    f.write("%d %s\n" % (k, " ".join("%s=%.1f" % v for v in state["values"].items())))


threads = [threading.Thread(target=worker) for _ in range(cfg.get("workers", 23))]
for t in threads:
    t.start()
for t in threads:
    t.join()
json.dump(state, open(state_path, "w"))
print(" ".join("%s=%d" % (n, round(v)) for n, v in state["values"].items()))
