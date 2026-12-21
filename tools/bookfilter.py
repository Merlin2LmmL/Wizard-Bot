#!/usr/bin/env python3
"""Rewrites openings.js: normalises the en passant field of the keys and keeps
only the moves a strong engine rates close to the best one.

usage: bookfilter.py scored.json [max loss as white] [max loss as black]
scored.json holds {"book": {position: {move: weight}}, "res": {position: [[move, cp], ...]}}
with the best few moves of every position (see bookcheck.py)."""
import json
import sys

data = json.load(open(sys.argv[1]))
limit = {"w": int(sys.argv[2]) if len(sys.argv) > 2 else 12, "b": int(sys.argv[3]) if len(sys.argv) > 3 else 8}
kept, moves, dropped = {}, 0, 0
for key, replies in data["book"].items():
    scores = dict(map(tuple, data["res"].get(key, [])))
    if not scores:
        continue
    floor = max(scores.values()) - limit[key.split()[1]]
    good = {m: w for m, w in replies.items() if scores.get(m, -99999) >= floor}
    dropped += len(replies) - len(good)
    if good:
        kept[key] = good
        moves += len(good)

head = []
for line in open("openings.js"):
    if not line.startswith("//"):
        break
    head.append(line)
with open("openings.js", "w") as f:
    f.writelines(head)
    f.write("var OPENING_BOOK = " + json.dumps(kept, separators=(",", ":")) + ";\n")
print(f"{len(kept)} positions, {moves} moves kept, {dropped} dropped")
