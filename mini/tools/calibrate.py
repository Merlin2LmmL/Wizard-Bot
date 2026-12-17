#!/usr/bin/env python3
"""Rates node/noise settings of the mini engine, run on the desktop from mini/.

Neighbouring settings play each other; a few also play Stockfish with limited
strength, which anchors the ladder.
"""
import os
import re
import subprocess
from pathlib import Path

T = Path.home() / "wizardbot-testing"
ENGINE = f"cmd={Path.cwd()}/bin/full32"
SETTINGS = [(100, 2000), (100, 900), (100, 550), (100, 380), (100, 280), (200, 220), (500, 150),
            (900, 110), (2000, 80), (3500, 55), (8000, 30), (20000, 12), (100000, 4)]
ANCHORS = {(500, 150): 1320, (3500, 55): 1800, (20000, 12): 2000, (100000, 4): 2200}


def match(first, second, games, concurrency=22):
    out = subprocess.run(
        [str(T / "fc/fastchess-linux-x86-64/fastchess"), "-engine", *first, "-engine", *second,
         "-openings", f"file={T}/book.epd", "format=epd", "order=random", "-games", "2", "-repeat",
         "-rounds", str(games // 2), "-concurrency", str(concurrency), "-recover", "-ratinginterval", "0",
         "-draw", "movenumber=80", "movecount=10", "score=5"],
        capture_output=True, text=True).stdout
    return float(re.findall(r"^Elo: (-?[\d.]+|-?inf|nan)", out, re.M)[-1])


def mini(setting, name):
    return [ENGINE, f"name={name}", f"args=--nodes {setting[0]} --noise {setting[1]}", "tc=600+10"]


ladder = [0.0]
for weak, strong in zip(SETTINGS, SETTINGS[1:]):
    gap = match(mini(strong, "b"), mini(weak, "a"), 600)
    ladder.append(ladder[-1] + gap)
    print("gap", weak, strong, round(gap), flush=True)

offsets = []
for setting, elo in ANCHORS.items():
    sf = [f"cmd={T}/sf19", "name=sf", "option.UCI_LimitStrength=true", f"option.UCI_Elo={elo}", "tc=10+0.1"]
    diff = match(mini(setting, "mini"), sf, 300)
    at = SETTINGS.index(setting)
    offsets.append(elo + diff - ladder[at])
    print("anchor", setting, "vs sf", elo, round(diff), "->", round(elo + diff), flush=True)

# self play exaggerates gaps: scale the ladder to what the anchors span
rows = [(SETTINGS.index(s), offset + ladder[SETTINGS.index(s)]) for s, offset in zip(ANCHORS, offsets)]
xs = [ladder[i] for i, _ in rows]
ys = [y for _, y in rows]
mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
scale = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
print("scale", round(scale, 2))
for setting, x in zip(SETTINGS, ladder):
    print("rating", setting[0], setting[1], round(my + scale * (x - mx)))
